#!/usr/bin/env python3
"""`AdvisedTrajectoryDecider`: the strategy lane with a language model advising it.

TWO WAYS TO RUN A GAME, AND THEY MUST STAY SEPARATE
    * **Rules only** (`TrajectoryDecider`, fast mode). The RL and mass-testing path. No network
      call is even possible: the Coordinator refuses a decider that declares `needs_network` in
      fast mode, because a local model at ~27 tokens a second inside thousands of games is a
      throughput defect, not a slow feature.
    * **Advised** (this class, deliberate mode). One call per turn to a configured local
      or OpenRouter model; the existing local service bounds game concurrency.

    Same lane, same output shape, same gate. The difference is one decider swap, so an A/B is
    the same game with one thing changed.

THE MODEL ADVISES; THE RULES STILL DECIDE THE FALLBACK
    The rules chooser runs FIRST and always. Its route is alternative zero unless the model
    beats it under the same route evaluator used by the rules. So:

    * a model that is unreachable, slow, or talking nonsense costs us nothing -- the held route
      stands and the trace says why;
    * a model that is right gets its way, and the disagreement is recorded either way, which is
      the training signal that eventually replaces the call.

    It cannot issue orders. It returns a ROUTE, and the route changes what the allocator funds
    first. Everything else still goes through the lanes and the gate.
"""
from __future__ import annotations

import json
import os
import urllib.request
from urllib.parse import urlparse

from dominions.agent import context as ctx_page
from dominions.agent import prompt as prompt_mod
from dominions.agent.lanes.strategy import TrajectoryDecider
from dominions.agent.types import Alternative, LaneResult, Observation, Reason, TurnContext

_LM_STUDIO_DEFAULT = os.environ.get("LM_STUDIO_URL", "http://localhost:1234/v1")
LM_STUDIO = f"{_LM_STUDIO_DEFAULT.rstrip('/')}/chat/completions"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "qwen3.8-27b"
#: `/te-local-llm`: this model ignores the thinking flag; the assistant PREFILL is what works.
PREFILL = '<think></think>\n{"alternatives"'
MAX_TOKENS = 1200
TEMPERATURE = 0.3
TIMEOUT = 120

#: The routes the allocator knows how to fund (`allocator.PRIORITY_BY_ROUTE`), plus `conquer:<n>`.
#: The adviser is checked against THIS, not against the routes the rules chooser happened to
#: score this turn -- otherwise it could only ever reorder the menu, and could not say "defend"
#: when the threat is the thing the rules missed. That is the whole reason to ask it.
ROUTE_VOCAB = ("expand", "defend", "ascend")

#: How much of the turn page the model is given. Reading is cheap (262,144-token window);
#: this bound exists so one slow turn cannot become a very slow turn.
PAGE_BUDGET = 4000


class ScoreDeliberator:
    """Choose the highest independently evaluated alternative within each lane.

    Adviser self-ratings are trace metadata, never selection scores. Proposals
    outside the route evaluator's coverage remain unscored for later evaluation.
    Ties retain the first alternative.
    """

    name = "score_deliberator"

    def deliberate(self, obs, ctx):
        from dominions.agent.coordinator import Decision

        choices, notes = {}, []
        for lane, result in ctx.lane_results.items():
            alts = result.proposal.alternatives if result.proposal else []
            if len(alts) < 2:
                continue
            best = max(range(len(alts)),
                       key=lambda i: (alts[i].score if alts[i].score is not None else float("-inf"), -i))
            if best != 0:
                choices[lane] = best
                notes.append(f"{lane.value}: alternative {best} ({alts[best].plan!r}, score "
                             f"{alts[best].score}) over the lane's own ({alts[0].score})")
        return Decision(choices=choices, reasoning="; ".join(notes) or "every lane's own choice stood")


class AdvisedTrajectoryDecider(TrajectoryDecider):
    """`TrajectoryDecider` plus one model call. Deliberate mode only."""

    name = "trajectory_advised_v1"
    version = 1
    #: THE SWITCH THE COORDINATOR ENFORCES. Fast mode refuses this outright.
    needs_network = True

    def __init__(self, *args, url: str = LM_STUDIO, model: str = MODEL,
                 timeout: float = TIMEOUT, **kwargs):
        super().__init__(*args, **kwargs)
        self.url, self.model, self.timeout = url, model, float(timeout)

    @staticmethod
    def fundable(route: str) -> bool:
        """A route the allocator can put a priority order behind."""
        if route in ROUTE_VOCAB:
            return True
        head, _, target = route.partition(":")
        return head == "conquer" and target.isdigit()

    # -- the call ------------------------------------------------------------------------
    def ask(self, system: str, page: str) -> dict:
        hosted = urlparse(self.url).hostname == "openrouter.ai"
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": page}]
        if not hosted:
            messages.append({"role": "assistant", "content": PREFILL})
        payload = {
            "model": self.model, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            "stream": False, "messages": messages,
        }
        if not hosted:
            payload["thinking"] = {"type": "disabled"}
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if hosted:
            if urlparse(self.url).scheme != "https":
                raise ValueError("OpenRouter advice requires HTTPS")
            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise RuntimeError("OPENROUTER_API_KEY is required for OpenRouter advice")
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(self.url, data=body,
                                     headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as fh:
            answer = json.load(fh)["choices"][0]["message"].get("content") or ""
        if not answer.strip():
            raise ValueError("the model answered only in its reasoning channel")
        text = answer if answer.lstrip().startswith("{") else '{"alternatives"' + answer
        return json.loads(text[text.index("{"):text.rindex("}") + 1])

    # -- the lane ------------------------------------------------------------------------
    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        result = super().decide(obs, ctx)                 # the rules route, always, first
        proposal = result.proposal
        if proposal is None or not proposal.alternatives:
            return result
        held = proposal.alternatives[0]
        try:
            store = ctx.features.get("beliefs")
            page = (ctx_page.render(store, obs.turn, nation=obs.nation_id, budget=PAGE_BUDGET)
                    if store is not None else "(no belief store this turn)")
            answer = self.ask(prompt_mod.system_prompt(nation=obs.nation_file), page)
        except Exception as exc:                          # noqa: BLE001 -- ANY failure holds
            # FAIL SAFE, LOUD IN THE TRACE. An adviser that cannot be reached is an adviser
            # with no opinion, not a reason to stop playing.
            held.trace.append(Reason("adviser", {"model": self.model}, f"unavailable: {exc}", 0.0))
            return result

        offered = [a for a in (answer.get("alternatives") or []) if isinstance(a, dict)]
        scored = {c["route"]: c["score"] for c in self.routes(obs, store)} if store is not None else {}
        for alt in offered:
            route = str(alt.get("route") or "")
            if not self.fundable(route):
                # A route the allocator has no priority order for cannot be funded, so it
                # cannot be played. Refused, and the refusal is recorded.
                held.trace.append(Reason("adviser", {"route": route}, "refused: not a real route", 0.0))
                continue
            if route not in scored:
                # THE INTERESTING CASE: the adviser wants a route the rules chooser did not even
                # consider this turn. That is the signal worth keeping, so it is named.
                held.trace.append(Reason("adviser", {"route": route}, "route the rules did not score", 0.0))
            proposal.alternatives.append(Alternative(
                plan=str(alt.get("plan") or route), horizon=int(alt.get("horizon") or 10),
                score=scored.get(route), features={"route": route, "from": "adviser",
                    "adviser_score": alt.get("score"),
                    "score_source": "route_evaluator" if route in scored else "unevaluated"},
                trace=[Reason(str(r.get("step")), r.get("saw"), r.get("concluded"),
                              float(r.get("weight") or 0.0))
                       for r in (alt.get("trace") or []) if isinstance(r, dict)]))
        held.trace.append(Reason("adviser", {"model": self.model, "offered": len(offered)},
                                 [a.get("route") for a in offered], 0.0))
        if answer.get("asks"):
            ctx.features.setdefault("adviser", {})["asks"] = list(answer["asks"])
        # THE SECOND JOB: a check on the other lanes. Flags are recorded and shown; they never
        # change an order. A reviewer that could edit what it reviews is not a reviewer.
        flags = [f for f in (answer.get("flags") or []) if isinstance(f, dict) and f.get("concern")]
        for flag in flags:
            held.trace.append(Reason("adviser check", {"lane": flag.get("lane"),
                                                       "evidence": flag.get("evidence")},
                                     str(flag["concern"]), 0.0))
        if flags:
            ctx.features.setdefault("adviser", {})["flags"] = flags
        return result
