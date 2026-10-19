"""The autoresearch loop: play -> mine -> rank -> propose -> A/B -> gate -> promote.

Design: documents/autoresearch-loop.md. In one sentence: the harness plays headless with no
model; statistics find what went wrong across many games; the local model (only outside
training, only with the corpus in front of it) ranks causes and writes proposals in the
translator's schema; each proposal becomes a NEW dot coordinate; the child plays the same
starting games as its parent; a gate decides; a rejected child never becomes the default.

Everything the model does here is ADVISORY and off the training path: `--llm` is refused in
training mode, exactly as the adviser lane is (`Coordinator` fast-mode rule). Without it the
ranking is the statistics alone, which is what the loop runs on at scale.

    python -m dominions.arena.autoresearch mine    --batch <work>          # findings.md + anomalies.json
    python -m dominions.arena.autoresearch rank    --batch <work> [--llm]  # ranked.json (+ model causes)
    python -m dominions.arena.autoresearch propose --batch <work>          # proposals -> child dots
    python -m dominions.arena.autoresearch ab      --parent <dot> --child <dot> --games 8 --turns 30 --work <dir>
    python -m dominions.arena.autoresearch coverage                        # doctrine notes vs lanes
    python -m dominions.arena.autoresearch run     --games 8 --turns 30 --work <dir> [--llm]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from dominions.agent import anomalies as AN
from dominions.agent import dot as dotmod
from dominions.agent import proposals as PR

HERE = Path(__file__).resolve().parent
DOCTRINE_INDEX = HERE.parent / "documents" / "doctrine" / "INDEX.md"

#: Objective: ULM WINS. A game scores 1.0 won; 0 eliminated; alive at the cap earns a quarter
#: for standing plus up to a quarter for territory -- so nothing short of a win can ever
#: outscore a win, and a child that survives longer with more land still beats a parent that
#: dies. Every proposal, playbook and module is measured with this and nothing else.
PROVINCES_FOR_FULL_CREDIT = 10.0
#: THE MILESTONE (user goal 2026-09-04): twelve provinces conquered and a fort started or
#: built by turn twelve. A game short of a win earns up to a quarter for the milestone --
#: half of it for territory at turn 12, half for a fort by then -- on top of standing and
#: final territory. Wins still outrank everything.
MILESTONE_TURN = 12
MILESTONE_PROVINCES = 12


def milestone(result: dict) -> float:
    """0..1: how much of the turn-12 goal was met (territory half, fort half)."""
    pb = result.get("provinces_by_turn") or []
    fb = result.get("forts_by_turn") or []
    prov = pb[MILESTONE_TURN - 1] if len(pb) >= MILESTONE_TURN else (pb[-1] if pb else 0)
    fort = 1.0 if any((f or 0) >= 1 for f in fb[:MILESTONE_TURN]) else 0.0
    return 0.5 * min((prov or 0) / MILESTONE_PROVINCES, 1.0) + 0.5 * fort


def score(result: dict) -> float:
    """The WIN ruler (kept for reporting): 1 won, 0 eliminated, at most 0.75 alive."""
    if result.get("failed"):
        return 0.0
    if result.get("won"):
        return 1.0
    why = str(result.get("why", ""))
    if "eliminated" in why:
        return 0.0
    provinces = float((result.get("final_scores") or {}).get("provinces") or 0)
    return 0.25 + 0.25 * min(provinces / PROVINCES_FOR_FULL_CREDIT, 1.0) + 0.25 * milestone(result)


#: THE REWARD the gate judges (user 2026-09-04): TOTAL SCORE, not win/loss -- the levers
#: are small and must be evaluated in aggregate. One number per game from the engine's own
#: score categories at the end, weighted so a province, a fort, a hundred gold of income,
#: a gem a turn, ten research points, a candle and twenty soldiers each count about one
#: point; a win adds the milestone-and-win bonus on top. Eliminated = 0 (its categories are
#: zero anyway). The weights are OURS and stated here; change them in one place.
REWARD_WEIGHTS = {"provinces": 1.0, "forts": 1.0, "income": 0.01, "gem_income": 1.0, "research": 0.1,
                  "dominion": 1.0, "army_size": 0.05, "victory_points": 5.0}


_TEACHER: dict | None = None


def _teacher_curves() -> dict:
    """{board digits: curve} from AR_TEACHER (arena/teacher.py `curves` output), loaded once."""
    global _TEACHER
    import os
    if _TEACHER is None:
        path = os.environ.get("AR_TEACHER")
        _TEACHER = json.loads(Path(path).read_text()) if path and Path(path).exists() else {}
    return _TEACHER


def reward(result: dict) -> float:
    """Total score by default; with AR_REWARD=teacher, MINUS the distance to the engine AI's
    own game on the same board (arena/teacher.distance) -- the behavioural-cloning ruler."""
    import os
    if os.environ.get("AR_REWARD") == "gold":
        # EVERYTHING IN GOLD (user 2026-09-05): the eight score lines normalised by what each
        # costs or yields (agent/value.GOLD_PER) -- the same unit every order's Valuation claims
        from dominions.agent import value as V
        if result.get("failed"):
            return 0.0
        return V.gold_score(result.get("final_scores") or {}, won=bool(result.get("won")), milestone=milestone(result))
    if os.environ.get("AR_REWARD") == "teacher":
        from dominions.arena import teacher
        if result.get("failed"):
            # a HARNESS failure is not the gene's doing (the residual "getting unit" fault hits
            # 0-5 games a batch at random): the pair is dropped and counted, never scored --
            # scoring it -1000 made verdicts count failures instead of play (2026-09-05)
            return None
        curve = _teacher_curves().get(_game_key(result))
        if not curve:
            return None                      # no teacher on this board: the pair is dropped, never scored
        d = teacher.distance(result, curve)
        return -d if d is not None else -1000.0
    if result.get("failed"):
        return 0.0
    fs = result.get("final_scores") or {}
    total = sum(w * float(fs.get(k) or 0) for k, w in REWARD_WEIGHTS.items())
    return total + 10.0 * milestone(result) + (50.0 if result.get("won") else 0.0)


# -- gate ------------------------------------------------------------------------------------
@dataclass
class Verdict:
    decision: str            #: PROMOTE | REJECT | UNSETTLED
    n: int
    parent_mean: float
    child_mean: float
    delta_mean: float
    wins_child: int
    wins_parent: int
    why: str

    def row(self) -> dict:
        return self.__dict__


def _game_key(r: dict) -> str:
    """The board a result row was played on: the trailing digits of its game or work folder
    (`h003` for a finished game, `g003` for one that failed before it had a game dir)."""
    name = Path(r.get("game_dir") or r.get("work") or "").name
    digits = re.sub(r"\D", "", name)
    return digits or name


def _bootstrap_p(deltas: list[float], draws: int = 4000, seed: int = 7) -> float:
    """One-sided: the share of bootstrap resamples whose mean delta is <= 0 (small = the child
    helps). Paired, so the board's own difficulty cancels."""
    import random
    rng = random.Random(seed)
    n = len(deltas)
    return sum(1 for _ in range(draws) if sum(rng.choice(deltas) for _ in range(n)) / n <= 0) / draws


#: The bar (user 2026-09-04: "if we help total score they should pass for now"): a child
#: whose paired mean reward is up, with fewer than one bootstrap resample in five saying
#: otherwise, PROMOTES; the mirror REJECTS; the rest is UNSETTLED.
PASS_P = 0.2


def _pass_p() -> float:
    """The bar, overridable per call (AR_PASS_P) so a CONFIRMATION can be stricter than the
    screen: an A/A pair (a trial identical to its parent, dominions_ulm_ma.55, 2026-09-05)
    was 'rejected' at p 0.03 on 24 boards -- 24 boards of the same agent differ by ~8 points."""
    import os
    return float(os.environ.get("AR_PASS_P", PASS_P))


def _provinces(result: dict) -> int | None:
    """Final province count of one game: the score page, else the last per-turn count."""
    fs = result.get("final_scores") or {}
    if fs.get("provinces") is not None:
        return int(fs["provinces"])
    pb = result.get("provinces_by_turn") or []
    return int(pb[-1]) if pb and pb[-1] is not None else None


def gate(parent: list[dict], child: list[dict], *, min_n: int = 8) -> Verdict:
    """Paired on the SAME starting games (same game names -> same warm cache -> same board),
    judged on `reward` (total score) IN AGGREGATE: mean paired delta + a paired bootstrap."""
    import os
    if os.environ.get("AR_REWARD", "wins") == "wins":
        from dominions.arena.competitive import compare
        return compare(parent, child, min_n=min_n)
    if os.environ["AR_REWARD"] not in {"score", "gold", "teacher"}:
        raise ValueError("AR_REWARD must be wins, score, gold, or teacher")
    p = {_game_key(r): r for r in parent}
    c = {_game_key(r): r for r in child}
    names = sorted(set(p) & set(c))
    if len(names) < min_n:
        return Verdict("UNSETTLED", len(names), 0, 0, 0, 0, 0, f"only {len(names)} paired game(s); need {min_n}")
    scored = [(reward(p[n]), reward(c[n]), n) for n in names]
    dropped = [n for a, b, n in scored if a is None or b is None]
    failed_p = sum(1 for n in names if p[n].get("failed"))
    failed_c = sum(1 for n in names if c[n].get("failed"))
    scored = [(a, b, n) for a, b, n in scored if a is not None and b is not None]
    names = [n for _, _, n in scored]
    if len(names) < min_n:
        return Verdict("UNSETTLED", len(names), 0, 0, 0, 0, 0,
                       f"only {len(names)} scorable paired game(s) ({len(dropped)} without a teacher curve); need {min_n}")
    ps = [a for a, _, _ in scored]
    cs = [b for _, b, _ in scored]
    deltas = [b - a for a, b in zip(ps, cs)]
    better = sum(1 for d in deltas if d > 0)
    worse = sum(1 for d in deltas if d < 0)
    pm, cm = sum(ps) / len(ps), sum(cs) / len(cs)
    wins_c = sum(1 for n in names if c[n].get("won"))
    wins_p = sum(1 for n in names if p[n].get("won"))
    p_up = _bootstrap_p(deltas)
    p_down = _bootstrap_p([-d for d in deltas])
    bar = _pass_p()
    # THE MAP GUARD (2026-09-05): a child that ends with fewer provinces than its parent on more
    # boards than it beats cannot be promoted, whatever the aggregate says. Dot .110 (attack
    # threshold 0.91, unreachable for the odds model) sat on one province with 160 troops at
    # home; the teacher-distance ruler credited the army and forgave the map. A hold that
    # shrinks the map is dominated play, and dominated play is a defect, never a promotion.
    prov = [(_provinces(p[n]), _provinces(c[n])) for n in names]
    prov = [(a, b) for a, b in prov if a is not None and b is not None]
    map_worse = sum(1 for a, b in prov if b < a)
    map_better = sum(1 for a, b in prov if b > a)
    shrinks = bool(prov) and map_worse > map_better
    if cm > pm and p_up < bar and shrinks:
        d = "UNSETTLED"
        why = (f"mean reward {pm:.1f} -> {cm:.1f} but the child SHRINKS THE MAP (fewer provinces on {map_worse} "
               f"boards, more on {map_better}): a hold is not an improvement")
    elif cm > pm and p_up < bar:
        d = "PROMOTE"
        why = f"mean reward {pm:.1f} -> {cm:.1f} (better {better}, worse {worse}); p(no help) = {p_up:.2f} < {bar}"
    elif cm < pm and p_down < bar:
        d = "REJECT"
        why = f"mean reward {pm:.1f} -> {cm:.1f} (better {better}, worse {worse}); p(no harm) = {p_down:.2f} < {bar}"
    else:
        d = "UNSETTLED"
        why = f"mean reward {pm:.1f} -> {cm:.1f} (better {better}, worse {worse}); p(no help) = {p_up:.2f} -- more games"
    why += f"; harness failures parent {failed_p}, child {failed_c}, pairs dropped {len(dropped)}"
    return Verdict(d, len(names), round(pm, 3), round(cm, 3), round(cm - pm, 3), wins_c, wins_p, why)


# -- play (the batch runner, unchanged) ------------------------------------------------------
def play(coordinate: str, *, games: int, turns: int, work: Path, run_name: str, workers: int = 4,
         mode: str = "training", port_base: int = 16800, cache_root: Path | None = None) -> list[dict]:
    from dominions.arena import harness_play
    work = Path(work)
    if not (work / "results.json").exists():
        rc = harness_play.main(["--coordinate", coordinate, "--games", str(games), "--turns", str(turns),
                                "--workers", str(workers), "--work", str(work), "--mode", mode,
                                "--run-name", run_name, "--port-base", str(port_base),
                                "--cache-root", str(cache_root or work.parent / "boards")])
        if rc != 0:
            raise RuntimeError(f"harness_play failed for {coordinate} in {work}")
    return json.loads((work / "results.json").read_text())


# -- mine ------------------------------------------------------------------------------------
def mine(batch: Path) -> list[AN.Finding]:
    batch = Path(batch)
    anomalies = AN.mine(batch)
    findings = AN.commonality(anomalies)
    games = len([p for p in batch.glob("g*") if p.is_dir()])
    (batch / "anomalies.json").write_text(json.dumps([a.row() for a in anomalies], indent=1))
    (batch / "findings.md").write_text(AN.report(findings, games))
    (batch / "findings.json").write_text(json.dumps([f.row() for f in findings], indent=1))
    return findings


# -- rank (statistics; the local model only on request, never in training) ------------------
def _doctrine():
    name = "dominions_doctrine"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE.parent / "documents" / "doctrine.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RANK_SYSTEM = """You are the review staff of a Dominions 6 AI harness playing Ulm. You read ONE finding
from a batch of headless games and the evidence passages, and you answer with a cause and a
proposal the harness can test. Cite passages as [E#]; a claim without a citation is dropped.
Answer in exactly this shape and nothing else:
## What to do
cause: <one sentence>
lane: <one of strategy|diplomacy|economy|church|military|magic|battle|harness>
concern: <one sentence; a parameter change reads `name = value`; a missing verb reads `no <verb> order`>
evidence: <one sentence with [E#] citations>
kind: <gene|rule|skill|module>

A `gene` MUST name one of the harness's real levers listed under LEVERS, with a new value
inside its range; a lever that is not listed does not exist and cannot be tested.
"""


def levers(dot: dotmod.Dot) -> str:
    """The dot's numeric parameters as the model may propose them: name, lane, value, range."""
    lines = []
    for name, (lane, value) in sorted(PR._params(dot).items()):
        lo, hi = PR.RANGES.get(name, ("-inf", "inf"))
        lines.append(f"- {name} (lane {lane}) = {value:g}; range [{lo}, {hi}]")
    return "\n".join(lines)


def rank(findings: list[AN.Finding], *, llm: bool = False, top: int = 5, mode: str = "training",
         dot: dotmod.Dot | None = None) -> list[dict]:
    ranked = [f.row() for f in findings]
    if not llm:
        return ranked
    if mode == "training":
        raise RuntimeError("the local model never runs on the training path; rank with --llm outside training mode")
    doc = _doctrine()
    model = doc.validate_model()
    retr = doc.retriever()
    for row in ranked[:top]:
        question = f"Ulm {row['kind'].replace('_', ' ')} in the {row['lane']} lane: {row['key'] or json.dumps(row['examples'][0]['detail'])[:200]}"
        passages = retr.search(question, limit=6)
        prompt = (f"FINDING (seen in {row['games']} game(s), {row['occurrences']} time(s), impact {row['impact']}):\n"
                  f"{json.dumps(row['examples'][0], indent=1)[:1500]}\n\n"
                  f"LEVERS (the only genes that exist):\n{levers(dot or dotmod.latest())}\n\n"
                  f"EVIDENCE:\n{doc.evidence_block(passages)}")
        answer = doc.ask_model(prompt, system=RANK_SYSTEM)
        kept, dropped = doc.verify(answer, passages)
        fields = dict(re.findall(r"^(cause|lane|concern|evidence|kind):\s*(.+)$", kept, flags=re.M))
        row["model"] = {"id": model["id"], "answer": kept, "dropped_lines": dropped, **fields,
                        "citations": [p.cite for p in passages]}
    return ranked


# -- propose ---------------------------------------------------------------------------------
def propose(ranked: list[dict], dot: dotmod.Dot, *, batch: Path, dots_root: Path = dotmod.DOTS_ROOT,
            top: int = 5) -> list[PR.Proposal]:
    """Findings become proposals in the translator's schema. A finding the model annotated
    carries the model's concern; a bare statistical finding becomes a `skill` proposal -- a
    question for a person (or the model) -- never a machine-invented gene."""
    out: list[PR.Proposal] = []
    for row in ranked[:top]:
        m = row.get("model") or {}
        flag = {"lane": m.get("lane") or row["lane"],
                "concern": m.get("concern") or f"{row['kind']} {row['key']}".strip(),
                "evidence": m.get("evidence") or f"{row['games']} game(s), {row['occurrences']} occurrence(s), impact {row['impact']}"}
        example = row["examples"][0] if row["examples"] else {}
        p = PR.from_flag(flag, turn=int(example.get("turn") or 0), source_game=str(Path(batch) / str(example.get("game", ""))))
        ledger = None
        store = Path(batch) / str(example.get("game", "")) / "beliefs.sqlite3"
        if store.exists():
            from dominions.agent.beliefs import BeliefStore
            ledger = BeliefStore(store)
        p = PR.check(p, dot=dot, ledger=ledger)
        if p.kind == "gene" and p.status == "candidate":
            child = PR.mint(p, dot, dots_root=dots_root)
            p.child = child.coordinate
        out.append(p)
    (Path(batch) / "proposals.json").write_text(json.dumps([p.row() for p in out], indent=1))
    return out


# -- coverage: does a lane cover what the corpus says matters? ------------------------------
#: Which lane or component answers each doctrine section. A note whose section has no owner
#: is a COVERAGE GAP: known play the harness has no plan for. Honest ownership only: a lane
#: owns a note when it has the ORDERS and a rule for them, not when the topic merely sounds
#: like its name. Grows as lanes grow.
COVERAGE = {
    "diplomacy": "diplomacy", "economy": "economy", "expansion": "military", "thrones": "strategy",
    "army": "battle", "research": "magic", "forging": "magic", "site search": "magic",
    "magic paths": "magic", "summons": "magic", "pretender": "pretender_ga", "scales bless": "pretender_ga",
    "scouting": "perception", "reading opponents": "intel", "hidden threats": None,
    "late game": None, "province defence": None, "siege": None, "thugs": None, "blood": None,
}
#: Our seat's own nation note is the strategy graph's business; an opponent we actually face
#: is the intel staff's; every other nation is not in play and is neither owned nor a gap.
OUR_NATION = "ma ulm"
OPPONENTS_IN_PLAY = ("ma marignon", "ma pythium", "ma arcoscephale", "la phlegra", "ma phlegra")


def _owner(name: str) -> tuple[str | None, bool]:
    """(owner, is_gap) for one doctrine note name."""
    key = name.lower()
    if key in COVERAGE:
        return COVERAGE[key], COVERAGE[key] is None
    if key == OUR_NATION:
        return "strategy", False
    if key in OPPONENTS_IN_PLAY:
        return "intel", False
    if key.split(" ", 1)[0] in ("ea", "ma", "la"):
        return "not in play", False
    return None, True


def coverage(index: Path = DOCTRINE_INDEX) -> list[dict]:
    text = Path(index).read_text() if Path(index).exists() else ""
    out = []
    for m in re.finditer(r"^### \[([^\]]+)\]\(([^)]+)\)\n\*([^*]+)\*", text, flags=re.M):
        name, path, question = m.group(1).strip(), m.group(2), m.group(3).strip()
        owner, gap = _owner(name)
        out.append({"note": name, "path": path, "question": question, "owner": owner, "gap": gap})
    return out


def verdict(parent_batch: Path, child_batch: Path, child: str, *,
            confirmation_parent: Path | None = None, confirmation_child: Path | None = None) -> Verdict:
    """Exploration never changes tiers; promotion requires independent win confirmation."""
    import os
    def read(path):
        return json.loads((Path(path) / "results.json").read_text())
    pr, cr = read(parent_batch), read(child_batch)
    v = gate(pr, cr)
    if os.environ.get("AR_REWARD", "wins") != "wins":
        v = replace(v, decision="UNSETTLED", why="exploration only: " + v.why)
    elif v.decision == "PROMOTE":
        if confirmation_parent is None or confirmation_child is None:
            v = replace(v, decision="UNSETTLED", why="fresh confirmation required: " + v.why)
        else:
            from dominions.arena.competitive import confirm
            v = confirm(pr, cr, read(confirmation_parent), read(confirmation_child))
    d = dotmod.load(child)
    if v.decision == "PROMOTE":
        dotmod.set_tier(d, "promoted")
    elif v.decision == "REJECT":
        dotmod.set_tier(d, "rejected")
    (Path(child_batch) / "verdict.json").write_text(json.dumps({
        "parent_batch": str(parent_batch), "child": child,
        "confirmation_parent": str(confirmation_parent) if confirmation_parent else None,
        "confirmation_child": str(confirmation_child) if confirmation_child else None,
        **v.row()}, indent=1))
    return v


# -- run: one full iteration ------------------------------------------------------------------
def run(*, games: int, turns: int, work: Path, llm: bool, workers: int, mode: str) -> dict:
    work = Path(work)
    parent = dotmod.latest()
    results = play(parent.coordinate, games=games, turns=turns, work=work / "parent", run_name=f"ar_parent_{parent.coordinate}",
                   workers=workers, mode=mode)
    findings = mine(work / "parent")
    ranked = rank(findings, llm=llm, mode=mode, dot=parent)
    (work / "parent" / "ranked.json").write_text(json.dumps(ranked, indent=1, default=str))
    props = propose(ranked, parent, batch=work / "parent")
    cov = coverage()
    (work / "coverage.json").write_text(json.dumps(cov, indent=1))
    verdicts = []
    for k, p in enumerate(props):
        if not p.child:
            continue
        play(p.child, games=games, turns=turns, work=work / p.child, run_name=f"ar_child_{p.child}",
             workers=workers, mode=mode, port_base=16900 + 100 * k)
        v = verdict(work / "parent", work / p.child, p.child)
        verdicts.append({"child": p.child, "proposal": p.id, **v.row()})
    out = {"parent": parent.coordinate, "games": games, "turns": turns,
           "parent_score_mean": round(sum(score(r) for r in results) / max(len(results), 1), 3),
           "findings": [f.row() for f in findings][:10], "proposals": [p.row() for p in props],
           "verdicts": verdicts, "coverage_gaps": [c["note"] for c in cov if c["gap"]]}
    (work / "iteration.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("mine")
    s.add_argument("--batch", type=Path, required=True)
    s = sub.add_parser("rank")
    s.add_argument("--batch", type=Path, required=True)
    s.add_argument("--llm", action="store_true")
    s.add_argument("--mode", default="review")
    s.add_argument("--top", type=int, default=5)
    s = sub.add_parser("propose")
    s.add_argument("--batch", type=Path, required=True)
    s.add_argument("--top", type=int, default=5)
    s = sub.add_parser("ab")
    s.add_argument("--parent", required=True)
    s.add_argument("--child", required=True)
    s.add_argument("--games", type=int, default=8)
    s.add_argument("--turns", type=int, default=200)
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("verdict", help="gate an existing child batch against an existing parent batch and set the child's tier")
    s.add_argument("--parent-batch", type=Path, required=True)
    s.add_argument("--child-batch", type=Path, required=True)
    s.add_argument("--child", required=True)
    s.add_argument("--confirmation-parent", type=Path)
    s.add_argument("--confirmation-child", type=Path)
    sub.add_parser("coverage")
    s = sub.add_parser("run")
    s.add_argument("--games", type=int, default=8)
    s.add_argument("--turns", type=int, default=200)
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--llm", action="store_true")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--mode", default="training")
    a = ap.parse_args(argv)
    if a.cmd == "mine":
        findings = mine(a.batch)
        print((a.batch / "findings.md").read_text())
    elif a.cmd == "rank":
        findings = mine(a.batch)
        ranked = rank(findings, llm=a.llm, top=a.top, mode=a.mode, dot=dotmod.latest())
        (a.batch / "ranked.json").write_text(json.dumps(ranked, indent=1, default=str))
        for r in ranked[:a.top]:
            print(json.dumps({k: r.get(k) for k in ("kind", "lane", "key", "games", "impact")}), "->",
                  (r.get("model") or {}).get("concern", "(no model)"))
    elif a.cmd == "propose":
        ranked = json.loads((a.batch / "ranked.json").read_text()) if (a.batch / "ranked.json").exists() \
            else [f.row() for f in mine(a.batch)]
        for p in propose(ranked, dotmod.latest(), batch=a.batch, top=a.top):
            print(p.id, p.kind, p.status, p.child or "", "|", p.check)
    elif a.cmd == "ab":
        pr = play(a.parent, games=a.games, turns=a.turns, work=a.work / a.parent, run_name=f"ab_{a.parent}", workers=a.workers)
        cr = play(a.child, games=a.games, turns=a.turns, work=a.work / a.child, run_name=f"ab_{a.child}", workers=a.workers)
        v = gate(pr, cr)
        print(json.dumps(v.row(), indent=1))
    elif a.cmd == "verdict":
        v = verdict(a.parent_batch, a.child_batch, a.child,
                    confirmation_parent=a.confirmation_parent, confirmation_child=a.confirmation_child)
        print(json.dumps(v.row(), indent=1))
    elif a.cmd == "coverage":
        for c in coverage():
            print(("GAP  " if c["gap"] else "     ") + f"{c['note']:<14} -> {c['owner'] or '-':<14} {c['question']}")
    elif a.cmd == "run":
        out = run(games=a.games, turns=a.turns, work=a.work, llm=a.llm, workers=a.workers, mode=a.mode)
        print(json.dumps({k: out[k] for k in ("parent", "parent_score_mean", "verdicts", "coverage_gaps")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
