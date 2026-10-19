#!/usr/bin/env python3
"""Tools: the decoded order-writers wrapped as agent-callable, typed, masked tools
(`documents/ml-architecture-plan.md` section 3, phase P1).

Plain-English intent: a decider -- above all the tool-calling `LLMDecider` of phase
P3 -- should be able to ask "what can I do this turn, and with what arguments?"
and get an honest, typed answer, then say "do this" without ever touching bytes.
A `Tool` is that answer for one order verb. Calling it does NOT write anything:
it hands back a `ProposedOrder`, and `coordinator.Synthesis` stays the single
choke point that turns proposals into real `.2h` writes. So a tool can never
smuggle an order past validation, and it can never return god-view -- it reads
nothing at all; it only shapes a proposal.

Native tools are DERIVED from `dominions.gym.env.ACTION_SPACE`
(the env's own enumerable action descriptor) plus the real `DominionsEnv` method
signature it names -- parameter names and types come from `inspect`, never from a
second hand-typed list that could drift. An `ACTION_SPACE` entry that is neither
derivable into a tool nor listed in `NOT_AGENT_CALLABLE` (with its reason) fails
the import loudly, so a new env verb must be classified before it can be
forgotten. The reverse direction is guarded too: an env method that writes orders
(`self._edit`) but appears in NEITHER list also fails the import, because
`Synthesis` would otherwise refuse every proposal naming it, silently and
forever. Explicit instance-ID adapters are separately listed in ADAPTER_TOOLS;
their raw-record native counterparts remain excluded.

Masking follows `gym_env.action_mask` exactly: a commander-needing tool is usable
only when there is an orderable commander, and a tool with a `needs` capability
("mage"/"stealth") only by a commander whose unit type carries it -- checked
against the same gamedata capability sets `gym_env._load_capabilities` builds,
with the same documented permissive fallback when there is no gamedata to check
against (an illegal order is a safe engine no-op, `documents/order-legality.md`).
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass

from dominions.agent.types import Observation, ProposedOrder
from dominions.gym import env as env_mod

#: `ACTION_SPACE` methods that are NOT exposed as agent tools, each with why. They
#: address units by raw record object / byte offset, which a `ProposedOrder`
#: cannot carry (it identifies a commander by `instance_id` only). Exposing them
#: needs a unit-instance-id addressing form in `ProposedOrder` + `Synthesis` --
#: a later, separate change, not a silent partial here.
NOT_AGENT_CALLABLE: dict[str, str] = {
    "set_battle_orders": "takes decoded Commander objects with squad placements, not ids",
    "assign_to_new_squad": "takes a raw unit record, not an instance id",
    "transfer_squad": "takes raw commander records for both sides, not instance ids",
    "to_garrison": "takes a raw unit record, not an instance id",
    "equip_item": "takes a raw detail byte offset, not an instance id",
}

#: The one positional every commander-needing env method takes first.
_COMMANDER_PARAM = "commander"

#: Python types a tool argument may be, by the annotation text `inspect` reports
#: (`from __future__ import annotations` makes them strings on the env's methods).
_TYPE_BY_ANNOTATION: dict[str, type] = {"int": int, "str": str, "list[int]": list, "dict[str, int]": dict}


class ToolArgumentError(ValueError):
    """A tool was called with an argument it does not take, a required one
    missing, or a value of the wrong type. Raised BEFORE a `ProposedOrder`
    exists, so a malformed call never reaches Synthesis dressed up as a
    proposal."""


class UnclassifiedActionError(RuntimeError):
    """`ACTION_SPACE` has an entry this module neither derives into a tool nor
    lists in `NOT_AGENT_CALLABLE`. Raised at import: classify it or exclude it
    with a reason -- never let a new verb be silently un-callable."""


@dataclass(frozen=True)
class Param:
    """One typed tool argument: its name, the Python type it must be, whether
    it may be omitted, and whether `None` is an accepted value."""

    name: str
    type: type
    required: bool
    nullable: bool = False

    def check(self, value) -> None:
        if value is None:
            if self.nullable:
                return
            raise ToolArgumentError(f"{self.name!r} may not be None")
        # bool is an int subclass in Python; an order argument is never a bool.
        if isinstance(value, bool) or not isinstance(value, self.type):
            raise ToolArgumentError(
                f"{self.name!r} must be {self.type.__name__}, got {type(value).__name__}")

        if self.type is dict and any(
                type(k) is not str or type(v) is not int for k, v in value.items()):
            raise ToolArgumentError(f"{self.name!r} must map strings to integers")


@dataclass(frozen=True)
class Tool:
    """One agent-callable order verb: its typed arguments, whether it needs a
    commander, and the unit capability (`needs`) that commander must carry."""

    name: str
    params: tuple[Param, ...]
    needs_commander: bool
    needs: str | None
    arg_table: str | None

    def schema(self) -> dict:
        """A JSON-schema-shaped description an LLM tool-calling shim can hand a
        model verbatim: name, one property per argument (plus `commander_iid`
        when the verb needs a commander), and which are required."""
        properties: dict[str, dict] = {}
        required: list[str] = []
        if self.needs_commander:
            properties["commander_iid"] = {
                "type": "integer",
                "description": "instance_id of one of this turn's orderable commanders",
            }
            required.append("commander_iid")
        for p in self.params:
            entry: dict = {"type": "integer" if p.type is int else "string"}
            if p.type is list:
                entry = {"type": "array", "items": {"type": "integer"}}
            if p.type is dict:
                entry = {"type": "object", "additionalProperties": {"type": "integer"}}
            if self.arg_table and self.arg_table != "varies":
                entry["description"] = f"an id drawn from the gamedata table {self.arg_table!r}"
            properties[p.name] = entry
            if p.required:
                required.append(p.name)
        return {
            "name": self.name,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }

    def propose(self, commander_iid: int | None = None, **args) -> ProposedOrder:
        """Shape a validated `ProposedOrder` for Synthesis. Writes nothing."""
        if self.needs_commander and commander_iid is None:
            raise ToolArgumentError(f"{self.name!r} needs a commander_iid")
        if not self.needs_commander and commander_iid is not None:
            raise ToolArgumentError(f"{self.name!r} does not take a commander")
        by_name = {p.name: p for p in self.params}
        unknown = sorted(set(args) - set(by_name))
        if unknown:
            raise ToolArgumentError(
                f"{self.name!r} does not take {unknown} (takes {sorted(by_name)})")
        for p in self.params:
            if p.name not in args:
                if p.required:
                    raise ToolArgumentError(f"{self.name!r} is missing required {p.name!r}")
                continue
            p.check(args[p.name])
        return ProposedOrder(method=self.name, commander_iid=commander_iid, args=dict(args))

    def usable_by(self, type_id: int | None, capabilities: dict[str, set[int]]) -> bool:
        """May a commander of unit type `type_id` use this tool? Mirrors
        `gym_env.action_mask`: no capability needed -> yes; a capability we have
        no gamedata to check -> yes (documented permissive fallback); otherwise
        only if the type carries it."""
        if not self.needs_commander:
            return True
        if self.needs is None or self.needs == "varies":
            return True
        allowed = capabilities.get(self.needs)
        if allowed is None:
            return True
        return type_id is not None and type_id in allowed


@dataclass(frozen=True)
class ToolBundle:
    """A reusable capability bundle that can include other bundles."""

    id: str
    tools: tuple[str, ...]
    includes: tuple[str, ...] = ()

    def __post_init__(self):
        if (not self.id or len(self.tools) != len(set(self.tools))
                or len(self.includes) != len(set(self.includes))):
            raise ToolArgumentError("tool bundle requires an ID and unique tools")


class ToolCatalog:
    """Compose bounded tool views for graphs, modules, and LLM calls."""

    def __init__(self, tools, bundles=()):
        self.tools = dict(tools)
        self.bundles = {}
        for bundle in bundles:
            if not isinstance(bundle, ToolBundle) or bundle.id in self.bundles:
                raise ToolArgumentError("tool bundle IDs must be unique")
            self.bundles[bundle.id] = bundle
        unknown_tools = {name for bundle in self.bundles.values()
                         for name in bundle.tools if name not in self.tools}
        unknown_bundles = {name for bundle in self.bundles.values()
                           for name in bundle.includes if name not in self.bundles}
        if unknown_tools or unknown_bundles:
            raise ToolArgumentError(
                f"unknown bundled tools/bundles: {sorted(unknown_tools | unknown_bundles)}")
        for identity in self.bundles:
            self._bundle_tools(identity, (), {})

    def _bundle_tools(self, identity, stack, memo):
        if identity in stack:
            raise ToolArgumentError("tool bundle dependency cycle through " + identity)
        if identity in memo:
            return memo[identity]
        bundle = self.bundles[identity]
        names = []
        for dependency in bundle.includes:
            names.extend(self._bundle_tools(dependency, (*stack, identity), memo))
        names.extend(bundle.tools)
        memo[identity] = tuple(dict.fromkeys(names))
        return memo[identity]

    def resolve(self, *, bundles=(), tools=()):
        names, memo = [], {}
        for identity in bundles:
            if identity not in self.bundles:
                raise ToolArgumentError(f"unknown tool bundle {identity!r}")
            names.extend(self._bundle_tools(identity, (), memo))
        names.extend(tools)
        unknown = set(names) - set(self.tools)
        if unknown:
            raise ToolArgumentError(f"unknown tools {sorted(unknown)}")
        return {name: self.tools[name] for name in dict.fromkeys(names)}

    def schemas(self, *, bundles=(), tools=()):
        return [tool.schema() for tool in self.resolve(bundles=bundles, tools=tools).values()]


def _derive(entry: dict) -> Tool:
    method = getattr(env_mod.DominionsEnv, entry["method"])
    signature = inspect.signature(method)
    params: list[Param] = []
    needs_commander = False
    for name in entry["params"]:
        if name == _COMMANDER_PARAM:
            needs_commander = True
            continue
        parameter = signature.parameters[name]
        annotation = parameter.annotation
        if not isinstance(annotation, str):
            raise UnclassifiedActionError(
                f"{entry['method']}.{name} has no string annotation to derive a type from")
        parts = [a.strip() for a in annotation.split("|")]
        nullable = "None" in parts
        bases = [a for a in parts if a != "None"]
        if len(bases) != 1 or bases[0] not in _TYPE_BY_ANNOTATION:
            raise UnclassifiedActionError(
                f"{entry['method']}.{name}: annotation {annotation!r} is not a tool scalar")
        params.append(Param(
            name=name, type=_TYPE_BY_ANNOTATION[bases[0]],
            required=parameter.default is inspect.Parameter.empty, nullable=nullable))
    return Tool(name=entry["method"], params=tuple(params), needs_commander=needs_commander,
                needs=entry["needs"], arg_table=entry["arg_table"])


def _order_writers() -> set[str]:
    """Every public `DominionsEnv` method that writes into the orders file.

    The mark is the env's own single write choke point, `self._edit(...)`, not a
    second hand-kept list -- so this cannot drift the way an enumeration does.
    An env method that cannot be read back is a REFUSAL, not a pass: a guard that
    quietly stops guarding when it loses its source is not a guard.
    """
    writers = set()
    for name, function in vars(env_mod.DominionsEnv).items():
        if name.startswith("_") or not callable(function):
            continue
        try:
            source = inspect.getsource(function)
        except (OSError, TypeError) as exc:                   # pragma: no cover -- no source on disk
            raise UnclassifiedActionError(
                f"DominionsEnv.{name} source is unreadable, so it cannot be checked "
                f"for orders writes: {exc}") from exc
        if "self._edit(" in source:
            writers.add(name)
    return writers


def _check_every_order_writer_is_classified() -> None:
    """Refuse an env orders-writer that `ACTION_SPACE` never enumerated.

    `ACTION_SPACE` is the ONLY door from a lane's `ProposedOrder` to the engine:
    `coordinator.Synthesis._validate` rejects any method missing from the tools
    derived here. So a writer added to the env and never enumerated is not
    merely un-callable by an LLM -- every lane proposal naming it is refused,
    every turn, forever, and the game plays on as if the capability did not
    exist. That is exactly what happened to `alchemise`: sixty refusals over
    fifteen live turns while the surplus it was meant to drain kept growing
    (2026-09-16). The import fails loudly instead.
    """
    classified = {entry["method"] for entry in env_mod.ACTION_SPACE} | set(NOT_AGENT_CALLABLE)
    missing = sorted(_order_writers() - classified)
    if missing:
        raise UnclassifiedActionError(
            f"{missing} write orders but are in neither ACTION_SPACE nor "
            "NOT_AGENT_CALLABLE: Synthesis would refuse every proposal naming them")


def _build_tools() -> dict[str, Tool]:
    _check_every_order_writer_is_classified()
    tools: dict[str, Tool] = {}
    for entry in env_mod.ACTION_SPACE:
        if entry["method"] in NOT_AGENT_CALLABLE:
            continue
        # `_derive` raises UnclassifiedActionError for any parameter that is not
        # a typed scalar (a raw record/offset has no scalar annotation), so an
        # entry that belongs in NOT_AGENT_CALLABLE cannot slip through as a tool.
        tools[entry["method"]] = _derive(entry)
    return tools


#: Every agent-callable tool, by verb name. Built once at import from
#: `ACTION_SPACE` + the real method signatures.
TOOLS: dict[str, Tool] = _build_tools()
# Explicit agent adapter: the raw-record env verb remains excluded above.
ADAPTER_TOOLS = {
    "release_troops": Tool(
        "release_troops", (Param("unit_ids", list, True),), True, None, None
    )
}
TOOLS.update(ADAPTER_TOOLS)

DEFAULT_TOOL_CATALOG = ToolCatalog(TOOLS, (
    ToolBundle("movement", ("move", "sneak", "set_map_order")),
    ToolBundle("army_control", ("muster", "release_troops", "script_commander",
                                "script_squad", "script_spell"), includes=("movement",)),
    ToolBundle("recruitment", ("recruit", "trim_recruit_queue", "bid_mercenary",
                               "raise_defense")),
    ToolBundle("magic", ("cast_ritual", "forge_item", "cancel_forge", "alchemise",
                         "transfer_gems", "empower_astral", "equip_commander_item",
                         "equip_research_item")),
    ToolBundle("research", ("set_research_priority", "replace_research_priority")),
    ToolBundle("infrastructure", ("build", "demolish")),
    ToolBundle("diplomacy", ("send_gold", "propose_non_aggression_pact")),
))

#: Which tools take a commander -- what `coordinator.Synthesis` validates against.
NEEDS_COMMANDER: dict[str, bool] = {name: t.needs_commander for name, t in TOOLS.items()}


def available(observation: Observation, capabilities: dict[str, set[int]]) -> dict[str, list[int]]:
    """The turn's mask, from the fog-limited observation ONLY: for every tool
    usable this turn, the `instance_id`s of the commanders that may use it
    (an empty list for a tool that takes no commander). A commander-needing
    tool with no eligible commander is absent -- masked out, exactly as
    `gym_env.action_mask` would zero its verb."""
    out: dict[str, list[int]] = {}
    commanders = observation.commanders
    for name, tool in TOOLS.items():
        if not tool.needs_commander:
            out[name] = []
            continue
        eligible = [c["instance_id"] for c in commanders
                    if tool.usable_by(c.get("type_id"), capabilities)]
        if eligible:
            out[name] = eligible
    return out
