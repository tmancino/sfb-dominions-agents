"""Playbook and play NAMES: one convention, dynamic enough for any situation, unique per play.

Plain English. Once plays are bred, specialised and traded between empires, "the archer play"
stops being a name and starts being an ambiguity. A play needs an id that says, in order, WHO
is playing, WHEN in the game, WHO they are fighting, WHAT they are trying to do, and any
narrowing that distinguishes a specialised child from the base it grew off.

    ulm.ma.early.indep-archer.assault.v1
    ulm.ma.mid.marignon.defend.fort.v2
    ulm.ma.late.indep-giant.assault.forest.v1

Segments, left to right, general to specific:

| segment | vocabulary | example |
|---|---|---|
| `nation` | the nation file without its era prefix | `ulm`, `marignon` |
| `era` | `ea` / `ma` / `la` | `ma` |
| `phase` | `early` / `mid` / `late`, by turn band | `early` |
| `opponent` | `indep-<dominant role>`, a nation name, or `unknown` | `indep-archer` |
| `intent` | what this play is FOR | `assault`, `defend`, `siege`, `raid`, `screen`, `withdraw` |
| `qualifier`* | zero or more narrowings, each from a stated vocabulary | `fort`, `forest`, `outnumbered` |
| `version` | `vN`, bumped when the play's genes change | `v1` |

Two rules make it usable as a key:

* **A child extends its parent.** A specialisation adds exactly one qualifier segment and
  resets to `v1`, so `parent_of()` is a string operation and a family is a prefix scan --
  which is what lets the outcome ledger compare a child against the base it grew off.
* **The id is not the identity on its own.** The identity is `<id>@<fingerprint>`, where the
  fingerprint is `Playbook.fingerprint()` (the genes AND the role taxonomy). Two agents may
  hold `ulm.ma.early.indep-archer.assault.v1` with different numbers; the fingerprint tells
  them apart, and the ledger stores both.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

ERAS = ("ea", "ma", "la")
PHASES = ("early", "mid", "late")
INTENTS = ("assault", "defend", "siege", "raid", "screen", "withdraw", "hold")
#: Narrowings a specialised child may add. Extend deliberately: every qualifier is a claim
#: that the situation it names is genuinely different, and the ledger has to be able to
#: measure it (documents/strategy-graph-and-playbooks.md, "how a pack grows").
QUALIFIERS = ("fort", "forest", "mountain", "swamp", "waste", "cave", "water",
              "outnumbered", "outnumbering", "sieged", "ambushed", "night", "winter")

#: Turn bands for `phase`. GA-tunable, and stated here so two runs cannot disagree silently.
PHASE_BANDS = ((1, 12, "early"), (13, 35, "mid"), (36, 10_000, "late"))

_SEGMENT = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class PlayNameError(ValueError):
    """A play id that does not follow the convention -- refused at load, never guessed."""


@dataclass(frozen=True)
class PlayName:
    nation: str
    era: str
    phase: str
    opponent: str
    intent: str
    qualifiers: tuple[str, ...] = ()
    version: int = 1

    def __str__(self) -> str:
        parts = [self.nation, self.era, self.phase, self.opponent, self.intent, *self.qualifiers, f"v{self.version}"]
        return ".".join(parts)

    @property
    def family(self) -> str:
        """The id without version or qualifiers -- every specialisation of this situation."""
        return ".".join([self.nation, self.era, self.phase, self.opponent, self.intent])

    def child(self, qualifier: str) -> "PlayName":
        """A specialisation: one more narrowing, back to v1 (see the module docstring)."""
        if qualifier not in QUALIFIERS:
            raise PlayNameError(f"qualifier {qualifier!r} is not in the stated vocabulary {QUALIFIERS}")
        if qualifier in self.qualifiers:
            raise PlayNameError(f"{self} already carries qualifier {qualifier!r}")
        return replace(self, qualifiers=(*self.qualifiers, qualifier), version=1)

    def next_version(self) -> "PlayName":
        return replace(self, version=self.version + 1)

    @property
    def parent(self) -> "PlayName | None":
        """The play this one was specialised off, or None for a base play."""
        return replace(self, qualifiers=self.qualifiers[:-1], version=1) if self.qualifiers else None


def parse(text: str) -> PlayName:
    parts = text.split(".")
    if len(parts) < 6:
        raise PlayNameError(f"{text!r}: expected nation.era.phase.opponent.intent[.qualifier...].vN")
    nation, era, phase, opponent, intent, *rest = parts
    if not rest or not re.fullmatch(r"v\d+", rest[-1]):
        raise PlayNameError(f"{text!r}: the last segment must be a version like 'v1'")
    version = int(rest[-1][1:])
    qualifiers = tuple(rest[:-1])
    for segment in (nation, era, phase, opponent, intent, *qualifiers):
        if not _SEGMENT.match(segment):
            raise PlayNameError(f"{text!r}: segment {segment!r} must be lowercase letters, digits or hyphens")
    if era not in ERAS:
        raise PlayNameError(f"{text!r}: era must be one of {ERAS}")
    if phase not in PHASES:
        raise PlayNameError(f"{text!r}: phase must be one of {PHASES}")
    if intent not in INTENTS:
        raise PlayNameError(f"{text!r}: intent must be one of {INTENTS}")
    bad = [q for q in qualifiers if q not in QUALIFIERS]
    if bad:
        raise PlayNameError(f"{text!r}: qualifiers {bad} are not in the stated vocabulary")
    return PlayName(nation, era, phase, opponent, intent, qualifiers, version)


def phase_of(turn: int) -> str:
    for low, high, name in PHASE_BANDS:
        if low <= turn <= high:
            return name
    return PHASES[-1]


def opponent_of(profile) -> str:
    """The `opponent` segment for a `tactics.force.ForceProfile`: a nation's own name when we
    know it, else `indep-<the role that dominates the force>`, else `unknown`."""
    if profile is None or not profile.known:
        return "unknown"
    if profile.nation:
        return f"n{profile.nation}"                 # a nation id; the pack maps it to a name
    shares = profile.shares
    if not shares:
        return "indep"
    # role names carry underscores (`light_infantry`); segments are hyphen-separated, so
    # normalise rather than reject -- a live game died on this at turn 3 (2026-09-03)
    return f"indep-{max(shares, key=shares.get).replace('_', '-')}"


def name_for(nation: str, era: str, turn: int, profile, intent: str, *,
             qualifiers: tuple[str, ...] = (), version: int = 1) -> PlayName:
    """Build the id for a play chosen in THIS situation -- the ledger key."""
    return parse(".".join([nation, era, phase_of(turn), opponent_of(profile), intent,
                           *qualifiers, f"v{version}"]))


def identity(play_id: str, fingerprint: str) -> str:
    """`<id>@<fingerprint>` -- two agents may hold the same id with different genes."""
    return f"{play_id}@{fingerprint}"
