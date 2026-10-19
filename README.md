# Star Fleet Battles and Dominions 6 agents (research extract)

Released for research purposes only. Commercial use requires written permission from Terminus Est AI.

Copyright (c) 2026 Terminus Est AI

## IP notice

Star Fleet Battles is a trademark of Amarillo Design Bureau, Inc. Dominions is a trademark of Illwinter Game Design. This repository is unaffiliated with those companies. No game binaries, rulebook text, scanned manuals, or copied game data files are included. You need your own legal copy of any game to play.

## Why this exists

Star Fleet Battles and Dominions are widely considered two of the most complex wargames ever made. I use them as proxies for high-stakes decision making in extremis under incomplete information: fog of war, authority and timing constraints, and search over courses of action when you cannot see the full board.

## What is in here

### Star Fleet Battles (`sfb/`)
- `agents/` — original agent interfaces (rule-based, LLM-backed, interpretable)
- `src/sfb/ml/coa/` — course-of-action enumerator / scorer (graph-style decision analysis)
- `src/sfb/bridge_crew/` — hierarchical coach / crew decision helpers
- Supporting `protocol/` and `ship/` type modules needed to read the COA code

### Dominions (`dominions/`)
- `agent/` — original decision agents (recruitment, ritual, expansion, combat packaging, etc.)
- `gym/` — research gym wrappers
- `formats/` — original save/order parsers I wrote (not Illwinter source)
- `arena/` and `configs/` — harness pieces

## What is not in here

- Game installs, Steam keys, SSD art, ship databases dumped from the game
- SFBOL bridge / client attach tooling
- Full private engine rule implementations beyond what the agent/search modules need to typecheck as research code
- Training weights and replay dumps

## Claim boundary

The SFB COA / agent code is **not** Lean-verified. Treat it as research software for decision analysis, not a certified rules engine.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest -q sfb/tests/test_ml/test_coa.py  # if local stubs resolve
```

Dominions agents expect turn files from a game you own. Point paths via environment variables; do not hardcode machine paths.

## Limitations

- Without the full private simulation stack, some imports are for study more than one-click play.
- Always keep your own legal game copy separate from this repo.

## License

PolyForm Noncommercial License 1.0.0. See `LICENSE` and `NOTICE`.
