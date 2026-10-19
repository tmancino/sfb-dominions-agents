"""InterpretableAgent -- wraps local HF model with nnsight for Tier 2 MI.

Same prompt pipeline as LLMAgent but captures activations at configurable
layers during each forward pass for post-hoc mechanistic analysis.
"""
from __future__ import annotations

from sfb.interpretability.storage import ActivationStore
from sfb.protocol.game_protocol import ActionType, Observation, PlayerAction

from agents.base_agent import BaseAgent


class InterpretableAgent(BaseAgent):
    """Wraps local HF model with nnsight for activation capture.

    Uses NnsightProvider for inference and stores activation snapshots
    for each decision point. Falls back to HOLD_FIRE on errors.
    """

    def __init__(
        self,
        player_id: str,
        model_name: str = "",
        game_id: str = "",
        capture_layers: list[int] | None = None,
        activations_dir: str = "data/activations",
        max_new_tokens: int = 16,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        super().__init__(player_id, game_id)
        self._model_name = model_name
        self._capture_layers = capture_layers or [0, 4, 8, 12, 16]
        self._max_new_tokens = max_new_tokens
        self._device = device
        self._dtype = dtype
        self._provider = None  # NnsightProvider, loaded lazily
        self._activation_store = ActivationStore(activations_dir)
        self._decision_count = 0

    def get_player_type(self) -> str:
        return "interpretable"

    def _ensure_provider(self) -> None:
        """Lazy-init the NnsightProvider."""
        if self._provider is not None:
            return

        try:
            from agents.llm.providers.nnsight_provider import NnsightProvider
            self._provider = NnsightProvider(
                model_name=self._model_name,
                capture_layers=self._capture_layers,
                max_new_tokens=self._max_new_tokens,
                device=self._device,
                dtype=self._dtype,
            )
        except ImportError:
            pass

    async def decide(self, observation: Observation) -> PlayerAction:
        """Generate action with activation capture.

        1. Lazy-init NnsightProvider
        2. Build prompt from observation
        3. Generate with nnsight capture
        4. Store activations
        5. Parse and return action
        6. Fallback to HOLD_FIRE on error
        """
        self._decision_count += 1
        decision_id = f"{self._game_id}_{self._player_id}_{self._decision_count}"

        ship_id = self._get_own_ship_id(observation)

        try:
            self._ensure_provider()
            if self._provider is None:
                raise RuntimeError("NnsightProvider unavailable (nnsight not installed)")

            # Build prompt from observation
            prompt = self._build_prompt(observation)

            # Generate with activation capture
            response = await self._provider.generate(prompt)

            # Store activations if captured
            activations = self._provider.get_last_activations()
            if activations is not None:
                activations.decision_id = decision_id
                activations.metadata = self._game_state_scalars(observation, ship_id)
                self._activation_store.save_snapshot(activations, self._game_id)

            # Parse response into action
            action = self._parse_response(
                response.text, observation, ship_id, decision_id,
            )
            return action

        except Exception:
            # Fallback: HOLD_FIRE
            return PlayerAction(
                player_id=self._player_id,
                ship_id=ship_id,
                action_type=ActionType.HOLD_FIRE,
                params={"decision_id": decision_id, "fallback": True},
            )

    def _get_own_ship_id(self, observation: Observation) -> str:
        """Find the ship owned by this player in the observation."""
        for ship_id, ship in observation.visible_state.ships.items():
            if ship.owner_id == self._player_id:
                return ship_id
        ships = list(observation.visible_state.ships.keys())
        return ships[0] if ships else self._player_id

    def _game_state_scalars(self, observation: Observation, own_ship_id: str) -> dict:
        """Numeric game-state summary stored alongside the activation snapshot.

        These become the per-decision concepts/labels the SAE-correlation and
        linear-probe analyses read (no model internals required to compute them).
        """
        clock = observation.visible_state.clock
        meta: dict = {"turn": int(clock.turn), "impulse": int(clock.impulse)}

        own = observation.visible_state.ships.get(own_ship_id)
        enemy = next(
            (s for sid, s in observation.visible_state.ships.items()
             if s.owner_id != self._player_id),
            None,
        )
        if own is not None:
            meta["own_speed"] = float(getattr(own, "speed", 0) or 0)
        if own is not None and enemy is not None:
            # Hex (axial) distance to the nearest enemy = the "target_range" concept.
            dq = own.position.q - enemy.position.q
            dr = own.position.r - enemy.position.r
            meta["target_range"] = float(
                (abs(dq) + abs(dr) + abs(dq + dr)) / 2
            )
        meta["n_visible_ships"] = len(observation.visible_state.ships)
        return meta

    def _build_prompt(self, observation: Observation) -> str:
        """Build action prompt from observation data."""
        clock = observation.visible_state.clock
        lines = [
            f"Turn {clock.turn}, Impulse {clock.impulse}, Phase {clock.phase.name}.",
            f"Legal actions: {[a.name for a in observation.legal_actions]}",
            "",
        ]
        for sid, snap in observation.visible_state.ships.items():
            lines.append(
                f"{sid} ({snap.ship_class}): pos=({snap.position.q},{snap.position.r}), "
                f"speed={snap.speed}, facing={snap.facing.name}"
            )
        lines.append("")
        lines.append("Choose one legal action. Reply with just the action name.")
        return "\n".join(lines)

    def _parse_response(
        self,
        text: str,
        observation: Observation,
        ship_id: str,
        decision_id: str,
    ) -> PlayerAction:
        """Parse LLM text response into a PlayerAction."""
        text_upper = text.strip().upper()
        for action_type in observation.legal_actions:
            if action_type.name in text_upper:
                return PlayerAction(
                    player_id=self._player_id,
                    ship_id=ship_id,
                    action_type=action_type,
                    params={"decision_id": decision_id},
                )
        # Default to first legal action or HOLD_FIRE
        fallback = observation.legal_actions[0] if observation.legal_actions else ActionType.HOLD_FIRE
        return PlayerAction(
            player_id=self._player_id,
            ship_id=ship_id,
            action_type=fallback,
            params={"decision_id": decision_id, "parse_fallback": True},
        )

    def get_activation_store(self) -> ActivationStore:
        """Access the activation store for post-hoc analysis."""
        return self._activation_store
