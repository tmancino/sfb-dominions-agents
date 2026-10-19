"""Player interface contract -- all player types implement this.

Player types per the architecture:
- Human: via WebSocket (web UI)
- API LLM: OpenAI/Gemini/Claude via SDK
- Local Model: vLLM/Ollama with activation capture
- RL Agent: Direct Python, PPO/AlphaZero
- CLI: Interactive terminal
- OrderFile: Pre-loaded turn orders from file
"""
from abc import ABC, abstractmethod

from .game_protocol import Observation, PlayerAction, TurnOrders


class PlayerInterface(ABC):
    """Contract that ALL player types implement.

    The game loop calls the same methods regardless of player type.
    Two modes:
    - Impulse-by-impulse: request_action() called per decision point
    - Full-turn orders: submit_turn_orders() called once per turn, orders queued
    """

    @abstractmethod
    async def request_action(self, observation: Observation) -> PlayerAction:
        """Given an observation, return the player's chosen action."""
        ...

    async def submit_turn_orders(self, observation: Observation) -> TurnOrders | None:
        """Submit complete turn orders (EAF + impulse-by-impulse actions).

        Override for players that submit full-turn orders (order files, board-game style).
        Returns None if this player uses impulse-by-impulse mode.
        """
        return None

    @abstractmethod
    def get_player_type(self) -> str:
        """Return player type identifier: 'human', 'api_llm', 'local_model', 'rl', 'cli', 'order_file'"""
        ...

    @abstractmethod
    def get_player_id(self) -> str:
        """Return unique player identifier."""
        ...

    async def request_acknowledgment(
        self, phase_name: str, phase_data: dict
    ) -> None:
        """Notify player of a phase completion and wait for acknowledgment.

        Called after silent phases (Speed Determination, Sensor Lock-On, etc.)
        so the player sees each step of the sequence of play.

        Default: no-op (AI agents don't need to acknowledge).
        Override for human players (WebSocket) to show modal + wait.
        """
        return

    async def on_game_end(self, outcome: dict) -> None:
        """Called after the game ends with the outcome.

        Args:
            outcome: Dict with keys like 'winner', 'result', 'condition',
                     'turns', 'description'. Players can use this for
                     logging, saving training data, cleanup, etc.

        Default: no-op. Override to hook into game completion.
        """
        return

    def supports_turn_orders(self) -> bool:
        """Whether this player submits full-turn orders vs impulse-by-impulse."""
        return False
