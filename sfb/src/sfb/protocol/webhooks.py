"""Webhook/Notification System for Event-Driven Architecture

Decouples game engine from agent implementations through event-driven notifications.
Agents register webhooks that receive notifications when decisions are needed,
then query GameAPI to get observation and submit decisions asynchronously.

This architecture enables:
- Distributed agents (local, HTTP, MCP, etc.)
- Non-blocking decision collection (agents query on their own schedule)
- Better decoupling and testability
- Flexible agent implementations
- ML research with agent introspection

Flow:
  1. Segment handler calls player.request_action(observation)
  2. Player sends "action_required" webhook notification to agent
  3. Agent wakes up and can:
     - Query GameAPI.get_observation() for current state
     - Query GameAPI.query_rules() for rule questions
     - Ask follow-up questions via other tools
  4. Agent submits decision via GameAPI.submit_action()
  5. Game loop waits for submission (with timeout)
  6. Game continues with decision applied
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DecisionNotification:
    """Notification that a decision is required (fire-and-forget).

    Attributes:
        player_id: Which player is deciding
        ship_id: Which ship needs to decide
        segment_code: Which segment this decision belongs to (e.g., "6A2.04")
        legal_actions: What actions are available
        metadata: Additional context (turn, impulse, etc.)
    """
    player_id: str
    ship_id: str
    segment_code: str
    legal_actions: list[str]
    metadata: dict = field(default_factory=dict)


class WebhookHandler(ABC):
    """Base class for agent notification webhooks.

    Webhooks are fire-and-forget notifications that agents are subscribed to.
    When a decision is needed, the webhook notifies the agent.
    The agent then queries GameAPI to get observation/state and submits action.

    This enables:
    - Non-blocking agent communication
    - Agents can query state multiple times before deciding
    - Better for distributed/remote agents
    - Natural fit with MCP model (tools + subscriptions)

    Implementations handle different agent types:
    - LocalHandler: synchronous notification to Python player
    - HTTPHandler: POST request to remote agent endpoint
    - MCPHandler: MCP server subscription
    """

    @property
    @abstractmethod
    def handler_id(self) -> str:
        """Unique ID for this handler (typically player_id)."""

    @abstractmethod
    async def on_decision_required(
        self,
        notification: DecisionNotification,
    ) -> None:
        """Notify agent that a decision is required (fire-and-forget).

        The agent will then:
        1. Optionally query GameAPI for observation/rules/etc.
        2. Decide on an action
        3. Submit action via GameAPI.submit_action()

        This method should NOT block waiting for the decision.
        It just delivers the notification.

        Args:
            notification: The decision notification
        """


class WebhookRegistry:
    """Manages registered agent notification webhooks.

    A single registry tracks all handlers (local players, remote agents, MCP servers, etc.)
    and notifies them when decisions are required.

    This is purely notification-based: when a decision is needed, we notify the agent.
    The agent then queries GameAPI for state/observation and submits the action.
    """

    def __init__(self):
        self._handlers: dict[str, WebhookHandler] = {}

    def register(self, handler: WebhookHandler) -> None:
        """Register a webhook handler.

        Args:
            handler: WebhookHandler implementation

        Raises:
            ValueError: If handler_id is already registered
        """
        if handler.handler_id in self._handlers:
            raise ValueError(f"Handler {handler.handler_id} already registered")
        self._handlers[handler.handler_id] = handler

    def unregister(self, handler_id: str) -> None:
        """Unregister a webhook handler."""
        self._handlers.pop(handler_id, None)

    def get_handler(self, handler_id: str) -> Optional[WebhookHandler]:
        """Get a registered handler by ID."""
        return self._handlers.get(handler_id)

    def list_handlers(self) -> list[str]:
        """List all registered handler IDs."""
        return list(self._handlers.keys())

    async def notify(
        self,
        notification: DecisionNotification,
        handler_id: Optional[str] = None,
    ) -> None:
        """Notify a handler that a decision is required (fire-and-forget).

        This sends a notification to the agent without waiting for a response.
        The agent will then query GameAPI for state and submit the action.

        Args:
            notification: The decision notification
            handler_id: Which handler to notify. If None, uses player_id

        Raises:
            ValueError: Handler not found
        """
        if handler_id is None:
            handler_id = notification.player_id

        handler = self.get_handler(handler_id)
        if handler is None:
            raise ValueError(f"Handler {handler_id} not found")

        # Fire the notification (don't wait for response)
        try:
            await handler.on_decision_required(notification)
        except Exception as e:
            # Log but don't block game loop on notification errors
            import logging
            logging.error(f"Webhook notification failed for {handler_id}: {e}")
