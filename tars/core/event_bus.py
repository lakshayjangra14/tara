"""
TARS Event Bus
~~~~~~~~~~~~~~
Async publish/subscribe event system. All modules communicate through this.

Design:
- Modules publish named events with data payloads
- Other modules subscribe callbacks to event names
- Callbacks run as asyncio tasks (non-blocking)
- Errors in one subscriber don't crash others
- Supports priority ordering and one-shot subscriptions

Usage:
    bus = EventBus()
    bus.subscribe("user_speech_text", my_handler)
    await bus.publish("user_speech_text", {"text": "hello"})
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Coroutine

logger = logging.getLogger("tars.core.event_bus")


class Priority(IntEnum):
    """Subscriber priority. Lower number = called first."""
    CRITICAL = 0
    HIGH = 10
    NORMAL = 50
    LOW = 90


@dataclass
class Event:
    """Wrapper around event data with metadata."""
    name: str
    data: Any
    timestamp: float = field(default_factory=time.time)
    source: str = "unknown"


@dataclass
class _Subscriber:
    """Internal subscriber record."""
    callback: Callable[[Event], Coroutine]
    priority: Priority
    one_shot: bool  # If True, auto-unsubscribe after first call
    source: str  # Which module registered this


class EventBus:
    """
    Async event bus with pub/sub pattern.
    
    All inter-module communication flows through here.
    Modules never import each other — they publish and subscribe to events.
    
    Features:
    - Priority ordering: CRITICAL subscribers run before LOW ones
    - One-shot subscriptions: auto-unsubscribe after first delivery
    - Error isolation: one subscriber's exception doesn't affect others
    - Event history: keeps last N events for debugging
    - Metrics: tracks publish/subscribe counts per event
    """

    def __init__(self, history_size: int = 100):
        self._subscribers: dict[str, list[_Subscriber]] = {}
        self._history: list[Event] = []
        self._history_size = history_size
        self._metrics: dict[str, dict[str, int]] = {}  # event_name -> {published, delivered, errors}
        self._lock = asyncio.Lock()

    def subscribe(
        self,
        event_name: str,
        callback: Callable[[Event], Coroutine],
        priority: Priority = Priority.NORMAL,
        one_shot: bool = False,
        source: str = "unknown",
    ) -> None:
        """
        Register a callback for an event.
        
        Args:
            event_name: Name of the event to listen for
            callback: Async function that receives an Event object
            priority: Execution order (lower = first)
            one_shot: If True, automatically unsubscribe after first call
            source: Name of the subscribing module (for logging/debugging)
        """
        sub = _Subscriber(
            callback=callback,
            priority=priority,
            one_shot=one_shot,
            source=source,
        )

        if event_name not in self._subscribers:
            self._subscribers[event_name] = []

        self._subscribers[event_name].append(sub)
        # Keep sorted by priority
        self._subscribers[event_name].sort(key=lambda s: s.priority)

        logger.debug(
            "Subscribed: %s -> %s (priority=%s, one_shot=%s)",
            source, event_name, priority.name, one_shot,
        )

    def unsubscribe(self, event_name: str, callback: Callable) -> bool:
        """
        Remove a specific callback from an event.
        
        Returns True if the callback was found and removed.
        """
        if event_name not in self._subscribers:
            return False

        original_len = len(self._subscribers[event_name])
        self._subscribers[event_name] = [
            s for s in self._subscribers[event_name]
            if s.callback is not callback
        ]
        removed = len(self._subscribers[event_name]) < original_len

        if removed:
            logger.debug("Unsubscribed callback from %s", event_name)

        return removed

    def unsubscribe_all(self, source: str) -> int:
        """
        Remove all subscriptions from a specific source module.
        Useful when a module shuts down.
        
        Returns the number of subscriptions removed.
        """
        count = 0
        for event_name in self._subscribers:
            original_len = len(self._subscribers[event_name])
            self._subscribers[event_name] = [
                s for s in self._subscribers[event_name]
                if s.source != source
            ]
            count += original_len - len(self._subscribers[event_name])

        if count > 0:
            logger.info("Unsubscribed all %d callbacks from source: %s", count, source)

        return count

    async def publish(
        self,
        event_name: str,
        data: Any = None,
        source: str = "unknown",
    ) -> int:
        """
        Publish an event to all subscribers.
        
        Subscribers are called in priority order. Errors in one subscriber
        do not prevent others from being called.
        
        Args:
            event_name: Name of the event
            data: Payload data (any type)
            source: Name of the publishing module
            
        Returns:
            Number of subscribers that were notified
        """
        event = Event(name=event_name, data=data, source=source)

        # Track history
        self._history.append(event)
        if len(self._history) > self._history_size:
            self._history = self._history[-self._history_size:]

        # Track metrics
        if event_name not in self._metrics:
            self._metrics[event_name] = {"published": 0, "delivered": 0, "errors": 0}
        self._metrics[event_name]["published"] += 1

        subscribers = self._subscribers.get(event_name, [])
        if not subscribers:
            logger.debug("Event '%s' published but no subscribers", event_name)
            return 0

        delivered = 0
        one_shots_to_remove: list[_Subscriber] = []

        for sub in subscribers:
            try:
                await sub.callback(event)
                delivered += 1
                self._metrics[event_name]["delivered"] += 1

                if sub.one_shot:
                    one_shots_to_remove.append(sub)

            except Exception:
                self._metrics[event_name]["errors"] += 1
                logger.exception(
                    "Error in subscriber %s for event '%s'",
                    sub.source, event_name,
                )

        # Clean up one-shot subscribers
        for sub in one_shots_to_remove:
            self._subscribers[event_name].remove(sub)

        logger.debug(
            "Event '%s' from %s → %d/%d delivered",
            event_name, source, delivered, len(subscribers),
        )

        return delivered

    async def publish_async(
        self,
        event_name: str,
        data: Any = None,
        source: str = "unknown",
    ) -> None:
        """
        Publish an event and run all subscriber callbacks as concurrent tasks.
        
        Unlike publish(), this doesn't wait for callbacks to complete.
        Use this for fire-and-forget events where you don't need to know
        if subscribers succeeded.
        """
        event = Event(name=event_name, data=data, source=source)

        self._history.append(event)
        if len(self._history) > self._history_size:
            self._history = self._history[-self._history_size:]

        if event_name not in self._metrics:
            self._metrics[event_name] = {"published": 0, "delivered": 0, "errors": 0}
        self._metrics[event_name]["published"] += 1

        subscribers = self._subscribers.get(event_name, [])
        for sub in subscribers:
            asyncio.create_task(self._safe_call(sub, event, event_name))

    async def _safe_call(
        self, sub: _Subscriber, event: Event, event_name: str
    ) -> None:
        """Execute a subscriber callback with error isolation."""
        try:
            await sub.callback(event)
            self._metrics[event_name]["delivered"] += 1

            if sub.one_shot and event_name in self._subscribers:
                try:
                    self._subscribers[event_name].remove(sub)
                except ValueError:
                    pass

        except Exception:
            self._metrics[event_name]["errors"] += 1
            logger.exception(
                "Error in async subscriber %s for event '%s'",
                sub.source, event_name,
            )

    def get_history(
        self, event_name: str | None = None, limit: int = 20
    ) -> list[Event]:
        """
        Get recent event history, optionally filtered by event name.
        Useful for debugging.
        """
        if event_name:
            filtered = [e for e in self._history if e.name == event_name]
        else:
            filtered = list(self._history)

        return filtered[-limit:]

    def get_metrics(self) -> dict[str, dict[str, int]]:
        """Get publish/delivery/error counts per event type."""
        return dict(self._metrics)

    def get_subscriber_count(self, event_name: str | None = None) -> int:
        """Get total subscriber count, optionally for a specific event."""
        if event_name:
            return len(self._subscribers.get(event_name, []))
        return sum(len(subs) for subs in self._subscribers.values())

    def list_events(self) -> list[str]:
        """List all event names that have subscribers."""
        return list(self._subscribers.keys())

    def reset(self) -> None:
        """Clear all subscribers, history, and metrics. Used in testing."""
        self._subscribers.clear()
        self._history.clear()
        self._metrics.clear()
        logger.info("Event bus reset")
