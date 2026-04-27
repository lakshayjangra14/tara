"""
TARS Planner — Multi-Step Action Planning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Handles sequences of actions that require multiple steps.

Examples:
    "Patrol the room" → [move forward 2s, turn right, move forward 2s, ...]
    "Search for a cup" → [scan left, scan right, describe scene, ...]

Plans are cancellable and interruptible — if a sensor detects
an obstacle or the user speaks, the plan is paused/cancelled.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger("tars.agent.planner")


class ActionStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Action:
    """Single step in a plan."""
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    status: ActionStatus = ActionStatus.PENDING
    result: str = ""
    started_at: float = 0.0
    completed_at: float = 0.0


@dataclass
class Plan:
    """Sequence of actions to execute."""
    name: str
    actions: list[Action] = field(default_factory=list)
    current_index: int = 0
    status: ActionStatus = ActionStatus.PENDING
    created_at: float = field(default_factory=time.time)
    interruptible: bool = True  # Can be paused by user input

    @property
    def current_action(self) -> Action | None:
        if 0 <= self.current_index < len(self.actions):
            return self.actions[self.current_index]
        return None

    @property
    def progress(self) -> str:
        completed = sum(1 for a in self.actions if a.status == ActionStatus.COMPLETED)
        return f"{completed}/{len(self.actions)}"


class Planner:
    """
    Manages multi-step action plans.
    
    Plans are queued and executed sequentially. Each step
    publishes events to the event bus, and the planner
    waits for completion before moving to the next step.
    """

    def __init__(self):
        self._current_plan: Plan | None = None
        self._plan_queue: asyncio.Queue[Plan] = asyncio.Queue()
        self._cancelled = False

    @property
    def current_plan(self) -> Plan | None:
        return self._current_plan

    @property
    def is_busy(self) -> bool:
        return self._current_plan is not None and self._current_plan.status == ActionStatus.RUNNING

    def create_plan(self, name: str, actions: list[dict]) -> Plan:
        """
        Create a plan from a list of action dicts.
        
        Args:
            name: Human-readable plan name
            actions: List of {"name": "...", "params": {...}} dicts
        """
        plan = Plan(
            name=name,
            actions=[
                Action(name=a["name"], params=a.get("params", {}))
                for a in actions
            ],
        )
        logger.info("Plan created: '%s' with %d steps", name, len(plan.actions))
        return plan

    async def enqueue(self, plan: Plan) -> None:
        """Add a plan to the execution queue."""
        await self._plan_queue.put(plan)
        logger.info("Plan enqueued: '%s'", plan.name)

    def cancel_current(self) -> bool:
        """Cancel the currently executing plan."""
        if self._current_plan and self._current_plan.status == ActionStatus.RUNNING:
            self._current_plan.status = ActionStatus.CANCELLED
            self._cancelled = True
            logger.info("Plan cancelled: '%s'", self._current_plan.name)
            return True
        return False

    async def execute_plan(
        self,
        plan: Plan,
        step_executor: Any,  # async callable(Action) -> str
    ) -> Plan:
        """
        Execute a plan step by step.
        
        Args:
            plan: The plan to execute
            step_executor: Async function that executes a single Action
                          and returns a result string
        """
        self._current_plan = plan
        self._cancelled = False
        plan.status = ActionStatus.RUNNING

        logger.info("Executing plan: '%s' (%d steps)", plan.name, len(plan.actions))

        for i, action in enumerate(plan.actions):
            if self._cancelled:
                action.status = ActionStatus.CANCELLED
                continue

            plan.current_index = i
            action.status = ActionStatus.RUNNING
            action.started_at = time.time()

            logger.info(
                "Plan '%s' step %d/%d: %s",
                plan.name, i + 1, len(plan.actions), action.name,
            )

            try:
                result = await step_executor(action)
                action.result = result
                action.status = ActionStatus.COMPLETED
                action.completed_at = time.time()
            except asyncio.CancelledError:
                action.status = ActionStatus.CANCELLED
                plan.status = ActionStatus.CANCELLED
                break
            except Exception as e:
                action.status = ActionStatus.FAILED
                action.result = str(e)
                logger.exception("Plan step failed: %s", action.name)
                plan.status = ActionStatus.FAILED
                break

        if not self._cancelled and plan.status == ActionStatus.RUNNING:
            plan.status = ActionStatus.COMPLETED
            logger.info("Plan completed: '%s' (%s)", plan.name, plan.progress)

        self._current_plan = None
        return plan

    # ── Pre-built plan templates ─────────────────────────────

    @staticmethod
    def patrol_plan(duration_per_step: float = 2.0) -> Plan:
        """Create a simple room patrol pattern."""
        return Plan(
            name="Room Patrol",
            actions=[
                Action(name="move", params={"direction": "forward", "speed": 0.5, "duration": duration_per_step}),
                Action(name="scan", params={"direction": "right"}),
                Action(name="move", params={"direction": "right", "speed": 0.3, "duration": 1.0}),
                Action(name="move", params={"direction": "forward", "speed": 0.5, "duration": duration_per_step}),
                Action(name="scan", params={"direction": "left"}),
                Action(name="move", params={"direction": "left", "speed": 0.3, "duration": 1.0}),
            ],
        )

    @staticmethod
    def search_plan(target: str) -> Plan:
        """Create a scan-and-search plan for finding an object."""
        return Plan(
            name=f"Search for {target}",
            actions=[
                Action(name="describe_scene", params={}),
                Action(name="move", params={"direction": "left", "speed": 0.3, "duration": 1.0}),
                Action(name="describe_scene", params={}),
                Action(name="move", params={"direction": "right", "speed": 0.3, "duration": 2.0}),
                Action(name="describe_scene", params={}),
            ],
        )
