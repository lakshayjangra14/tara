"""
Agent + Personality Tests
Run: pytest tars/tests/test_agent.py -v
"""

import asyncio
import pytest

from tars.core.config import TarsConfig, PersonalityConfig
from tars.core.event_bus import EventBus, Event
from tars.agent.personality import PersonalityEngine
from tars.agent.agent import Agent, WorldState
from tars.agent.planner import Planner, Plan, Action, ActionStatus


# ═══════════════════════════════════════════════════════════
# PERSONALITY ENGINE TESTS
# ═══════════════════════════════════════════════════════════

class TestPersonalityEngine:
    def _engine(self, **overrides) -> PersonalityEngine:
        kwargs = {
            "humor_level": 75,
            "sarcasm_level": 40,
            "verbosity": "concise",
            "tone": "casual",
        }
        kwargs.update(overrides)
        return PersonalityEngine(PersonalityConfig(**kwargs))

    def test_build_system_prompt_contains_identity(self):
        engine = self._engine()
        prompt = engine.build_system_prompt()
        assert "TARS" in prompt
        assert "tactical AI robot assistant" in prompt

    def test_humor_level_affects_prompt(self):
        low = self._engine(humor_level=5).build_system_prompt()
        high = self._engine(humor_level=90).build_system_prompt()
        assert "serious" in low.lower() or "never" in low.lower()
        assert "comedian" in high.lower() or "humor" in high.lower()

    def test_sarcasm_level_affects_prompt(self):
        low = self._engine(sarcasm_level=5).build_system_prompt()
        high = self._engine(sarcasm_level=90).build_system_prompt()
        assert "earnest" in low.lower() or "no sarcasm" in low.lower()
        assert "sarcasm" in high.lower()

    def test_tone_affects_prompt(self):
        formal = self._engine(tone="formal").build_system_prompt()
        military = self._engine(tone="military").build_system_prompt()
        assert "professional" in formal.lower() or "formal" in formal.lower()
        assert "military" in military.lower()

    def test_verbosity_affects_prompt(self):
        minimal = self._engine(verbosity="minimal").build_system_prompt()
        verbose = self._engine(verbosity="verbose").build_system_prompt()
        assert "brief" in minimal.lower() or "1-2" in minimal
        assert "comprehensive" in verbose.lower() or "detailed" in verbose.lower()

    def test_set_parameter_at_runtime(self):
        engine = self._engine(humor_level=50)
        engine.set_parameter("humor_level", 90)
        assert engine.get_parameter("humor_level") == 90

    def test_set_invalid_parameter_raises(self):
        engine = self._engine()
        with pytest.raises(ValueError):
            engine.set_parameter("nonexistent", 42)

    def test_set_invalid_value_rollback(self):
        engine = self._engine(humor_level=50)
        with pytest.raises(ValueError):
            engine.set_parameter("humor_level", 200)
        # Should rollback to original
        assert engine.get_parameter("humor_level") == 50

    def test_state_context_injected(self):
        engine = self._engine()
        engine.update_state("vision", "I see a cup")
        prompt = engine.build_system_prompt()
        assert "I see a cup" in prompt

    def test_clear_state(self):
        engine = self._engine()
        engine.update_state("vision", "cup")
        engine.clear_state()
        prompt = engine.build_system_prompt()
        assert "cup" not in prompt

    def test_parse_set_humor(self):
        engine = self._engine()
        result = engine.parse_adjustment_command("set humor to 30")
        assert result == ("humor_level", 30)

    def test_parse_set_sarcasm(self):
        engine = self._engine()
        result = engine.parse_adjustment_command("set sarcasm to 80")
        assert result == ("sarcasm_level", 80)

    def test_parse_tone_change(self):
        engine = self._engine()
        result = engine.parse_adjustment_command("be formal")
        assert result == ("tone", "formal")

    def test_parse_verbosity_change(self):
        engine = self._engine()
        result = engine.parse_adjustment_command("be brief")
        assert result == ("verbosity", "minimal")

    def test_parse_relative_increase(self):
        engine = self._engine(humor_level=50)
        result = engine.parse_adjustment_command("more humor")
        assert result == ("humor_level", 70)  # +20

    def test_parse_unrelated_text(self):
        engine = self._engine()
        result = engine.parse_adjustment_command("what is the weather?")
        assert result is None

    def test_status_summary(self):
        engine = self._engine()
        summary = engine.get_status_summary()
        assert "humor=75%" in summary
        assert "sarcasm=40%" in summary


# ═══════════════════════════════════════════════════════════
# AGENT TESTS (mock mode — no API key needed)
# ═══════════════════════════════════════════════════════════

class TestAgent:
    @pytest.fixture
    def setup(self):
        config = TarsConfig()  # Defaults — no API key = mock mode
        bus = EventBus()
        agent = Agent(config, bus)
        return agent, bus

    @pytest.mark.asyncio
    async def test_initialize(self, setup):
        agent, bus = setup
        await agent.initialize()
        assert len(agent.tools) > 0
        assert bus.get_subscriber_count() > 0

    @pytest.mark.asyncio
    async def test_mock_response(self, setup):
        agent, bus = setup
        await agent.initialize()
        response = await agent.process_text_input("hello")
        assert isinstance(response, str)
        assert len(response) > 0

    @pytest.mark.asyncio
    async def test_personality_command(self, setup):
        agent, bus = setup
        await agent.initialize()
        response = await agent.process_text_input("set humor to 30")
        assert "humor=30%" in response
        assert agent.personality.get_parameter("humor_level") == 30

    @pytest.mark.asyncio
    async def test_user_speech_event(self, setup):
        agent, bus = setup
        await agent.initialize()
        await bus.publish("user_speech_text", {"text": "hello"}, source="voice")
        # Input should be queued
        assert not agent._pending_inputs.empty()

    @pytest.mark.asyncio
    async def test_vision_event_updates_world(self, setup):
        agent, bus = setup
        await agent.initialize()
        await bus.publish(
            "vision_detection",
            {"objects": [{"label": "cup", "confidence": 0.9}], "faces": [], "scene": "desk"},
            source="vision",
        )
        assert len(agent.world.detected_objects) == 1
        assert agent.world.detected_objects[0]["label"] == "cup"

    @pytest.mark.asyncio
    async def test_sensor_event_updates_world(self, setup):
        agent, bus = setup
        await agent.initialize()
        await bus.publish(
            "sensor_data",
            {"distance_cm": 25.3, "ir_left": True, "battery_v": 11.2},
            source="hardware",
        )
        assert agent.world.distance_cm == 25.3
        assert agent.world.ir_left is True

    @pytest.mark.asyncio
    async def test_mock_what_do_you_see(self, setup):
        agent, bus = setup
        await agent.initialize()
        # Inject vision data
        agent.world.detected_objects = [
            {"label": "cup", "confidence": 0.9},
            {"label": "laptop", "confidence": 0.8},
        ]
        response = await agent.process_text_input("what do you see?")
        assert "cup" in response
        assert "laptop" in response

    @pytest.mark.asyncio
    async def test_conversation_history_grows(self, setup):
        agent, bus = setup
        await agent.initialize()
        await agent.process_text_input("hello")
        await agent.process_text_input("how are you?")
        # 2 user turns + 2 assistant turns = 4
        assert len(agent.conversation) == 4

    @pytest.mark.asyncio
    async def test_response_published_to_bus(self, setup):
        agent, bus = setup
        await agent.initialize()
        chunks = []
        async def capture(event):
            chunks.append(event.data)
        bus.subscribe("agent_response_chunk", capture)

        await agent.process_text_input("hello")
        assert len(chunks) == 1
        assert chunks[0]["is_final"] is True

    @pytest.mark.asyncio
    async def test_shutdown(self, setup):
        agent, bus = setup
        await agent.initialize()
        subs_before = bus.get_subscriber_count()
        await agent.shutdown()
        assert bus.get_subscriber_count() < subs_before


# ═══════════════════════════════════════════════════════════
# PLANNER TESTS
# ═══════════════════════════════════════════════════════════

class TestPlanner:
    def test_create_plan(self):
        planner = Planner()
        plan = planner.create_plan("test", [
            {"name": "step1", "params": {"x": 1}},
            {"name": "step2"},
        ])
        assert plan.name == "test"
        assert len(plan.actions) == 2
        assert plan.actions[0].params == {"x": 1}

    @pytest.mark.asyncio
    async def test_execute_plan(self):
        planner = Planner()
        plan = planner.create_plan("test", [
            {"name": "a"}, {"name": "b"}, {"name": "c"},
        ])
        results = []
        async def executor(action):
            results.append(action.name)
            return f"done_{action.name}"

        finished = await planner.execute_plan(plan, executor)
        assert finished.status == ActionStatus.COMPLETED
        assert results == ["a", "b", "c"]
        assert finished.progress == "3/3"

    @pytest.mark.asyncio
    async def test_cancel_plan(self):
        planner = Planner()
        plan = planner.create_plan("test", [
            {"name": "a"}, {"name": "b"}, {"name": "c"},
        ])

        async def slow_executor(action):
            if action.name == "b":
                planner.cancel_current()
            return "done"

        finished = await planner.execute_plan(plan, slow_executor)
        # a=completed, b=completed (cancel happens after), c=cancelled
        assert plan.actions[0].status == ActionStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_plan_failure(self):
        planner = Planner()
        plan = planner.create_plan("test", [
            {"name": "a"}, {"name": "fail"}, {"name": "c"},
        ])

        async def failing_executor(action):
            if action.name == "fail":
                raise RuntimeError("broken")
            return "done"

        finished = await planner.execute_plan(plan, failing_executor)
        assert finished.status == ActionStatus.FAILED
        assert plan.actions[1].status == ActionStatus.FAILED

    def test_patrol_plan_template(self):
        plan = Planner.patrol_plan()
        assert plan.name == "Room Patrol"
        assert len(plan.actions) == 6

    def test_search_plan_template(self):
        plan = Planner.search_plan("cup")
        assert "cup" in plan.name
        assert len(plan.actions) > 0
