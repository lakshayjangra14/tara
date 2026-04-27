"""
TARS Agent — The Brain
~~~~~~~~~~~~~~~~~~~~~~
Core decision loop that ties everything together.

The agent continuously:
1. OBSERVE — collect inputs (speech, vision, sensors)
2. THINK  — build context, call LLM, decide action
3. ACT    — speak, move, call tools
4. REFLECT — store in memory, update world state

The agent never sleeps — it runs a continuous async loop.
Between user inputs, it monitors vision and sensors for
autonomous behavior (e.g., "obstacle detected, stopping").

Usage:
    agent = Agent(config, event_bus)
    await agent.initialize()
    await agent.run()  # Blocks — runs the agent loop
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from tars.core.config import TarsConfig
from tars.core.event_bus import EventBus, Event, Priority
from tars.agent.personality import PersonalityEngine

logger = logging.getLogger("tars.agent")


# ── Data structures for the agent's world model ─────────────

@dataclass
class WorldState:
    """
    Everything the agent currently knows about the world.
    Updated continuously from vision, sensors, and conversation.
    """
    # Vision
    detected_objects: list[dict] = field(default_factory=list)
    detected_faces: list[dict] = field(default_factory=list)
    scene_description: str = ""
    last_vision_update: float = 0.0

    # Sensors
    distance_cm: float = -1.0  # -1 = no reading
    ir_left: bool = False
    ir_right: bool = False
    battery_voltage: float = 0.0
    last_sensor_update: float = 0.0

    # Conversation
    last_user_input: str = ""
    last_user_input_time: float = 0.0
    is_user_speaking: bool = False

    # Agent state
    is_moving: bool = False
    current_action: str = ""
    last_response_time: float = 0.0


@dataclass
class ConversationTurn:
    """Single turn in the conversation history."""
    role: str          # "user" | "assistant" | "tool"
    content: str
    timestamp: float = field(default_factory=time.time)
    tool_call_id: str | None = None
    tool_name: str | None = None


# ── Tool definition for LLM function calling ────────────────

@dataclass
class ToolDefinition:
    """Schema for a tool the LLM can call."""
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    handler: Any = None  # Async callable — set at registration


class Agent:
    """
    The central decision-making engine.
    
    Subscribes to events from all modules, maintains world state,
    calls the LLM with full context, and dispatches actions.
    
    The LLM is called with:
    - System prompt (from personality engine)
    - Conversation history (short-term memory)
    - Current world state (vision + sensors)
    - Available tools (function calling schema)
    - Relevant long-term memories (from vector search)
    """

    def __init__(self, config: TarsConfig, event_bus: EventBus):
        self.config = config
        self.bus = event_bus
        self.personality = PersonalityEngine(config.personality)
        self.world = WorldState()
        self.conversation: list[ConversationTurn] = []
        self.tools: dict[str, ToolDefinition] = {}
        self._running = False
        self._llm_client: Any = None
        self._pending_inputs: asyncio.Queue[str] = asyncio.Queue()
        self._loop_interval = 0.1  # 100ms tick rate

    async def initialize(self) -> None:
        """Set up LLM client and subscribe to events."""
        logger.info("Agent initializing...")

        # Initialize Gemini client
        await self._init_llm_client()

        # Register built-in tools
        self._register_builtin_tools()

        # Subscribe to events from other modules
        self.bus.subscribe(
            "user_speech_text",
            self._on_user_speech,
            priority=Priority.HIGH,
            source="agent",
        )
        self.bus.subscribe(
            "vision_detection",
            self._on_vision_detection,
            priority=Priority.NORMAL,
            source="agent",
        )
        self.bus.subscribe(
            "sensor_data",
            self._on_sensor_data,
            priority=Priority.NORMAL,
            source="agent",
        )
        self.bus.subscribe(
            "tool_result",
            self._on_tool_result,
            priority=Priority.HIGH,
            source="agent",
        )

        logger.info("Agent initialized — %d tools registered", len(self.tools))

    async def _init_llm_client(self) -> None:
        """Initialize the Gemini API client."""
        if self.config.llm.provider == "gemini":
            try:
                from google import genai
                api_key = self.config.llm.api_key or self.config.tools.gemini_api_key
                if api_key:
                    self._llm_client = genai.Client(api_key=api_key)
                    logger.info("Gemini client initialized (model=%s)", self.config.llm.model)
                else:
                    logger.warning("No Gemini API key — LLM calls will fail")
                    self._llm_client = None
            except ImportError:
                logger.warning("google-genai not installed — LLM disabled")
                self._llm_client = None
        else:
            logger.info("LLM provider: %s (local mode)", self.config.llm.provider)
            self._llm_client = None

    def _register_builtin_tools(self) -> None:
        """Register tools that the agent can call via the LLM."""

        # ── Personality adjustment ──
        self.register_tool(
            name="adjust_personality",
            description="Adjust TARS personality settings like humor, sarcasm, tone, or verbosity",
            parameters={
                "type": "object",
                "properties": {
                    "parameter": {
                        "type": "string",
                        "enum": ["humor_level", "sarcasm_level", "tone", "verbosity"],
                        "description": "Which personality parameter to change",
                    },
                    "value": {
                        "type": "string",
                        "description": "New value (number 0-100 for levels, or string for tone/verbosity)",
                    },
                },
                "required": ["parameter", "value"],
            },
            handler=self._tool_adjust_personality,
        )

        # ── Scene description ──
        self.register_tool(
            name="describe_scene",
            description="Get a detailed description of what TARS currently sees through its camera",
            parameters={"type": "object", "properties": {}},
            handler=self._tool_describe_scene,
        )

        # ── Movement ──
        self.register_tool(
            name="move",
            description="Move the robot in a direction",
            parameters={
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["forward", "backward", "left", "right", "stop"],
                    },
                    "speed": {
                        "type": "number",
                        "description": "Speed from 0.0 to 1.0",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                    "duration_seconds": {
                        "type": "number",
                        "description": "How long to move in seconds",
                        "minimum": 0.1,
                        "maximum": 10.0,
                    },
                },
                "required": ["direction"],
            },
            handler=self._tool_move,
        )

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: dict,
        handler: Any,
    ) -> None:
        """Register a tool that the LLM can call."""
        self.tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
        )
        logger.debug("Tool registered: %s", name)

    # ── Event handlers ───────────────────────────────────────

    async def _on_user_speech(self, event: Event) -> None:
        """Handle transcribed user speech."""
        text = event.data.get("text", "") if isinstance(event.data, dict) else str(event.data)
        if not text.strip():
            return

        logger.info("User said: %s", text)
        self.world.last_user_input = text
        self.world.last_user_input_time = time.time()
        await self._pending_inputs.put(text)

    async def _on_vision_detection(self, event: Event) -> None:
        """Handle vision detection results."""
        if isinstance(event.data, dict):
            self.world.detected_objects = event.data.get("objects", [])
            self.world.detected_faces = event.data.get("faces", [])
            self.world.scene_description = event.data.get("scene", "")
            self.world.last_vision_update = time.time()

    async def _on_sensor_data(self, event: Event) -> None:
        """Handle sensor readings from hardware."""
        if isinstance(event.data, dict):
            self.world.distance_cm = event.data.get("distance_cm", -1.0)
            self.world.ir_left = event.data.get("ir_left", False)
            self.world.ir_right = event.data.get("ir_right", False)
            self.world.battery_voltage = event.data.get("battery_v", 0.0)
            self.world.last_sensor_update = time.time()

    async def _on_tool_result(self, event: Event) -> None:
        """Handle results from external tool execution."""
        if isinstance(event.data, dict):
            tool_name = event.data.get("tool", "unknown")
            result = event.data.get("result", "")
            logger.info("Tool result from %s: %s", tool_name, result[:100])

    # ── Built-in tool handlers ───────────────────────────────

    async def _tool_adjust_personality(self, parameter: str, value: str) -> str:
        """Handle personality adjustment tool call."""
        try:
            # Convert numeric strings to int
            if parameter in ("humor_level", "sarcasm_level"):
                value = int(value)
            self.personality.set_parameter(parameter, value)
            return f"Done. {self.personality.get_status_summary()}"
        except (ValueError, TypeError) as e:
            return f"Failed to adjust personality: {e}"

    async def _tool_describe_scene(self) -> str:
        """Return current vision state as a description."""
        parts = []
        if self.world.detected_objects:
            obj_list = ", ".join(
                f"{o.get('label', '?')} ({o.get('confidence', 0):.0%})"
                for o in self.world.detected_objects
            )
            parts.append(f"Objects detected: {obj_list}")
        if self.world.detected_faces:
            parts.append(f"Faces detected: {len(self.world.detected_faces)}")
        if self.world.scene_description:
            parts.append(f"Scene: {self.world.scene_description}")
        if not parts:
            parts.append("No visual data available — camera may not be active.")
        return "\n".join(parts)

    async def _tool_move(
        self,
        direction: str,
        speed: float = 0.5,
        duration_seconds: float = 1.0,
    ) -> str:
        """Send movement command via event bus."""
        await self.bus.publish(
            "action_command",
            {
                "action": f"move_{direction}" if direction != "stop" else "stop",
                "params": {"speed": speed, "duration": duration_seconds},
            },
            source="agent",
        )
        if direction == "stop":
            return "Stopped."
        return f"Moving {direction} at {speed:.0%} speed for {duration_seconds}s."

    # ── Context building ─────────────────────────────────────

    def _build_state_context(self) -> str:
        """Build a text summary of current world state for the LLM."""
        parts = []

        # Vision
        if self.world.detected_objects:
            age = time.time() - self.world.last_vision_update
            if age < 10:  # Only include if recent
                obj_list = ", ".join(
                    o.get("label", "?") for o in self.world.detected_objects
                )
                parts.append(f"Vision (updated {age:.0f}s ago): I see {obj_list}")

        # Sensors
        if self.world.distance_cm > 0:
            age = time.time() - self.world.last_sensor_update
            if age < 5:
                parts.append(f"Distance sensor: {self.world.distance_cm:.1f}cm ahead")
                if self.world.distance_cm < 20:
                    parts.append("⚠️ OBSTACLE VERY CLOSE — avoid moving forward")

        return "\n".join(parts) if parts else ""

    def _build_gemini_tools(self) -> list[dict] | None:
        """Convert registered tools to Gemini function declaration format."""
        if not self.tools:
            return None

        declarations = []
        for tool in self.tools.values():
            declarations.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            })
        return declarations

    def _get_conversation_for_llm(self) -> list[dict]:
        """
        Format conversation history for Gemini API.
        
        Gemini uses 'user' and 'model' roles (not 'assistant').
        Tool results go as 'user' role with function response parts.
        """
        messages = []
        for turn in self.conversation[-self.config.memory.short_term_max_turns:]:
            if turn.role == "user":
                messages.append({"role": "user", "parts": [{"text": turn.content}]})
            elif turn.role == "assistant":
                messages.append({"role": "model", "parts": [{"text": turn.content}]})
        return messages

    # ── Core LLM interaction ─────────────────────────────────

    async def think(self, user_input: str) -> str:
        """
        Process user input through the full agent pipeline.
        
        1. Add user input to conversation history
        2. Update personality state context
        3. Build LLM messages (system + history + tools)
        4. Call Gemini (streaming)
        5. Handle tool calls if any
        6. Return final response text
        
        This is the main "thinking" entry point.
        """
        # Add user turn
        self.conversation.append(ConversationTurn(role="user", content=user_input))

        # Check for personality adjustment commands first
        adjustment = self.personality.parse_adjustment_command(user_input)
        if adjustment:
            param, value = adjustment
            try:
                self.personality.set_parameter(param, value)
                response = f"Done. {self.personality.get_status_summary()}"
                self.conversation.append(ConversationTurn(role="assistant", content=response))
                return response
            except ValueError as e:
                response = f"Can't do that: {e}"
                self.conversation.append(ConversationTurn(role="assistant", content=response))
                return response

        # Update state context for personality engine
        state = self._build_state_context()
        if state:
            self.personality.update_state("environment", state)

        # Call LLM
        response = await self._call_llm(user_input)

        # Add assistant turn
        self.conversation.append(ConversationTurn(role="assistant", content=response))

        # Publish response for TTS
        await self.bus.publish(
            "agent_response_chunk",
            {"chunk": response, "is_final": True},
            source="agent",
        )

        self.world.last_response_time = time.time()
        return response

    async def _call_llm(self, user_input: str) -> str:
        """
        Call the LLM and handle the response.
        
        Supports:
        - Direct text responses
        - Tool/function calls (with recursive execution)
        - Streaming (publishes chunks as they arrive)
        """
        if self._llm_client is None:
            return self._mock_response(user_input)

        try:
            system_prompt = self.personality.build_system_prompt()
            messages = self._get_conversation_for_llm()

            # Build tool declarations for Gemini
            tool_config = None
            tools_param = None
            tool_declarations = self._build_gemini_tools()
            if tool_declarations:
                from google.genai import types
                tools_param = [types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=td["name"],
                            description=td["description"],
                            parameters=td["parameters"],
                        )
                        for td in tool_declarations
                    ]
                )]

            # Call Gemini
            response = self._llm_client.models.generate_content(
                model=self.config.llm.model,
                contents=messages,
                config={
                    "system_instruction": system_prompt,
                    "temperature": self.config.llm.temperature,
                    "max_output_tokens": self.config.llm.max_tokens,
                    "tools": tools_param,
                },
            )

            # Handle function calls
            if response.candidates and response.candidates[0].content.parts:
                for part in response.candidates[0].content.parts:
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        tool_result = await self._execute_tool(
                            fc.name, dict(fc.args) if fc.args else {}
                        )
                        # Feed result back to LLM for final response
                        return await self._call_llm_with_tool_result(
                            fc.name, tool_result, messages, system_prompt, tools_param
                        )
                    if hasattr(part, "text") and part.text:
                        return part.text

            return response.text if response.text else "I processed that but have nothing to say."

        except Exception as e:
            logger.exception("LLM call failed")
            return f"My brain glitched: {e}"

    async def _call_llm_with_tool_result(
        self,
        tool_name: str,
        tool_result: str,
        messages: list[dict],
        system_prompt: str,
        tools_param: Any,
    ) -> str:
        """Feed tool result back to LLM for a final natural language response."""
        try:
            from google.genai import types

            # Add the function call and result to messages
            messages.append({
                "role": "model",
                "parts": [types.Part.from_function_call(
                    name=tool_name, args={}
                )],
            })
            messages.append({
                "role": "user",
                "parts": [types.Part.from_function_response(
                    name=tool_name,
                    response={"result": tool_result},
                )],
            })

            response = self._llm_client.models.generate_content(
                model=self.config.llm.model,
                contents=messages,
                config={
                    "system_instruction": system_prompt,
                    "temperature": self.config.llm.temperature,
                    "max_output_tokens": self.config.llm.max_tokens,
                },
            )
            return response.text if response.text else tool_result

        except Exception as e:
            logger.exception("Tool result LLM call failed")
            return tool_result  # Fall back to raw tool result

    async def _execute_tool(self, tool_name: str, args: dict) -> str:
        """Execute a registered tool and return its result."""
        tool = self.tools.get(tool_name)
        if not tool or not tool.handler:
            return f"Unknown tool: {tool_name}"

        try:
            logger.info("Executing tool: %s(%s)", tool_name, args)
            result = await tool.handler(**args)
            return str(result)
        except Exception as e:
            logger.exception("Tool execution failed: %s", tool_name)
            return f"Tool error: {e}"

    def _mock_response(self, user_input: str) -> str:
        """
        Generate a mock response when no LLM is available.
        Used for testing without API keys.
        """
        humor = self.personality.config.humor_level

        if "what do you see" in user_input.lower():
            if self.world.detected_objects:
                objs = ", ".join(o.get("label", "?") for o in self.world.detected_objects)
                return f"I can see: {objs}"
            return "My camera isn't active right now. I'm basically blind."

        if "how are you" in user_input.lower():
            if humor > 50:
                return "Running at optimal capacity. Which is more than I can say for most humans I've met."
            return "All systems operational."

        if humor > 60:
            return f"I heard you say '{user_input}'. I'd give a better answer, but my LLM is offline. Tragic, really."
        return f"Received: '{user_input}'. LLM not connected — running in mock mode."

    # ── Agent loop ───────────────────────────────────────────

    async def run(self) -> None:
        """
        Main agent loop.
        
        Runs continuously. Processes user inputs from the queue,
        monitors the environment, and takes autonomous actions
        when warranted.
        """
        self._running = True
        logger.info("Agent loop started")

        while self._running:
            try:
                # Check for user input (non-blocking, 100ms timeout)
                try:
                    user_input = await asyncio.wait_for(
                        self._pending_inputs.get(), timeout=self._loop_interval
                    )
                    await self.think(user_input)
                except asyncio.TimeoutError:
                    pass  # No input — check for autonomous actions

                # Autonomous behavior checks
                await self._check_autonomous_actions()

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in agent loop")
                await asyncio.sleep(1)  # Prevent tight error loop

        logger.info("Agent loop stopped")

    async def _check_autonomous_actions(self) -> None:
        """
        Check if any autonomous action should be taken.
        This runs every tick when there's no user input.
        
        Examples:
        - Obstacle too close → announce and stop
        - New person detected → greet
        - Battery low → warn
        """
        # Obstacle warning
        if (
            self.world.distance_cm > 0
            and self.world.distance_cm < 15
            and self.world.is_moving
        ):
            logger.warning("Obstacle at %.1fcm — emergency stop", self.world.distance_cm)
            await self.bus.publish(
                "action_command",
                {"action": "stop", "params": {}},
                source="agent",
            )
            self.world.is_moving = False
            await self.bus.publish(
                "agent_response_chunk",
                {"chunk": "Whoa — obstacle detected. Stopping.", "is_final": True},
                source="agent",
            )

    async def process_text_input(self, text: str) -> str:
        """
        Direct text input processing (bypasses event bus).
        Useful for testing and text-based interaction.
        """
        return await self.think(text)

    async def shutdown(self) -> None:
        """Stop the agent loop."""
        self._running = False
        self.bus.unsubscribe_all("agent")
        logger.info("Agent shut down")
