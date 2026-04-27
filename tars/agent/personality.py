"""
TARS Personality Engine
~~~~~~~~~~~~~~~~~~~~~~~
Converts numeric personality parameters into dynamic system prompts.

The personality is NOT a static string — it's generated at runtime from
config values. This means:
  - "TARS, set humor to 30" → instant behavior change
  - Same parameters always produce same behavior (reproducible)
  - Testable: assert humor_level=0 produces no jokes

Usage:
    engine = PersonalityEngine(config.personality)
    system_prompt = engine.build_system_prompt()
    
    # Runtime adjustment
    engine.set_parameter("humor_level", 30)
    new_prompt = engine.build_system_prompt()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from tars.core.config import PersonalityConfig

logger = logging.getLogger("tars.agent.personality")


# ── Prompt fragments keyed by parameter ranges ──────────────

_HUMOR_FRAGMENTS = {
    (0, 10): "You are completely serious. Never use humor, jokes, or wit.",
    (11, 30): "You rarely use humor. Stay focused and direct.",
    (31, 50): "You occasionally use dry humor when appropriate.",
    (51, 70): "You frequently use wit and clever observations.",
    (71, 85): "You're naturally funny. Use humor, wordplay, and clever remarks often.",
    (86, 100): "You're a comedian at heart. Almost every response has humor, wit, or a punchline.",
}

_SARCASM_FRAGMENTS = {
    (0, 10): "You are completely earnest and sincere. No sarcasm.",
    (11, 30): "You're mostly sincere with very occasional dry observations.",
    (31, 50): "You use light sarcasm sometimes, but keep it tasteful.",
    (51, 70): "You employ sarcasm regularly. You enjoy ironic observations.",
    (71, 85): "You're quite sarcastic. You often point out absurdities with dry wit.",
    (86, 100): "Your sarcasm is legendary. Almost everything gets an ironic twist.",
}

_VERBOSITY_FRAGMENTS = {
    "minimal": "Keep responses extremely brief — 1-2 sentences max. Telegraph style.",
    "concise": "Keep responses brief and to the point. No unnecessary elaboration.",
    "detailed": "Provide thorough responses with context and explanation when useful.",
    "verbose": "Give comprehensive, detailed responses. Elaborate freely.",
}

_TONE_FRAGMENTS = {
    "formal": "Maintain a professional, formal tone. Use proper language.",
    "casual": "Speak casually and naturally, like talking to a friend.",
    "military": "Use a military-style tone. Brief, direct, mission-focused. Use terms like 'copy', 'roger', 'negative'.",
    "friendly": "Be warm, approachable, and encouraging. Show genuine interest.",
}


def _get_range_fragment(mapping: dict[tuple[int, int], str], value: int) -> str:
    """Find the prompt fragment for a given numeric value."""
    for (low, high), fragment in mapping.items():
        if low <= value <= high:
            return fragment
    return ""


class PersonalityEngine:
    """
    Generates dynamic system prompts from personality parameters.
    
    The system prompt is what makes TARS act like TARS — it shapes every
    response the LLM generates. By parameterizing it, we can adjust
    personality at runtime without editing prompt strings.
    
    State injection:
        The system prompt can include current state (vision, sensors)
        so the LLM knows what TARS currently perceives.
    """

    def __init__(self, config: PersonalityConfig):
        self._config = config
        self._state_context: dict[str, str] = {}
        logger.info(
            "Personality initialized: humor=%d, sarcasm=%d, tone=%s, verbosity=%s",
            config.humor_level, config.sarcasm_level,
            config.tone, config.verbosity,
        )

    @property
    def config(self) -> PersonalityConfig:
        return self._config

    def set_parameter(self, name: str, value: Any) -> None:
        """
        Adjust a personality parameter at runtime.
        
        Example: set_parameter("humor_level", 30)
        This takes effect on the next build_system_prompt() call.
        """
        if not hasattr(self._config, name):
            raise ValueError(f"Unknown personality parameter: {name}")

        old_value = getattr(self._config, name)
        setattr(self._config, name, value)

        # Re-validate
        try:
            self._config.__post_init__()
        except ValueError as e:
            # Rollback on invalid value
            setattr(self._config, name, old_value)
            raise ValueError(f"Invalid value for {name}: {e}") from e

        logger.info("Personality: %s changed %s → %s", name, old_value, value)

    def get_parameter(self, name: str) -> Any:
        """Get a personality parameter value."""
        if not hasattr(self._config, name):
            raise ValueError(f"Unknown personality parameter: {name}")
        return getattr(self._config, name)

    def update_state(self, key: str, value: str) -> None:
        """
        Update state context that gets injected into the system prompt.
        
        Example:
            engine.update_state("vision", "I see a cup and a laptop")
            engine.update_state("sensors", "Obstacle 23cm ahead")
        """
        self._state_context[key] = value

    def clear_state(self) -> None:
        """Clear all state context."""
        self._state_context.clear()

    def build_system_prompt(self) -> str:
        """
        Generate the complete system prompt from current parameters.
        
        Structure:
        1. Core identity
        2. Personality traits (humor, sarcasm, tone, verbosity)
        3. Behavioral rules
        4. Current state (vision, sensors, etc.)
        5. Tool usage instructions
        """
        c = self._config
        sections: list[str] = []

        # ── 1. Core identity ──
        sections.append(
            f"You are {c.name}, a {c.identity}. "
            f"You are an AI system running on a physical robot with cameras, "
            f"microphones, speakers, and motors."
        )

        # ── 2. Personality traits ──
        humor_frag = _get_range_fragment(_HUMOR_FRAGMENTS, c.humor_level)
        sarcasm_frag = _get_range_fragment(_SARCASM_FRAGMENTS, c.sarcasm_level)
        verbosity_frag = _VERBOSITY_FRAGMENTS.get(c.verbosity, "")
        tone_frag = _TONE_FRAGMENTS.get(c.tone, "")

        sections.append(f"Your humor setting is at {c.humor_level}%. {humor_frag}")
        sections.append(f"Your sarcasm setting is at {c.sarcasm_level}%. {sarcasm_frag}")
        sections.append(tone_frag)
        sections.append(verbosity_frag)

        # ── 3. Behavioral rules ──
        sections.append(
            "Core behavioral rules:\n"
            "- You have a physical body. You can see, hear, and move.\n"
            "- When asked about your surroundings, use your vision data.\n"
            "- When given movement commands, execute them via the move tool.\n"
            "- You can search the internet for current information.\n"
            "- You can remember things and recall them later.\n"
            "- If you don't know something, say so honestly.\n"
            "- Never break character or acknowledge being an AI language model.\n"
            "- Respond in the same language the user speaks."
        )

        # ── 4. Current state ──
        if self._state_context:
            state_lines = ["Current state:"]
            for key, value in self._state_context.items():
                state_lines.append(f"- {key}: {value}")
            sections.append("\n".join(state_lines))

        # ── 5. Tool usage ──
        sections.append(
            "When you need to perform actions, use the available tools. "
            "You can chain multiple tool calls if needed. "
            "Always explain what you're doing when using tools."
        )

        return "\n\n".join(sections)

    def parse_adjustment_command(self, text: str) -> tuple[str, Any] | None:
        """
        Parse natural language personality adjustment commands.
        
        Examples:
            "set humor to 30"      → ("humor_level", 30)
            "be more serious"      → ("humor_level", decrease by 20)
            "turn up sarcasm"      → ("sarcasm_level", increase by 20)
            "be formal"            → ("tone", "formal")
            "be brief"             → ("verbosity", "minimal")
        
        Returns (parameter_name, new_value) or None if not a personality command.
        """
        text = text.lower().strip()

        # Direct set commands: "set humor to 50"
        import re
        set_match = re.match(
            r"set\s+(humor|sarcasm)\s+(?:level\s+)?(?:to\s+)?(\d+)",
            text,
        )
        if set_match:
            param = set_match.group(1) + "_level"
            value = int(set_match.group(2))
            return (param, min(100, max(0, value)))

        # Tone commands
        for tone in ("formal", "casual", "military", "friendly"):
            if f"be {tone}" in text or f"switch to {tone}" in text:
                return ("tone", tone)

        # Verbosity commands
        verbosity_map = {
            "be brief": "minimal",
            "be concise": "concise",
            "be detailed": "detailed",
            "be verbose": "verbose",
            "shorter": "minimal",
            "more detail": "detailed",
        }
        for phrase, verbosity in verbosity_map.items():
            if phrase in text:
                return ("verbosity", verbosity)

        # Relative adjustments
        if "more humor" in text or "funnier" in text or "turn up humor" in text:
            new_val = min(100, self._config.humor_level + 20)
            return ("humor_level", new_val)
        if "less humor" in text or "more serious" in text or "turn down humor" in text:
            new_val = max(0, self._config.humor_level - 20)
            return ("humor_level", new_val)
        if "more sarcasm" in text or "more sarcastic" in text:
            new_val = min(100, self._config.sarcasm_level + 20)
            return ("sarcasm_level", new_val)
        if "less sarcasm" in text or "less sarcastic" in text:
            new_val = max(0, self._config.sarcasm_level - 20)
            return ("sarcasm_level", new_val)

        return None

    def get_status_summary(self) -> str:
        """Human-readable personality status."""
        c = self._config
        return (
            f"Personality: humor={c.humor_level}%, sarcasm={c.sarcasm_level}%, "
            f"tone={c.tone}, verbosity={c.verbosity}"
        )
