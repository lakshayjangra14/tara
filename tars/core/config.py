"""
TARS Configuration
~~~~~~~~~~~~~~~~~~
Loads config.yaml into validated, typed dataclasses.

Design:
- Single config.yaml is the source of truth for all settings
- Environment variables override config values (for secrets)
- Dataclass-based validation catches config errors at startup
- All modules receive their config slice, not the full config

Usage:
    config = load_config("config.yaml")
    print(config.personality.humor_level)  # 75
    print(config.llm.model)               # "gemini-2.0-flash"
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PersonalityConfig:
    """Dynamic personality parameters that shape LLM behavior."""
    humor_level: int = 75          # 0-100
    sarcasm_level: int = 40        # 0-100
    verbosity: str = "concise"     # minimal | concise | detailed | verbose
    tone: str = "casual"           # formal | casual | military | friendly
    name: str = "TARS"
    identity: str = "tactical AI robot assistant"

    def __post_init__(self):
        if not 0 <= self.humor_level <= 100:
            raise ValueError(f"humor_level must be 0-100, got {self.humor_level}")
        if not 0 <= self.sarcasm_level <= 100:
            raise ValueError(f"sarcasm_level must be 0-100, got {self.sarcasm_level}")
        if self.verbosity not in ("minimal", "concise", "detailed", "verbose"):
            raise ValueError(f"Invalid verbosity: {self.verbosity}")
        if self.tone not in ("formal", "casual", "military", "friendly"):
            raise ValueError(f"Invalid tone: {self.tone}")


@dataclass
class LLMConfig:
    """LLM provider settings."""
    provider: str = "gemini"           # gemini | local
    model: str = "gemini-2.0-flash"
    temperature: float = 0.7
    max_tokens: int = 500
    streaming: bool = True
    # Local fallback
    local_model: str = "mistral-7b"
    local_endpoint: str = "http://localhost:8080/v1"
    # API key (resolved from env)
    api_key: str = ""

    def __post_init__(self):
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be 0.0-2.0, got {self.temperature}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")


@dataclass
class VoiceConfig:
    """Voice input/output settings."""
    stt_provider: str = "gemini"           # gemini | local
    tts_provider: str = "google"           # google | piper
    tts_voice: str = "en-US-Neural2-D"
    vad_threshold: float = 0.5
    silence_duration_ms: int = 800
    local_whisper_model: str = "small"
    sample_rate: int = 16000
    channels: int = 1

    def __post_init__(self):
        if not 0.0 <= self.vad_threshold <= 1.0:
            raise ValueError(f"vad_threshold must be 0.0-1.0, got {self.vad_threshold}")


@dataclass
class VisionConfig:
    """Computer vision settings."""
    enabled: bool = True
    camera_index: int = 0
    detection_fps: int = 10
    yolo_model: str = "yolov8n"
    face_detection: bool = True
    face_recognition: bool = False


@dataclass
class MemoryConfig:
    """Memory storage settings."""
    short_term_max_turns: int = 20
    long_term_persist_path: str = "./data/memory.faiss"
    embedding_model: str = "text-embedding-004"
    embedding_dim: int = 768  # Gemini text-embedding-004 dimension


@dataclass
class HardwareConfig:
    """Hardware interface settings."""
    enabled: bool = False
    interface: str = "simulated"      # arduino | raspberry_pi | simulated
    serial_port: str = "/dev/ttyUSB0"
    baud_rate: int = 115200
    command_timeout_ms: int = 5000


@dataclass
class ToolsConfig:
    """External tools settings."""
    web_search_api: str = "tavily"     # tavily | serpapi
    web_search_api_key: str = ""
    gemini_api_key: str = ""


@dataclass
class LoggingConfig:
    """Logging settings."""
    level: str = "INFO"
    file: str = "./logs/tars.log"
    console: bool = True
    max_file_size_mb: int = 10
    backup_count: int = 3


@dataclass
class TarsConfig:
    """
    Root configuration container.
    All modules pull their config from here.
    """
    personality: PersonalityConfig = field(default_factory=PersonalityConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _resolve_env_vars(value: str) -> str:
    """
    Replace ${ENV_VAR} patterns with actual environment variable values.
    
    Returns empty string if env var is not set.
    """
    def replacer(match: re.Match) -> str:
        env_var = match.group(1)
        return os.environ.get(env_var, "")

    if isinstance(value, str):
        return re.sub(r"\$\{(\w+)\}", replacer, value)
    return value


def _resolve_env_recursive(data: Any) -> Any:
    """Walk the config dict and resolve all env var references."""
    if isinstance(data, str):
        return _resolve_env_vars(data)
    elif isinstance(data, dict):
        return {k: _resolve_env_recursive(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [_resolve_env_recursive(item) for item in data]
    return data


# Mapping of TarsConfig field names to their dataclass types.
# Needed because `from __future__ import annotations` turns type hints
# into strings, so we can't inspect them at runtime via hasattr().
_FIELD_TYPE_MAP: dict[str, type] = {}


def _init_field_type_map() -> None:
    """Populate the field-to-type mapping after all classes are defined."""
    global _FIELD_TYPE_MAP
    _FIELD_TYPE_MAP = {
        "personality": PersonalityConfig,
        "llm": LLMConfig,
        "voice": VoiceConfig,
        "vision": VisionConfig,
        "memory": MemoryConfig,
        "hardware": HardwareConfig,
        "tools": ToolsConfig,
        "logging": LoggingConfig,
    }


def _dict_to_dataclass(cls: type, data: dict) -> Any:
    """
    Recursively convert a dict to a nested dataclass instance.
    Only passes keys that the dataclass actually accepts,
    ignoring unknown keys from the YAML.
    """
    if not isinstance(data, dict):
        return data

    field_names = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {}

    for key, value in data.items():
        if key not in field_names:
            continue

        # Check if this field is a nested dataclass
        nested_type = _FIELD_TYPE_MAP.get(key)
        if isinstance(value, dict) and nested_type is not None:
            filtered[key] = _dict_to_dataclass(nested_type, value)
        else:
            filtered[key] = value

    return cls(**filtered)


# Initialize the mapping now that all dataclass types are defined
_init_field_type_map()


def load_config(path: str | Path = "config.yaml") -> TarsConfig:
    """
    Load and validate TARS configuration from a YAML file.
    
    1. Reads the YAML file
    2. Resolves ${ENV_VAR} references
    3. Converts to typed dataclasses with validation
    4. Returns a TarsConfig instance
    
    Args:
        path: Path to the config.yaml file
        
    Returns:
        Validated TarsConfig instance
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config values are invalid
        yaml.YAMLError: If YAML is malformed
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    if raw is None:
        return TarsConfig()

    # The config is nested under 'tars' key
    tars_data = raw.get("tars", raw)

    # Resolve environment variables
    tars_data = _resolve_env_recursive(tars_data)

    # Convert to dataclasses
    config = _dict_to_dataclass(TarsConfig, tars_data)

    return config


def save_config(config: TarsConfig, path: str | Path = "config.yaml") -> None:
    """
    Save current config back to YAML.
    Useful for persisting runtime changes (e.g., personality adjustments).
    """
    import dataclasses

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {"tars": dataclasses.asdict(config)}

    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
