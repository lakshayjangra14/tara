"""
TARS — Main Entry Point
~~~~~~~~~~~~~~~~~~~~~~~~
Initializes all modules, wires them to the event bus, and runs the system.

This is the only file that knows about all modules. Each module only
knows about the event bus and its own config slice.

Usage:
    python -m tars.main
    python -m tars.main --config custom_config.yaml
    python -m tars.main --log-level DEBUG
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from tars.core.config import load_config, TarsConfig
from tars.core.event_bus import EventBus
from tars.core.logger import setup_logger

logger = logging.getLogger("tars.main")


class TarsSystem:
    """
    Top-level system orchestrator.
    
    Responsibilities:
    - Load configuration
    - Initialize all modules
    - Wire modules to the event bus
    - Run the main event loop
    - Handle graceful shutdown
    """

    def __init__(self, config: TarsConfig):
        self.config = config
        self.event_bus = EventBus()
        self._running = False
        self._modules: dict[str, object] = {}
        self._tasks: list[asyncio.Task] = []

    async def initialize(self) -> None:
        """
        Initialize all modules in dependency order.
        
        Order matters:
        1. Memory (no dependencies)
        2. Tools (no dependencies)
        3. Hardware (no dependencies)
        4. Vision (no dependencies)
        5. Voice (no dependencies)
        6. Agent (depends on memory, tools — but only via event bus)
        """
        logger.info("=" * 60)
        logger.info("  TARS v0.1.0 — Initializing")
        logger.info("=" * 60)
        logger.info("Personality: humor=%d, sarcasm=%d, tone=%s",
                     self.config.personality.humor_level,
                     self.config.personality.sarcasm_level,
                     self.config.personality.tone)
        logger.info("LLM: %s (%s)", self.config.llm.provider, self.config.llm.model)
        logger.info("Hardware: %s", self.config.hardware.interface)

        # ── Phase 1: Core is already loaded (event bus, config, logger) ──

        # ── Phase 2+: Module initialization will be added as we build them ──
        # Each module follows this pattern:
        #
        #   from tars.memory import MemoryModule
        #   memory = MemoryModule(self.config.memory, self.event_bus)
        #   await memory.initialize()
        #   self._modules["memory"] = memory
        #
        # For now, we log what would be initialized:

        module_status = {
            "memory": "pending (Phase 3)",
            "tools": "pending (Phase 5)",
            "hardware": f"pending (Phase 7) — mode: {self.config.hardware.interface}",
            "vision": f"pending (Phase 6) — {'enabled' if self.config.vision.enabled else 'disabled'}",
            "voice": "pending (Phase 4)",
            "agent": "pending (Phase 2)",
        }

        for module, status in module_status.items():
            logger.info("  [%s] %s", module.upper(), status)

        logger.info("Event bus ready — %d subscribers", self.event_bus.get_subscriber_count())
        logger.info("=" * 60)

    async def run(self) -> None:
        """
        Main run loop. Keeps the system alive and monitors health.
        
        The actual work happens in module tasks (voice listening,
        agent loop, vision capture). This method just keeps the
        asyncio event loop running and handles shutdown signals.
        """
        self._running = True
        logger.info("TARS is online. Press Ctrl+C to shutdown.")

        try:
            while self._running:
                # Health check every 5 seconds
                await asyncio.sleep(5)

                # Log metrics periodically
                metrics = self.event_bus.get_metrics()
                if metrics:
                    total_events = sum(m["published"] for m in metrics.values())
                    total_errors = sum(m["errors"] for m in metrics.values())
                    if total_events > 0:
                        logger.debug(
                            "Event bus: %d events, %d errors",
                            total_events, total_errors,
                        )

        except asyncio.CancelledError:
            logger.info("Main loop cancelled")

    async def shutdown(self) -> None:
        """
        Graceful shutdown.
        
        1. Signal all modules to stop
        2. Cancel all module tasks
        3. Persist memory to disk
        4. Close hardware connections
        5. Final cleanup
        """
        logger.info("TARS shutting down...")
        self._running = False

        # Cancel all module tasks
        for task in self._tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Shutdown modules in reverse order
        for name in reversed(list(self._modules.keys())):
            module = self._modules[name]
            if hasattr(module, "shutdown"):
                try:
                    await module.shutdown()
                    logger.info("  [%s] shut down", name.upper())
                except Exception:
                    logger.exception("Error shutting down %s", name)

        # Publish system shutdown event
        await self.event_bus.publish("system_shutdown", source="main")

        logger.info("TARS offline. Goodbye.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="TARS — Tactical AI Robot System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m tars.main
    python -m tars.main --config my_config.yaml
    python -m tars.main --log-level DEBUG
    python -m tars.main --no-hardware --no-vision
        """,
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to config.yaml (default: auto-detect)",
    )
    parser.add_argument(
        "--log-level", "-l",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override log level from config",
    )
    parser.add_argument(
        "--no-hardware",
        action="store_true",
        help="Disable hardware module (simulated mode)",
    )
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="Disable vision module",
    )
    return parser.parse_args()


def _find_config_file(explicit_path: str | None) -> Path:
    """
    Find the config file. Search order:
    1. Explicit path from --config flag
    2. ./config.yaml (current directory)
    3. ./tars/config.yaml
    """
    if explicit_path:
        path = Path(explicit_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Config file not found: {path}")

    candidates = [
        Path("config.yaml"),
        Path("tars/config.yaml"),
        Path(__file__).parent / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "No config.yaml found. Create one or use --config to specify a path."
    )


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point."""
    # Find and load config
    config_path = _find_config_file(args.config)
    config = load_config(config_path)

    # Apply CLI overrides
    if args.log_level:
        config.logging.level = args.log_level
    if args.no_hardware:
        config.hardware.enabled = False
        config.hardware.interface = "simulated"
    if args.no_vision:
        config.vision.enabled = False

    # Setup logging (must be first — everything logs)
    setup_logger(config.logging)
    logger.info("Config loaded from: %s", config_path)

    # Create and run TARS
    tars = TarsSystem(config)

    # Handle SIGINT/SIGTERM for graceful shutdown
    loop = asyncio.get_running_loop()

    def signal_handler():
        logger.info("Signal received, initiating shutdown...")
        asyncio.create_task(tars.shutdown())

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)

    try:
        await tars.initialize()
        await tars.run()
    except KeyboardInterrupt:
        pass
    finally:
        await tars.shutdown()


def main() -> None:
    """Synchronous entry point."""
    args = parse_args()
    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("\nTARS terminated.")
        sys.exit(0)


if __name__ == "__main__":
    main()
