"""Run the LeRobot async policy server with extended support for different observation features."""

from __future__ import annotations

from lerobot.async_inference.policy_server import serve

from agxcave.agxrl.lerobot.async_inference import (
    patch_lerobot_async_episode_lifecycle,
    patch_lerobot_async_observation_conversion,
)

if __name__ == "__main__":
    patch_lerobot_async_observation_conversion()
    patch_lerobot_async_episode_lifecycle()
    serve()  # type: ignore[call-arg]
