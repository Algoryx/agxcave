"""Run the LeRobot policy server with AGX Cave observation and episode support."""

import argparse

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.policy_server import serve

from agxcave.agxrl.lerobot.async_inference import (
    patch_lerobot_async_episode_lifecycle,
    patch_lerobot_async_observation_conversion,
)


def run_server(args: argparse.Namespace) -> None:
    cfg = PolicyServerConfig(
        host=args.host,
        port=args.port,
        fps=args.fps,
        inference_latency=args.inference_latency,
        obs_queue_timeout=args.obs_queue_timeout,
    )
    patch_lerobot_async_observation_conversion()
    patch_lerobot_async_episode_lifecycle()
    serve(cfg)
