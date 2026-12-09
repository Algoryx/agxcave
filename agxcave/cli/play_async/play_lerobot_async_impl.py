"""Run a checkpoint asynchronously in AGX Cave using LeRobot's RobotClient."""

from __future__ import annotations

import argparse
import json
import logging
import threading
from typing import cast

from lerobot.async_inference.configs import RobotClientConfig
from lerobot.async_inference.helpers import visualize_action_queue_size
from lerobot.configs import FeatureType, PolicyFeature

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobotConfig
from agxcave.agxrl.lerobot.async_inference import AgxCaveRobotClient
from agxcave.cli.argparse_helper import build_agx_args
from agxcave.cli.play.play_lerobot_impl import (
    _device_from_args,
    _resolve_playback_pretrained_path,
    _video_path,
)

logger = logging.getLogger("agxcave_async_lerobot")


def run_client(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )
    pretrained_path = _resolve_playback_pretrained_path(args.path).resolve()
    with (pretrained_path / "config.json").open() as config_file:
        policy_config = json.load(config_file)
    policy_type = policy_config["type"]
    policy_type = "groot" if policy_type == "gr00t" else policy_type
    inputs, outputs = policy_config.get("input_features"), policy_config.get("output_features")
    if inputs is None or outputs is None:
        raise ValueError("Checkpoint configuration must define input and output features for playback.")
    policy_features = {
        key: PolicyFeature(type=FeatureType(feature["type"]), shape=tuple(feature["shape"]))
        for key, feature in {**inputs, **outputs}.items()
    }
    client_cfg = RobotClientConfig(
        policy_type=policy_type,
        pretrained_name_or_path=str(pretrained_path),
        robot=AgxCaveRobotConfig(
            id=args.task.replace("/", "_"),
            task=args.task,
            policy_features=policy_features,
            seed=args.seed,
            max_steps=args.max_steps,
            input_features=list(inputs),
            output_features=list(outputs),
            agx_args=build_agx_args(args.agx_args, rcs=args.rcs),
            headless=args.headless,
            render_interval=args.render_interval if args.render_interval is not None else 1,
            capture_eval_video=args.video,
            captured_eval_video_path=_video_path(pretrained_path, args.task_prompt) if args.video else None,
            apply_play_mode=True,
        ),
        actions_per_chunk=args.n_action_steps,
        task=args.task_prompt,
        server_address=args.server_address,
        policy_device=_device_from_args(args).type,
        client_device=args.client_device,
        chunk_size_threshold=args.chunk_size_threshold,
        fps=args.fps if args.fps is not None else 30,
        aggregate_fn_name=args.aggregate_fn_name,
        debug_visualize_queue_size=args.debug_visualize_queue_size,
    )
    client = AgxCaveRobotClient(client_cfg, num_episodes=args.num_episodes)
    action_receiver_thread = None
    try:
        if args.fps is None:
            client_cfg.fps = round(1 / cast(ManagerBasedEnv, client.robot.env.unwrapped).step_dt)
            client.fps_tracker.target_fps = client_cfg.fps
        client.policy_config.lerobot_features = cast(dict[str, PolicyFeature], client.robot.features)
        client.action_chunk_size = client_cfg.actions_per_chunk
        if not client.start():
            raise RuntimeError(f"Failed to connect to policy server at {args.server_address}")
        action_receiver_thread = threading.Thread(target=client.receive_actions, daemon=True)
        action_receiver_thread.start()
        client.control_loop(task=args.task_prompt)
    except ExitException as exc:
        logger.info("Playback stopped: %s", exc)
    except KeyboardInterrupt:
        logger.info("Interrupted by user; shutting down async client.")
    finally:
        client.stop()
        if action_receiver_thread is not None:
            action_receiver_thread.join(timeout=2)
        if args.debug_visualize_queue_size:
            visualize_action_queue_size(client.action_queue_size)
