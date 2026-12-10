"""Play a named remote policy deployment without local model loading."""

import argparse
import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.inference import RemoteInferenceConfig

from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig
from agxcave.agxrl.lerobot.async_inference import AgxCaveRobotClient
from agxcave.agxrl.lerobot.remote_contract import load_server_config, validate_playback_contract
from agxcave.cli.argparse_helper import build_agx_args

logger = logging.getLogger(__name__)


def run_client(args: argparse.Namespace) -> None:
    logging.basicConfig(level=args.log_level)
    if args.num_episodes <= 0 or (args.max_steps is not None and args.max_steps <= 0):
        raise ValueError("Episode count and maximum steps must be positive.")
    contract = load_server_config(args.contract)
    validate_playback_contract(contract)
    if args.deployment != contract.deployment:
        raise ValueError("Requested deployment differs from the local contract.")
    remote_options = {
        name: value
        for name, value in vars(args).items()
        if name
        in {
            "refill_seconds",
            "max_observation_age_s",
            "handshake_timeout_s",
            "action_timeout_s",
            "startup_timeout_s",
            "action_starvation_grace_s",
        }
    }
    config = RemoteInferenceConfig(
        endpoint=args.endpoint,
        deployment=args.deployment,
        semantics=contract.semantics,
        chunk_merge="aligned",
        blend_steps=0,
        **remote_options,
    )
    output_dir = args.output_dir or (
        Path("agxcave_outputs/lerobot")
        / args.deployment
        / args.task
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        / "play"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    policy_features = {}
    for feature in contract.features:
        if feature.kind == "rgb":
            height, width, channels = feature.shape
            policy_features[feature.name] = PolicyFeature(FeatureType.VISUAL, (channels, height, width))
        else:
            kind = FeatureType.STATE if feature.name == "observation.state" else FeatureType.ENV
            policy_features[feature.name] = PolicyFeature(kind, feature.shape)
    action = contract.action_feature
    if action is None:
        raise ValueError("Deployment requires an action feature.")
    policy_features["action"] = PolicyFeature(FeatureType.ACTION, action.shape)
    robot = AgxCaveRobot(
        AgxCaveRobotConfig(
            id=args.task.replace("/", "_"),
            task=args.task,
            policy_features=policy_features,
            input_features=[feature.name for feature in contract.features],
            output_features=["action"],
            seed=args.seed,
            max_steps=args.max_steps,
            headless=args.headless,
            render_interval=args.render_interval if args.render_interval is not None else 1,
            agx_args=build_agx_args(args.agx_args, rcs=args.rcs),
            apply_play_mode=True,
            capture_eval_video=args.video,
            captured_eval_video_path=str(output_dir / "video.webm") if args.video else None,
        )
    )
    client = AgxCaveRobotClient(config, robot, contract, num_episodes=args.num_episodes)
    metadata = {
        "task": args.task,
        "seed": args.seed,
        "num_episodes": args.num_episodes,
        "max_steps": args.max_steps,
        "remote": asdict(config),
        "contract": asdict(contract),
        "status": "starting",
    }
    try:
        client.start(args.task_prompt)
        peer = client.client
        if peer is None:
            raise RuntimeError("Remote playback started without an admitted session.")
        metadata.update(
            instance=peer.instance_id,
            artifact_identity=peer.artifact_identity,
            control_dt=robot.control_dt,
            task_prompt=args.task_prompt,
        )
        metadata["status"] = "running"
        (output_dir / "playback.json").write_text(json.dumps(metadata, indent=2))
        metadata["status"] = client.control_loop()
    except ExitException as exc:
        metadata["status"] = "viewer_closed"
        logger.info("Playback stopped: %s", exc)
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        logger.info("Remote playback interrupted.")
    except BaseException as exc:
        metadata.update(status="failed", error=str(exc))
        raise
    finally:
        try:
            client.stop()
        finally:
            metadata["completed_episodes"] = robot.episode_index
            (output_dir / "playback.json").write_text(json.dumps(metadata, indent=2))
