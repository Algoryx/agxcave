"""LeRobot playback implementation, imported only when that backend is selected."""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.configs import DEFAULT_DEPTH_UNIT, DEPTH_METER_UNIT, DEPTH_MILLIMETER_UNIT, is_depth_map
from lerobot.configs.train import TRAIN_CONFIG_NAME
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import build_inference_frame
from lerobot.processor.converters import policy_output_to_transition, transition_to_policy_action
from lerobot.utils import register_third_party_plugins
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxrl.lerobot.dataset_utils import get_features_from_env, prepare_obs_for_lerobot
from agxcave.agxrl.lerobot.environment import create_env
from agxcave.agxrl.playback import playback_capture_args

from ..argparse_helper import build_agx_args

log = logging.getLogger("agxcave.play.lerobot")


def _device_from_args(args: argparse.Namespace) -> torch.device:
    if args.device is not None:
        return torch.device(args.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _policy_action_to_array(action: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()
    return np.asarray(action, dtype=np.float32).reshape(-1)


def _resolve_playback_pretrained_path(path: Path) -> Path:
    # Validate the complete pretrained-model artifact at the CLI boundary. This
    # produces an actionable path error instead of a less clear deserialization
    # failure after policy loading has started.
    if (path / "config.json").is_file() and (path / "model.safetensors").is_file():
        return path

    raise FileNotFoundError(
        "Expected a LeRobot pretrained_model directory containing "
        f"{path / 'config.json'} and {path / 'model.safetensors'}."
    )


def _checkpoint_depth_unit(pretrained_path: Path) -> str:
    config_path = pretrained_path / TRAIN_CONFIG_NAME
    if not config_path.is_file():
        return DEFAULT_DEPTH_UNIT
    with config_path.open(encoding="utf-8") as stream:
        dataset = json.load(stream).get("dataset", {})
    unit = dataset.get("depth_output_unit", DEFAULT_DEPTH_UNIT)
    if unit not in (DEPTH_METER_UNIT, DEPTH_MILLIMETER_UNIT):
        raise ValueError(f"Unsupported dataset.depth_output_unit {unit!r} in {config_path}. Expected 'm' or 'mm'.")
    return unit


def _device_processor_overrides(config_path: Path, device: torch.device) -> dict[str, dict[str, str]] | None:
    try:
        with config_path.open(encoding="utf-8") as config_file:
            steps = json.load(config_file).get("steps", [])
    except FileNotFoundError:
        return None

    overrides = {}
    for step in steps:
        if step.get("registry_name") == "device_processor":
            overrides["device_processor"] = {"device": device.type}
        elif (
            "registry_name" not in step
            and step.get("class") == "lerobot.processor.device_processor.DeviceProcessorStep"
        ):
            overrides["DeviceProcessorStep"] = {"device": device.type}
    return overrides or None


def _video_path(pretrained_path: Path, task_prompt: str) -> str:
    video_dir = pretrained_path.parent.absolute() / "video"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_name = task_prompt.replace(" ", "_").replace("/", "_")
    return str(video_dir / f"{video_name}_{int(time.time())}")


def _validate_checkpoint_features(policy_features: dict, robot_features: dict[str, dict]) -> None:
    missing = sorted(set(policy_features) - set(robot_features))
    if missing:
        raise ValueError(f"Task environment does not provide checkpoint feature(s): {missing}")

    incompatible = {
        name: {"checkpoint": tuple(feature.shape), "environment": tuple(robot_features[name]["shape"])}
        for name, feature in policy_features.items()
        if tuple(feature.shape) != tuple(robot_features[name]["shape"])
    }
    if incompatible:
        raise ValueError(f"Checkpoint features are incompatible with the task environment: {incompatible}")


class _CheckpointPlaybackEnvironment:
    """Task environment adapter for a self-contained LeRobot checkpoint."""

    def __init__(
        self,
        *,
        task: str,
        pretrained_path: Path,
        policy_features: dict,
        input_features: list[str],
        output_features: list[str],
        seed: int,
        max_steps: int | None,
        agx_args: list[str],
        headless: bool,
        render_interval: int,
        capture_video: bool,
        video_path: str | None,
    ) -> None:
        self.task = task
        self.pretrained_path = pretrained_path
        self.policy_features = policy_features
        self.input_features = input_features
        self.output_features = output_features
        self.seed = seed
        self.max_steps = max_steps
        self.agx_args = agx_args
        self.headless = headless
        self.render_interval = render_interval
        self.capture_video = capture_video
        self.video_path = video_path
        self.features: dict[str, dict] = {}
        self.action_size = 0
        self.obs: dict[str, Any] | None = None
        self.info: dict[str, Any] = {}
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
        self._env = None

    def connect(self) -> None:
        self._env = create_env(
            self.task,
            "policy",
            keep_only_max_steps=True,
            max_steps=self.max_steps,
            headless=self.headless,
            render_interval=self.render_interval,
            agx_args=playback_capture_args(
                self.agx_args,
                capture_video=self.capture_video,
                video_path=self.video_path,
                render_interval=self.render_interval,
            ),
            apply_play_mode=True,
        )
        try:
            available_features = get_features_from_env(self._env)
            _validate_checkpoint_features(self.policy_features, available_features)
            self.features = {name: available_features[name] for name in [*self.input_features, *self.output_features]}
            depth_features = [feature for feature in self.features.values() if is_depth_map(feature)]
            if depth_features:
                depth_unit = _checkpoint_depth_unit(self.pretrained_path)
                for feature in depth_features:
                    feature["info"]["depth_unit"] = depth_unit
            self.action_size = sum(int(np.prod(self.features[name]["shape"])) for name in self.output_features)
            self.reset(seed=self.seed)
        except Exception:
            self.disconnect()
            raise

    def reset(self, seed: int) -> None:
        if self._env is None:
            raise RuntimeError("Task environment is not connected.")
        self.obs, self.info = self._env.reset(seed=seed)
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False

    def get_observation(self) -> dict[str, Any]:
        if self.obs is None:
            raise RuntimeError("Task environment has not produced an observation.")
        return prepare_obs_for_lerobot(self.obs, self.features)

    def send_action(self, action: torch.Tensor | np.ndarray) -> None:
        if self._env is None:
            raise RuntimeError("Task environment is not connected.")
        action_array = _policy_action_to_array(action)
        if action_array.size != self.action_size:
            raise ValueError(f"Checkpoint returned {action_array.size} actions; task requires {self.action_size}.")
        self.obs, self.last_reward, self.last_terminated, self.last_truncated, self.info = self._env.step(action_array)

    def disconnect(self) -> None:
        if self._env is not None:
            self._env.close()
        self._env = None
        self.obs = None


def run_play(args: argparse.Namespace) -> None:
    """Play a synchronous LeRobot policy using only its saved checkpoint artifacts."""
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    device = _device_from_args(args)
    log.info("Using device: %s", device)
    pretrained_path = _resolve_playback_pretrained_path(args.path)
    log.info("Loading policy from: %s", pretrained_path)
    register_third_party_plugins()

    task = args.task

    # LeRobot needs a policy class to deserialize config.json. The small config file
    # is the authoritative source for the policy type in direct-checkpoint playback.
    with (pretrained_path / "config.json").open() as config_file:
        policy_type = json.load(config_file)["type"]
    policy_type = "groot" if policy_type == "gr00t" else policy_type
    policy_cli_overrides = [f"--device={device.type}"]
    if args.n_action_steps is not None:
        policy_cli_overrides.append(f"--n_action_steps={args.n_action_steps}")
    policy = get_policy_class(policy_type).from_pretrained(pretrained_path, cli_overrides=policy_cli_overrides)

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=str(pretrained_path),
        dataset_stats=None,
        preprocessor_overrides=_device_processor_overrides(
            pretrained_path / f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json", device
        ),
        postprocessor_overrides=_device_processor_overrides(
            pretrained_path / f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json", device
        ),
    )

    input_features = policy.config.input_features
    output_features = policy.config.output_features
    # LeRobot permits missing features during training so they can be inferred
    # from a dataset. Direct checkpoint playback has no dataset metadata, so
    # the checkpoint must provide both feature mappings.
    if input_features is None or output_features is None:
        raise ValueError("Checkpoint configuration must define input and output features for playback.")

    video_path = _video_path(pretrained_path, args.task_prompt) if args.video else None
    policy_features = {**input_features, **output_features}
    robot = _CheckpointPlaybackEnvironment(
        task=task,
        pretrained_path=pretrained_path,
        policy_features=policy_features,
        input_features=list(input_features),
        output_features=list(output_features),
        seed=args.seed,
        max_steps=args.max_steps,
        agx_args=build_agx_args(args.agx_args, rcs=args.rcs),
        headless=args.headless,
        render_interval=args.render_interval if args.render_interval is not None else 1,
        capture_video=args.video,
        video_path=video_path,
    )
    robot.connect()

    try:
        for episode in range(args.num_episodes):
            log.info("Episode %d/%d", episode + 1, args.num_episodes)
            if episode > 0:
                robot.reset(seed=args.seed + episode)
            policy.reset()

            steps = 0
            total_reward = 0.0
            with torch.no_grad():
                while not (robot.last_terminated or robot.last_truncated):
                    frame = build_inference_frame(
                        observation=robot.get_observation(),
                        device=device,
                        ds_features=robot.features,
                        task=args.task_prompt,
                        robot_type=task,
                    )
                    output = policy.select_action(preprocessor(frame))
                    transition = policy_output_to_transition(output)
                    action = postprocessor(transition_to_policy_action(transition))
                    robot.send_action(action)
                    steps += 1
                    total_reward += float(robot.last_reward)

            reasons = [
                key
                for key, value in robot.info["extras"].items()
                if key.startswith("Episode_Termination") and value == 1
            ]
            termination_reason = reasons[0].split("/")[-1] if reasons else "unknown"
            log.info(
                "Episode complete: %d steps, reward: %.2f, termination due to: %s",
                steps,
                total_reward,
                termination_reason,
            )
    except ExitException as exc:
        log.info("Playback stopped: %s", exc)
    except KeyboardInterrupt:
        log.info("Episode terminated early.")
    finally:
        robot.disconnect()

    log.info("Evaluation finished.")
