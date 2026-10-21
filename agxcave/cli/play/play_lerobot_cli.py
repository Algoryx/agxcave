import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from agxcave.agxenvs import ManagerBasedEnv

from ..argparse_helper import add_rcs_arg, build_agx_args
from .play_common_cli import add_common_options

log = logging.getLogger("agxcave.play.lerobot")


def configure_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the LeRobot source parser."""
    parser = subparsers.add_parser("lerobot", help="Play a LeRobot policy.")
    parser.set_defaults(func=run)

    add_common_options(parser)
    parser.set_defaults(device=None)
    parser.add_argument(
        "path",
        metavar="path",
        type=Path,
        help="Path to a LeRobot pretrained_model directory.",
    )
    parser.add_argument("--task-prompt", default="", help="Language instruction for language-conditioned policies.")
    parser.add_argument("--seed", type=int, default=0, help="Initial episode seed.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum steps per episode. Defaults to the task configuration.",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Actions to execute before querying the policy for its next action chunk.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Log verbosity.",
    )
    add_rcs_arg(parser)
    return parser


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
        from agxcave.agxrl.lerobot.dataset_utils import prepare_obs_for_lerobot

        self._prepare_obs_for_lerobot = prepare_obs_for_lerobot
        self.task = task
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
        self._video_capture = None

    def connect(self) -> None:
        from agxcave.agxrl.lerobot.dataset_utils import create_env, get_features_from_env

        self._env = create_env(
            self.task,
            "policy",
            keep_only_max_steps=True,
            max_steps=self.max_steps,
            headless=self.headless,
            render_interval=self.render_interval,
            agx_args=self.agx_args,
        )
        try:
            available_features = get_features_from_env(self._env)
            _validate_checkpoint_features(self.policy_features, available_features)
            self.features = {name: available_features[name] for name in [*self.input_features, *self.output_features]}
            self.action_size = sum(int(np.prod(self.features[name]["shape"])) for name in self.output_features)
            self._configure_video_capture()
            self.reset(seed=self.seed)
        except Exception:
            self.disconnect()
            raise

    def _configure_video_capture(self) -> None:
        if not self.capture_video or self._env is None:
            return
        app = cast(ManagerBasedEnv, self._env.unwrapped).app
        if app is None:
            raise RuntimeError(
                "Cannot capture evaluation video because no AGX OSG application is available. "
                "Enable rendering or set capture_eval_video=False."
            )
        app.setupVideoCaptureRenderTotexture()
        app.setAllowWindowResizing(False)
        self._video_capture = app.getVideoServerCapture()
        if self.video_path is not None:
            file_name = self.video_path
            if not file_name.endswith(".mp4"):
                file_name += ".mp4"
            self._video_capture.setFilename(file_name)
        self._video_capture.setEnableSyncWithSimulation(False)
        self._video_capture.startCapture()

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
        return self._prepare_obs_for_lerobot(self.obs, self.features)

    def send_action(self, action: torch.Tensor | np.ndarray) -> None:
        if self._env is None:
            raise RuntimeError("Task environment is not connected.")
        action_array = _policy_action_to_array(action)
        if action_array.size != self.action_size:
            raise ValueError(f"Checkpoint returned {action_array.size} actions; task requires {self.action_size}.")
        self.obs, self.last_reward, self.last_terminated, self.last_truncated, self.info = self._env.step(action_array)

    def viewer_has_closed(self) -> bool:
        """Return whether the AGX viewer was closed by the user."""
        if self._env is None:
            raise RuntimeError("Task environment is not connected.")
        app = cast(ManagerBasedEnv, self._env.unwrapped).app
        return app is not None and app.done()

    def disconnect(self) -> None:
        if self._video_capture is not None:
            self._video_capture.stopProcess()
            log.info("Saved captured video to: %s", self._video_capture.getFilename())
        if self._env is not None:
            self._env.close()
        self._env = None
        self.obs = None


def _run_play(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    device = _device_from_args(args)
    log.info("Using device: %s", device)
    pretrained_path = _resolve_playback_pretrained_path(args.path)
    log.info("Loading policy from: %s", pretrained_path)

    # Keep LeRobot's policy and processor dependencies out of other CLI backends.
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.utils import build_inference_frame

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

    device_override = {"device": device.type}
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=str(pretrained_path),
        dataset_stats=None,
        preprocessor_overrides={"device_processor": device_override},
        postprocessor_overrides={"device_processor": device_override},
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
                    if robot.viewer_has_closed():
                        log.info("Viewer closed; stopping evaluation.")
                        return
                    frame = build_inference_frame(
                        observation=robot.get_observation(),
                        device=device,
                        ds_features=robot.features,
                        task=args.task_prompt,
                        robot_type=task,
                    )
                    action = postprocessor(policy.select_action(preprocessor(frame)))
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
    except KeyboardInterrupt:
        log.info("Episode terminated early.")
    finally:
        robot.disconnect()

    log.info("Evaluation finished.")


def run(args: argparse.Namespace) -> None:
    """Play a synchronous LeRobot policy using only its saved checkpoint artifacts."""
    _run_play(args)
