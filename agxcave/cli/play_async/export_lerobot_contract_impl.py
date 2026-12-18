"""Export a durable remote contract while AGX is available on the client host."""

import argparse
import json
from typing import cast

from lerobot.remote_inference import ExecutionConfig, ModelConfig, ServerConfig
from lerobot.transport import ZenohConfig

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxrl.lerobot.dataset_utils import get_features_from_env
from agxcave.agxrl.lerobot.environment import create_env
from agxcave.agxrl.lerobot.remote_contract import feature_spec, save_server_config


def run_export(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Deployment configuration already exists: {args.output}. Use --overwrite to replace it.")
    model_path = args.path.resolve()
    with (model_path / "config.json").open() as stream:
        policy = json.load(stream)
    inputs, outputs = policy.get("input_features"), policy.get("output_features")
    if not inputs or not outputs or list(outputs) != ["action"]:
        raise ValueError("Checkpoint must declare input features and one 'action' output.")
    env = create_env(args.task, "policy", headless=True, apply_play_mode=True)
    try:
        features = get_features_from_env(env)
        for name, expected in {**inputs, **outputs}.items():
            if name not in features or tuple(features[name]["shape"]) != tuple(expected["shape"]):
                raise ValueError(f"Checkpoint feature {name!r} does not match the task.")
        deployment = args.deployment or f"{args.task.replace('/', '-')}-{policy['type']}"
        semantics = args.semantics or args.task
        config = ServerConfig(
            deployment=deployment,
            model=ModelConfig(repo_or_path=str(model_path), device=args.device),
            execution=ExecutionConfig(action_fps=1 / cast(ManagerBasedEnv, env.unwrapped).step_dt),
            semantics=semantics,
            robot_type=args.task,
            features=[feature_spec(name, features[name], semantics) for name in inputs],
            action_feature=feature_spec("action", features["action"], semantics),
            zenoh=ZenohConfig(listen_endpoints=[args.listen_endpoint]),
        )
    finally:
        env.close()
    save_server_config(config, args.output, overwrite=args.overwrite)
    print(f"Exported {args.output} (deployment={deployment}, semantics={semantics}).")
