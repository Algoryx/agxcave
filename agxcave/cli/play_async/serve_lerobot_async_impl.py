"""Serve an explicit remote deployment without importing AGX."""

import argparse

# Initialize PyArrow before LeRobot's policy imports to avoid a native crash on Windows.
import pyarrow  # noqa: F401
from lerobot.scripts.lerobot_policy_server import serve
from lerobot.utils import register_third_party_plugins

from agxcave.agxrl.lerobot.remote_contract import load_server_config


def run_server(args: argparse.Namespace) -> None:
    register_third_party_plugins()
    config = load_server_config(args.config)
    if args.model:
        config.model.repo_or_path = args.model
    if args.device:
        config.model.device = args.device
    serve(config)
