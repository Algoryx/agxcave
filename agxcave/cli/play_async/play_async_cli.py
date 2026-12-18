"""Register remote playback commands without importing runtime backends."""

import argparse
from pathlib import Path

from ..argparse_helper import add_rcs_arg
from ..optional_dependencies import require_extra
from ..play.play_common_cli import add_common_options


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    sources = parser.add_subparsers(dest="source", required=True)
    lerobot = sources.add_parser("lerobot", help="Run asynchronous LeRobot inference.")
    roles = lerobot.add_subparsers(dest="role", required=True)
    server = roles.add_parser("server", help="Serve one configured policy deployment without AGX.")
    server.add_argument(
        "--config",
        type=Path,
        default=Path("deployment.yaml"),
        help="Native LeRobot server configuration (default: deployment.yaml in the current directory).",
    )
    server.add_argument("--model", help="Override the server checkpoint path or Hub id.")
    server.add_argument("--device", choices=["cpu", "cuda"], help="Override the server model device.")
    server.set_defaults(func=run_server)

    client = roles.add_parser("client", help="Play a named deployment in AGX Cave.")
    add_client_options(client)
    client.set_defaults(func=run_client)

    export = roles.add_parser("export-contract", help="Export a deployment configuration from a task and checkpoint.")
    export.add_argument("task", help="AGX Cave task identifier.")
    export.add_argument("path", type=Path, help="Local pretrained_model directory containing config.json.")
    export.add_argument(
        "--output",
        type=Path,
        default=Path("deployment.yaml"),
        help="Deployment YAML file (default: deployment.yaml in the current directory).",
    )
    export.add_argument("--overwrite", action="store_true", help="Replace an existing deployment configuration.")
    export.add_argument(
        "--deployment", help="Deployment name (default: task identifier with '/' replaced by '-', plus policy type)."
    )
    export.add_argument("--semantics", help="Observation/action convention label (default: task identifier).")
    export.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    export.add_argument("--listen-endpoint", default="tcp/127.0.0.1:7447", help="Server Zenoh listen endpoint.")
    export.set_defaults(func=run_export)
    return parser


def add_client_options(parser: argparse.ArgumentParser) -> None:
    add_common_options(parser, include_device=False)
    parser.add_argument("deployment", help="Deployment name advertised by the policy server.")
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("deployment.yaml"),
        help="Local server configuration (default: deployment.yaml in the current directory).",
    )
    parser.add_argument("--endpoint", default="tcp/127.0.0.1:7447", help="Zenoh endpoint.")
    parser.add_argument("--output-dir", type=Path, help="Local output directory; must not already exist.")
    parser.add_argument("--task-prompt", default="", help="Policy conditioning instruction.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="Maximum environment steps per episode.")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], default="INFO")
    # Omitted values retain LeRobot's own defaults.
    for option in (
        "refill-seconds",
        "max-observation-age-s",
        "handshake-timeout-s",
        "action-timeout-s",
        "startup-timeout-s",
        "action-starvation-grace-s",
    ):
        parser.add_argument(f"--{option}", type=float, default=argparse.SUPPRESS)
    add_rcs_arg(parser)


def run_client(args: argparse.Namespace) -> None:
    require_extra("lerobot", "LeRobot remote playback", "lerobot")
    from .play_lerobot_async_impl import run_client

    run_client(args)


def run_server(args: argparse.Namespace) -> None:
    require_extra("lerobot", "LeRobot policy server", "lerobot")
    from .serve_lerobot_async_impl import run_server

    run_server(args)


def run_export(args: argparse.Namespace) -> None:
    require_extra("lerobot", "LeRobot deployment export", "lerobot")
    from .export_lerobot_contract_impl import run_export

    run_export(args)
