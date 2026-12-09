"""Register asynchronous playback commands without importing runtime backends."""

import argparse

from ..lerobot_options import add_play_options
from ..optional_dependencies import require_extra


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    sources = parser.add_subparsers(dest="source", required=True)
    lerobot = sources.add_parser("lerobot", help="Run asynchronous LeRobot inference.")
    roles = lerobot.add_subparsers(dest="role", required=True)

    server = roles.add_parser("server", help="Start the LeRobot policy server.")
    server.add_argument("--host", default="localhost", help="Host address to bind to.")
    server.add_argument("--port", type=int, default=8080, help="Port to bind to.")
    server.add_argument("--fps", type=int, default=30, help="Server control rate.")
    server.add_argument("--inference-latency", type=float, default=1 / 30, help="Target inference latency in seconds.")
    server.add_argument("--obs-queue-timeout", type=float, default=2, help="Observation queue timeout in seconds.")
    server.set_defaults(func=run_server)

    client = roles.add_parser("client", help="Play a checkpoint in AGX Cave using the policy server.")
    add_client_options(client)
    client.set_defaults(func=run_client)
    return parser


def add_client_options(parser: argparse.ArgumentParser) -> None:
    add_play_options(parser)
    parser.set_defaults(n_action_steps=16)
    parser.add_argument("--server-address", default="127.0.0.1:8080")
    parser.add_argument(
        "--policy-device",
        dest="device",
        choices=["cpu", "cuda"],
        default=argparse.SUPPRESS,
        help="Alias for --device: device used by the policy server.",
    )
    parser.add_argument("--client-device", default="cpu")
    parser.add_argument("--fps", type=int, default=None, help="Control rate. Defaults to the task's simulation rate.")
    parser.add_argument(
        "--actions-per-chunk",
        dest="n_action_steps",
        type=int,
        default=argparse.SUPPRESS,
        help="Alias for --n-action-steps: number of future actions requested per chunk.",
    )
    parser.add_argument(
        "--chunk-size-threshold",
        type=float,
        default=0.5,
        help="Send an observation when queued actions fall below this fraction of the chunk size.",
    )
    parser.add_argument(
        "--aggregate-fn-name",
        default="weighted_average",
        choices=["weighted_average", "latest_only", "average", "conservative"],
    )
    parser.add_argument("--debug-visualize-queue-size", action="store_true")


def run_client(args: argparse.Namespace) -> None:
    require_extra("lerobot", "LeRobot async playback", "lerobot")
    from agxcave.cli.play_async.play_lerobot_async_impl import run_client

    run_client(args)


def run_server(args: argparse.Namespace) -> None:
    require_extra("lerobot", "LeRobot async playback", "lerobot")
    from agxcave.cli.play_async.serve_lerobot_async_impl import run_server

    run_server(args)
