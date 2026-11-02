import argparse
import math
from collections.abc import Sequence

RCS_PORT_RANGE_ARGS = ["--portRange", "5656", "5658"]


def add_realtime_arg(parser: argparse.ArgumentParser, *, default: float | None = None) -> argparse.ArgumentParser:
    def nonnegative_factor(value: str) -> float:
        try:
            factor = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("real-time factor must be a number") from exc
        if not math.isfinite(factor) or factor < 0:
            raise argparse.ArgumentTypeError("real-time factor must be finite and non-negative")
        return factor

    parser.add_argument(
        "--realtime",
        type=nonnegative_factor,
        default=default,
        help="Target simulation speed relative to real time (e.g. 0.5 for half speed). "
        "Set to 0 to run as fast as possible. "
        "Actual speed may be lower for computationally demanding simulations. "
        "Defaults to 1 for visible runs and 0 for headless runs.",
    )
    return parser


def realtime_from_args(args_cli: argparse.Namespace) -> float:
    """
    Return the requested real-time factor, defaulting to 1 for visible runs
    and 0 for headless runs when no explicit factor was supplied.
    """
    real_time = getattr(args_cli, "realtime", None)
    headless = getattr(args_cli, "headless", False)
    if real_time is None:
        return 0.0 if headless else 1.0
    return float(real_time)


def add_rcs_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--rcs",
        action="store_true",
        default=False,
        help="Enable the AGX remote command server, e.g. for watching simulation in browser. "
        + "Adds hardcoded '--portRange 5656 5658' to AGX args.",
    )
    return parser


def build_agx_args(agx_args: Sequence[str] | None, *, rcs: bool = False) -> list[str]:
    agx_args = list(agx_args or [])
    if agx_args and agx_args[0] == "--":
        agx_args = agx_args[1:]

    enable_rcs = rcs or "--rcs" in agx_args
    if not enable_rcs:
        return agx_args

    if "--rcs" not in agx_args:
        agx_args.append("--rcs")
    if "--portRange" not in agx_args:
        agx_args.extend(RCS_PORT_RANGE_ARGS)
    return agx_args


def split_passthrough_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI args into parser args and passthrough args after `--`."""
    argv = list(argv)
    if "--" not in argv:
        return argv, []
    separator_index = argv.index("--")
    return argv[:separator_index], argv[separator_index + 1 :]
