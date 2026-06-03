import argparse
from collections.abc import Sequence

RCS_PORT_RANGE_ARGS = ["--portRange", "5656", "5658"]


def add_realtime_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--realtime",
        type=int,
        choices=[0, 1],
        default=None,
        help="Slow down simulation to wallclock time: 1=on, 0=off. Default: Disabled when headless, enabled if not",
    )
    return parser


def realtime_from_args(args_cli: argparse.Namespace) -> bool:
    """
    Resolve realtime from parsed args, with --realtime overriding --headless. I.e:
      no --realtime arg, no --headless --> realtime!
      no --realtime arg with --headless --> not realtime!
      --realtime arg --> override headless arg
    """
    real_time = getattr(args_cli, "realtime", None)
    headless = getattr(args_cli, "headless", False)
    if real_time is None:
        return not headless
    return bool(real_time)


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
