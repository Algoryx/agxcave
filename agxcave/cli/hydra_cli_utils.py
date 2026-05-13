import argparse
import os
from collections.abc import Sequence


def add_hydra_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--hydra_config",
        type=str,
        default=None,
        help="Hydra config file path or name (e.g., conf/sweeps/rock_capture or sweeps/rock_capture).",
    )
    parser.add_argument(
        "--hydra_config_path",
        type=str,
        default=None,
        help="Hydra config directory path (use with --hydra_config_name).",
    )
    parser.add_argument(
        "--hydra_config_name",
        type=str,
        default=None,
        help="Hydra config name (use with --hydra_config_path).",
    )
    parser.add_argument(
        "--hydra_multirun",
        action="store_true",
        help="Enable Hydra multirun (-m) when using a config file.",
    )
    return parser


def build_hydra_argv(args_namespace) -> list[str]:
    resolved_hydra_args: list[str] = []

    hydra_config = getattr(args_namespace, "hydra_config", None)
    hydra_config_path = getattr(args_namespace, "hydra_config_path", None)
    hydra_config_name = getattr(args_namespace, "hydra_config_name", None)

    if hydra_config and (hydra_config_path or hydra_config_name):
        raise ValueError("--hydra_config cannot be combined with --hydra_config_path/--hydra_config_name.")

    if hydra_config:
        candidate = hydra_config
        if candidate.endswith(".yaml"):
            candidate = candidate[:-5]
        if "/" in candidate or "\\" in candidate:
            hydra_config_path, hydra_config_name = os.path.split(candidate)
        else:
            if os.path.isdir("conf"):
                hydra_config_path = "conf"
            hydra_config_name = candidate

    if (hydra_config_path and not hydra_config_name) or (hydra_config_name and not hydra_config_path):
        raise ValueError("--hydra_config_path and --hydra_config_name must be provided together.")

    if hydra_config_path and hydra_config_name:
        if not os.path.isabs(hydra_config_path) and os.path.exists(hydra_config_path):
            hydra_config_path = os.path.abspath(hydra_config_path)
        resolved_hydra_args.extend(["--config-path", hydra_config_path])
        resolved_hydra_args.extend(["--config-name", hydra_config_name])

    if getattr(args_namespace, "hydra_multirun", False):
        resolved_hydra_args.append("-m")

    return resolved_hydra_args


def split_passthrough_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI args into parser args and passthrough args after `--`."""
    argv = list(argv)
    if "--" not in argv:
        return argv, []
    separator_index = argv.index("--")
    return argv[:separator_index], argv[separator_index + 1 :]
