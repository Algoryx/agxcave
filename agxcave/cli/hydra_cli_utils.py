import argparse
import os


def add_hydra_args(parser: argparse.ArgumentParser, *, include_multirun: bool = True) -> argparse.ArgumentParser:
    parser.add_argument(
        "--hydra-config",
        type=str,
        default=None,
        help="Hydra config file path or name (e.g., conf/sweeps/rock_capture or sweeps/rock_capture).",
    )
    parser.add_argument(
        "--hydra-config-path",
        type=str,
        default=None,
        help="Hydra config directory path (use with --hydra-config-name).",
    )
    parser.add_argument(
        "--hydra-config-name",
        type=str,
        default=None,
        help="Hydra config name (use with --hydra-config-path).",
    )
    if include_multirun:
        parser.add_argument(
            "--hydra-multirun",
            action="store_true",
            help="Enable Hydra multirun (-m) when using a config file.",
        )
    parser.add_argument(
        "--hydra-override",
        dest="hydra_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Apply a Hydra override. Repeat the option for multiple overrides.",
    )
    return parser


def build_hydra_argv(args_namespace) -> list[str]:
    resolved_hydra_args: list[str] = []

    hydra_config = getattr(args_namespace, "hydra_config", None)
    hydra_config_path = getattr(args_namespace, "hydra_config_path", None)
    hydra_config_name = getattr(args_namespace, "hydra_config_name", None)

    if hydra_config and (hydra_config_path or hydra_config_name):
        raise ValueError("--hydra-config cannot be combined with --hydra-config-path/--hydra-config-name.")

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
        raise ValueError("--hydra-config-path and --hydra-config-name must be provided together.")

    if hydra_config_path and hydra_config_name:
        if not os.path.isabs(hydra_config_path) and os.path.exists(hydra_config_path):
            hydra_config_path = os.path.abspath(hydra_config_path)
        resolved_hydra_args.extend(["--config-path", hydra_config_path])
        resolved_hydra_args.extend(["--config-name", hydra_config_name])

    if getattr(args_namespace, "hydra_multirun", False):
        resolved_hydra_args.append("-m")

    resolved_hydra_args.extend(getattr(args_namespace, "hydra_overrides", []))

    return resolved_hydra_args
