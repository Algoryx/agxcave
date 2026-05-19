#!/usr/bin/env python3
from __future__ import annotations

import argparse
import keyword
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent


DEFAULT_AGXCAVE_URL = "git+ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git"
DEFAULT_AGXCAVE_REF = "main"
DEFAULT_TASK_NAME = "Custom-Task"
AGXCAVE_NAMESPACE = "agxcave"

CLI_PACKAGE_ROOT = Path(__file__).resolve().parent
ENV_CFG_TEMPLATE = CLI_PACKAGE_ROOT / "templates/env_cfg.py.template"
SB3_PPO_CFG_TEMPLATE = CLI_PACKAGE_ROOT / "templates/sb3_ppo_cfg.yaml.template"

ENV_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]*-v\d+$")
TRAINING_ALGORITHM_SB3_PPO = "sb3-ppo"
TRAINING_ALGORITHM_NONE = "none"
DEFAULT_TRAINING_ALGORITHM = TRAINING_ALGORITHM_SB3_PPO
TRAINING_ALGORITHMS = {
    TRAINING_ALGORITHM_SB3_PPO: "SB3 PPO",
    TRAINING_ALGORITHM_NONE: "No training config",
}
TRAINING_ALGORITHM_ALIASES = {
    "sb3": TRAINING_ALGORITHM_SB3_PPO,
    "sb3_ppo": TRAINING_ALGORITHM_SB3_PPO,
    "ppo": TRAINING_ALGORITHM_SB3_PPO,
    "stable-baselines3": TRAINING_ALGORITHM_SB3_PPO,
    "stable_baselines3": TRAINING_ALGORITHM_SB3_PPO,
    "no": TRAINING_ALGORITHM_NONE,
    "none": TRAINING_ALGORITHM_NONE,
}


class ProjectCreationError(RuntimeError):
    """Raised when the requested project cannot be generated."""


@dataclass(frozen=True)
class ProjectSpec:
    project_name: str
    distribution_name: str
    package_name: str
    task_name: str
    task_module: str
    config_module: str
    config_class: str
    env_id: str
    output_dir: Path
    project_dir: Path
    agxcave_url: str
    agxcave_ref: str
    training_algorithm: str
    force: bool = False


def _words(value: str) -> list[str]:
    return [part for part in re.split(r"[^A-Za-z0-9]+", value.strip()) if part]


def _require_non_empty(value: str, name: str) -> str:
    trimmed = value.strip()
    if not trimmed:
        raise ProjectCreationError(f"{name} must not be empty.")
    return trimmed


def normalize_package_name(value: str) -> str:
    """Normalize a human name into a valid import package identifier."""
    words = _words(_require_non_empty(value, "package name"))
    normalized = "_".join(words).lower()
    if not normalized:
        raise ProjectCreationError(
            "package name must contain at least one letter or digit."
        )
    if not normalized.isidentifier() or keyword.iskeyword(normalized):
        raise ProjectCreationError(
            f"package name {normalized!r} is not a valid Python identifier."
        )
    return normalized


def normalize_distribution_name(value: str) -> str:
    words = _words(_require_non_empty(value, "project name"))
    normalized = "-".join(words).lower()
    if not normalized:
        raise ProjectCreationError(
            "project name must contain at least one letter or digit."
        )
    return normalized


def _title_identifier(value: str) -> str:
    words = _words(_require_non_empty(value, "project name"))
    if not words:
        raise ProjectCreationError(
            "project name must contain at least one letter or digit."
        )
    return "".join(part[:1].upper() + part[1:] for part in words)


def _env_label(value: str) -> str:
    words = _words(_require_non_empty(value, "task name"))
    if not words:
        raise ProjectCreationError(
            "task name must contain at least one letter or digit."
        )
    return "-".join(part[:1].upper() + part[1:] for part in words)


def _config_class_name(value: str) -> str:
    return f"{_title_identifier(value)}EnvCfg"


def default_env_id(project_name: str, task_name: str = DEFAULT_TASK_NAME) -> str:
    task_id_name = f"{_title_identifier(project_name)}-{_env_label(task_name)}"
    return f"{AGXCAVE_NAMESPACE}/{task_id_name}-v0"


def validate_env_id(env_id: str) -> str:
    env_id = _require_non_empty(env_id, "env id")
    if not ENV_ID_RE.fullmatch(env_id):
        raise ProjectCreationError(
            f"env id {env_id!r} must be non-empty and end with '-vN', "
            "where N is an integer."
        )
    return env_id


def _agxcave_task_id_parts(env_id: str) -> tuple[str, int]:
    env_id = validate_env_id(env_id)
    base, version = env_id.rsplit("-v", 1)
    if "/" in base:
        namespace, task_id_name = base.split("/", 1)
        if namespace != AGXCAVE_NAMESPACE:
            raise ProjectCreationError(
                f"env id namespace must be {AGXCAVE_NAMESPACE!r}."
            )
    else:
        task_id_name = base
    if not task_id_name:
        raise ProjectCreationError("env id task name must not be empty.")
    return task_id_name, int(version)


def _canonical_agxcave_env_id(env_id: str) -> str:
    task_id_name, version = _agxcave_task_id_parts(env_id)
    return f"{AGXCAVE_NAMESPACE}/{task_id_name}-v{version}"


def validate_training_algorithm(value: str) -> str:
    normalized = _require_non_empty(value, "training algorithm").strip().lower()
    normalized = TRAINING_ALGORITHM_ALIASES.get(normalized, normalized)
    if normalized not in TRAINING_ALGORITHMS:
        choices = ", ".join(TRAINING_ALGORITHMS)
        raise ProjectCreationError(
            f"training algorithm {value!r} is not supported. Choose one of: {choices}."
        )
    return normalized


def _validate_toml_string(value: str, name: str) -> str:
    value = _require_non_empty(value, name)
    if '"' in value or "\n" in value or "\r" in value:
        raise ProjectCreationError(f"{name} must not contain quotes or newlines.")
    return value


def dependency_string(
    agxcave_url: str = DEFAULT_AGXCAVE_URL,
    agxcave_ref: str = DEFAULT_AGXCAVE_REF,
) -> str:
    url = _validate_toml_string(agxcave_url, "AGXCave URL")
    ref = _validate_toml_string(agxcave_ref, "AGXCave ref")
    return f"agxcave[learn] @ {url}@{ref}"


def _has_path_separator(value: str) -> bool:
    path = Path(value)
    return path.is_absolute() or len(path.parts) != 1 or value in {".", ".."}


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _project_paths(output_dir: Path, project_name: str) -> tuple[Path, Path]:
    if _has_path_separator(project_name):
        raise ProjectCreationError(
            "project_name must be a directory name, not an absolute path or nested path."
        )

    resolved_output_dir = output_dir.expanduser().resolve(strict=False)
    project_dir = (resolved_output_dir / project_name).resolve(strict=False)
    if not _is_relative_to(project_dir, resolved_output_dir):
        raise ProjectCreationError(
            "project directory must stay inside output directory."
        )
    return resolved_output_dir, project_dir


def create_project_spec(
    project_name: str,
    *,
    output_dir: Path | str = Path.cwd(),
    package_name: str | None = None,
    task_name: str = DEFAULT_TASK_NAME,
    env_id: str | None = None,
    agxcave_url: str = DEFAULT_AGXCAVE_URL,
    agxcave_ref: str = DEFAULT_AGXCAVE_REF,
    training_algorithm: str = DEFAULT_TRAINING_ALGORITHM,
    force: bool = False,
) -> ProjectSpec:
    project_name = _require_non_empty(project_name, "project name")
    task_name = _require_non_empty(task_name, "task name")
    output_dir, project_dir = _project_paths(Path(output_dir), project_name)
    package_name = normalize_package_name(package_name or project_name)
    task_module = normalize_package_name(task_name)
    config_module = f"{task_module}_cfg"
    config_class = _config_class_name(task_name)
    env_id = _canonical_agxcave_env_id(
        env_id.strip()
        if env_id is not None
        else default_env_id(project_name, task_name)
    )
    distribution_name = _validate_toml_string(
        normalize_distribution_name(project_name), "project distribution name"
    )
    agxcave_url = _validate_toml_string(agxcave_url, "AGXCave URL")
    agxcave_ref = _validate_toml_string(agxcave_ref, "AGXCave ref")
    training_algorithm = validate_training_algorithm(training_algorithm)
    dependency_string(agxcave_url, agxcave_ref)

    return ProjectSpec(
        project_name=project_name,
        distribution_name=distribution_name,
        package_name=package_name,
        task_name=task_name,
        task_module=task_module,
        config_module=config_module,
        config_class=config_class,
        env_id=env_id,
        output_dir=output_dir,
        project_dir=project_dir,
        agxcave_url=agxcave_url,
        agxcave_ref=agxcave_ref,
        training_algorithm=training_algorithm,
        force=force,
    )


def _read_template(path: Path) -> str:
    if not path.exists():
        raise ProjectCreationError(f"template file not found: {path}")
    return path.read_text(encoding="utf-8")


def _render_pyproject(spec: ProjectSpec) -> str:
    dependency = dependency_string(
        spec.agxcave_url,
        spec.agxcave_ref,
    )
    pyproject = dedent(
        f"""
        [project]
        name = "{spec.distribution_name}"
        version = "0.1.0"
        description = "AGXCave project generated from the starter template"
        readme = "README.md"
        requires-python = ">=3.10"
        dependencies = [
          "{dependency}",
        ]

        [project.entry-points."agxcave.tasks"]
        {spec.package_name} = "{spec.package_name}"

        [build-system]
        requires = ["setuptools>=61.0"]
        build-backend = "setuptools.build_meta"

        [tool.setuptools.packages.find]
        include = ["{spec.package_name}*"]
        """
    ).lstrip()
    if spec.training_algorithm == TRAINING_ALGORITHM_SB3_PPO:
        pyproject += dedent(
            f"""

            [tool.setuptools.package-data]
            "{spec.package_name}" = ["*.yaml"]
            """
        ).lstrip()
    return pyproject


def _render_readme(spec: ProjectSpec) -> str:
    training_note = _render_training_readme_note(spec)
    training_section = _render_training_readme_section(spec)
    readme = dedent(
        f"""
        # {spec.project_name}

        Standalone AGXCave project generated from the starter template.
        This project installs AGXCave with the `learn` extra.

        The placeholder task is registered as:

        ```text
        {spec.env_id}
        ```

        ## Setup

        Source AGX before installing or running the project:

        ```bash
        source /opt/Algoryx/AGX-2.40.1.1/setup_env.bash
        ```

        Install with uv:

        ```bash
        uv sync
        ```

        Or install into an active virtual environment:

        ```bash
        pip install -e .
        ```

        ## Verify

        ```bash
        uv run agxcave list-tasks
        ```

        Fill in `{spec.package_name}/{spec.config_module}.py` before running or
        training the task.
        {{training_note}}

        ## Run

        After implementing the environment config:

        ```bash
        uv run agxcave random-agent {spec.env_id} --num_episodes 1 --headless
        ```

        {{training_section}}

        See `docs/getting_started.md` in the AGXCave repository for AGX setup,
        environment setup, and full CLI documentation.
        """
    ).lstrip()
    return readme.replace("{training_note}", training_note).replace(
        "{training_section}", training_section
    )


def _render_training_readme_note(spec: ProjectSpec) -> str:
    if spec.training_algorithm == TRAINING_ALGORITHM_SB3_PPO:
        return f"Edit `{spec.package_name}/sb3_ppo_cfg.yaml` for SB3 PPO settings."
    return "No training configuration was generated."


def _render_training_readme_section(spec: ProjectSpec) -> str:
    if spec.training_algorithm == TRAINING_ALGORITHM_SB3_PPO:
        return dedent(
            f"""
            ## Train

            After implementing the environment config and tuning the PPO settings:

            ```bash
            uv run agxcave train {spec.env_id} --headless --num_envs 4 --device cpu
            ```
            """
        ).strip()
    return dedent(
        """
        ## Train

        Add a training config and register it in the package `__init__.py` when
        you are ready to train this task.
        """
    ).strip()


def _render_root_package_init(spec: ProjectSpec) -> str:
    registration_kwargs = _render_registration_kwargs(spec)
    task_id_name, task_id_version = _agxcave_task_id_parts(spec.env_id)
    return (
        f'"""{spec.project_name} AGXCave task package."""\n\n'
        "import gymnasium as gym\n\n"
        "from agxcave.agxtasks.registry import agxcave_task_id\n\n"
        "CONFIG_BASE = __name__\n\n"
        "gym.register(\n"
        f'    id=agxcave_task_id("{task_id_name}", version={task_id_version}),\n'
        '    entry_point="agxcave.agxenvs:ManagerBasedEnv",\n'
        "    disable_env_checker=True,\n"
        "    kwargs={\n"
        f"{registration_kwargs}\n"
        "    },\n"
        ")\n"
    )


def _render_registration_kwargs(spec: ProjectSpec) -> str:
    lines = [
        f'"env_cfg_entry_point": f"{{CONFIG_BASE}}.{spec.config_module}:{spec.config_class}",'
    ]
    if spec.training_algorithm == TRAINING_ALGORITHM_SB3_PPO:
        lines.append('"sb3_cfg_entry_point": f"{CONFIG_BASE}:sb3_ppo_cfg.yaml",')
    lines.append(
        '"teleoperation_cfg_entry_point": '
        '"agxcave.agxtasks.excavator.teleoperation_cfg",'
    )
    return "\n".join(f"        {line}" for line in lines)


def _render_env_config(spec: ProjectSpec) -> str:
    template = _read_template(ENV_CFG_TEMPLATE)
    return template.format(
        config_class=spec.config_class,
        config_module=spec.config_module,
        env_id=spec.env_id,
        task_name=spec.task_name,
    )


def _render_agent_config(spec: ProjectSpec) -> str:
    template = _read_template(SB3_PPO_CFG_TEMPLATE)
    experiment_name = f"{spec.package_name}_{spec.task_module}_sb3"
    return template.format(experiment_name=experiment_name)


def _render_mdp_placeholder(name: str) -> str:
    return f"# TODO: define task-specific {name} here.\n"


def _render_mdp_init() -> str:
    return dedent(
        """
        from agxcave.agxenvs.mdp import *
        from .observations import *
        from .rewards import *
        from .terminations import *
        """
    ).lstrip()


def _project_files(spec: ProjectSpec) -> dict[Path, str]:
    package_root = Path(spec.package_name)

    files = {
        Path("README.md"): _render_readme(spec),
        Path("pyproject.toml"): _render_pyproject(spec),
        package_root / "__init__.py": _render_root_package_init(spec),
        package_root / f"{spec.config_module}.py": _render_env_config(spec),
        package_root / "mdp" / "__init__.py": _render_mdp_init(),
        package_root / "mdp" / "observations.py": _render_mdp_placeholder(
            "observations"
        ),
        package_root / "mdp" / "rewards.py": _render_mdp_placeholder("rewards"),
        package_root / "mdp" / "terminations.py": _render_mdp_placeholder(
            "terminations"
        ),
    }
    if spec.training_algorithm == TRAINING_ALGORITHM_SB3_PPO:
        files[package_root / "sb3_ppo_cfg.yaml"] = _render_agent_config(spec)
    return files


def _resolve_target(project_dir: Path, relative_path: Path) -> Path:
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ProjectCreationError(f"unsafe template path: {relative_path}")

    project_dir = project_dir.resolve(strict=False)
    target = (project_dir / relative_path).resolve(strict=False)
    if not _is_relative_to(target, project_dir):
        raise ProjectCreationError(
            f"template path escapes project directory: {relative_path}"
        )
    return target


def create_project(spec: ProjectSpec) -> Path:
    if spec.project_dir.exists() and any(spec.project_dir.iterdir()) and not spec.force:
        raise ProjectCreationError(
            f"{spec.project_dir} already exists and is not empty. Use --force to overwrite generated files."
        )

    for relative_path, content in _project_files(spec).items():
        target = _resolve_target(spec.project_dir, relative_path)
        if target.exists() and target.is_dir():
            raise ProjectCreationError(
                f"cannot overwrite directory with file: {target}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    return spec.project_dir


def _print_summary(spec: ProjectSpec) -> None:
    print(f"Created AGXCave project: {spec.project_dir}")
    print(f"Package: {spec.package_name}")
    print(f"Task: {spec.env_id}")
    print(f"Training: {TRAINING_ALGORITHMS[spec.training_algorithm]}")
    print()
    print("Next:")
    print(f"  cd {spec.project_dir}")
    print("  uv sync")
    print("  uv run agxcave list-tasks")


def _prompt_value(
    label: str,
    *,
    default: str | None = None,
    input_func=None,
) -> str:
    if input_func is None:
        input_func = input

    prompt = f"{label}"
    if default:
        prompt += f" [{default}]"
    prompt += ": "

    while True:
        value = input_func(prompt).strip()
        if value:
            return value
        if default:
            return default
        print(f"{label} is required.")


def _prompt_training_algorithm(
    default: str,
    *,
    input_func=None,
) -> str:
    if input_func is None:
        input_func = input

    print("Training algorithm:")
    choices = list(TRAINING_ALGORITHMS)
    for index, value in enumerate(choices, start=1):
        print(f"  {index}. {TRAINING_ALGORITHMS[value]} ({value})")

    while True:
        value = input_func(f"Training algorithm [{default}]: ").strip()
        if not value:
            return default
        if value.isdecimal():
            choice_index = int(value) - 1
            if 0 <= choice_index < len(choices):
                return choices[choice_index]
        try:
            return validate_training_algorithm(value)
        except ProjectCreationError as exc:
            print(exc)


def _fill_interactive_args(
    args: argparse.Namespace,
    *,
    input_func=None,
) -> argparse.Namespace:
    print("Create a new AGXCave project")
    args.project_name = _prompt_value(
        "Project name",
        default=args.project_name,
        input_func=input_func,
    )
    output_default = str(args.output_dir or Path.cwd())
    args.output_dir = Path(
        _prompt_value(
            "Project location",
            default=output_default,
            input_func=input_func,
        )
    )
    args.training_algorithm = _prompt_training_algorithm(
        validate_training_algorithm(args.training_algorithm),
        input_func=input_func,
    )
    return args


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a standalone AGXCave project with a starter task."
    )
    parser.add_argument(
        "project_name",
        nargs="?",
        help="Project directory and display name. Omit to choose interactively.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Parent directory for the generated project. Defaults to the current directory.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for project name, location, and training algorithm before creating files.",
    )
    parser.add_argument(
        "--package-name",
        default=None,
        help="Python package name. Defaults to a normalized project name.",
    )
    parser.add_argument(
        "--task-name",
        default=DEFAULT_TASK_NAME,
        help="Task label used for generated module names and the default env id.",
    )
    parser.add_argument(
        "--env-id",
        default=None,
        help="Gymnasium environment id. Defaults to <ProjectName>-<TaskName>-v0.",
    )
    parser.add_argument(
        "--agxcave-ref",
        default=DEFAULT_AGXCAVE_REF,
        help=f"Git ref for the AGXCave dependency. Defaults to {DEFAULT_AGXCAVE_REF}.",
    )
    parser.add_argument(
        "--agxcave-url",
        default=DEFAULT_AGXCAVE_URL,
        help="Git URL for the AGXCave dependency.",
    )
    parser.add_argument(
        "--training-algorithm",
        default=DEFAULT_TRAINING_ALGORITHM,
        help=(
            "Training config to generate. "
            f"Choices: {', '.join(TRAINING_ALGORITHMS)}. "
            f"Defaults to {DEFAULT_TRAINING_ALGORITHM}."
        ),
    )
    parser.add_argument(
        "--with-learn",
        dest="_with_learn",
        action="store_true",
        default=True,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite generated files in an existing project directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.interactive or args.project_name is None:
        args = _fill_interactive_args(args)

    try:
        spec = create_project_spec(
            args.project_name,
            output_dir=args.output_dir or Path.cwd(),
            package_name=args.package_name,
            task_name=args.task_name,
            env_id=args.env_id,
            agxcave_url=args.agxcave_url,
            agxcave_ref=args.agxcave_ref,
            training_algorithm=args.training_algorithm,
            force=args.force,
        )
        create_project(spec)
    except ProjectCreationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _print_summary(spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
