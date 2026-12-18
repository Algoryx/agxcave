"""Generate docs/tasks/catalogue.md from registered tasks and bundled policies.

Run from a checkout with AGX sourced:
    uv run python scripts/generate_task_catalogue.py [--screenshots | --refresh-screenshots [TASK_ID] | --check]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tomllib
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

if TYPE_CHECKING:
    from gymnasium.envs.registration import EnvSpec
    from agxcave.agxenvs import ManagerBasedEnvCfg


REPOSITORY = Path(__file__).resolve().parents[1]
CATALOGUE = Path("docs/tasks/catalogue.md")
DESCRIPTIONS = Path("docs/tasks/descriptions.toml")
SCREENSHOTS = Path("docs/tasks/screenshots")
GITHUB_SOURCE = "https://github.com/Algoryx/agxcave/blob/main"


@dataclass(frozen=True)
class Policy:
    label: str
    command: str


@dataclass(frozen=True)
class Task:
    id: str
    description: str
    config: str
    policies: tuple[Policy, ...]
    screenshot: str | None = None
    properties: tuple[tuple[str, str], ...] = ()

    @property
    def name(self) -> str:
        return self.id.split("/", 1)[1]


def screenshot_path(task_id: str) -> Path:
    return SCREENSHOTS / f"{task_id.split('/', 1)[1]}.png"


def config_items(config: object | None) -> dict[str, object]:
    """Read manager configuration entries with instance overrides applied."""
    if config is None:
        return {}
    if isinstance(config, dict):
        return config
    return {**vars(type(config)), **vars(config)}


def configuration_properties(cfg: ManagerBasedEnvCfg) -> tuple[tuple[str, str], ...]:
    """Describe resolved default configuration without creating runtime objects."""
    from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
    from agxcave.agxenvs.managers import (
        ActionTermCfg,
        ObservationGroupCfg,
        ObservationTermCfg,
        RewardTermCfg,
        TerminationTermCfg,
    )
    from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainBaseCfg

    assets = [
        f"`{name}`: {asset.class_type.__name__}"
        for name, asset in config_items(cfg.scene).items()
        if isinstance(asset, AssetBaseCfg)
    ]
    terrain = [
        f"`{name}`: {type(value).__name__.removesuffix('Cfg')}"
        for name, value in config_items(cfg.scene).items()
        if isinstance(value, TerrainBaseCfg)
    ]
    actions = [
        f"`{name}`: {term.class_type.__name__}"
        for name, term in config_items(cfg.actions).items()
        if isinstance(term, ActionTermCfg)
    ]
    observations = []
    for name, group in config_items(cfg.observations).items():
        if isinstance(group, ObservationGroupCfg):
            terms = [f"`{key}`" for key, term in config_items(group).items() if isinstance(term, ObservationTermCfg)]
            observations.append(f"**{name}:** {', '.join(terms) or 'None'}")
    rewards = [
        f"`{name}` (weight {term.weight:g})"
        for name, term in config_items(cfg.rewards).items()
        if isinstance(term, RewardTermCfg) and term.weight != 0
    ]
    terminations = []
    for name, term in config_items(cfg.terminations).items():
        if isinstance(term, TerminationTermCfg):
            details = ["timeout"] if term.time_out else []
            if "limit" in term.params:
                details.append(f"limit={term.params['limit']}")
            suffix = f" ({', '.join(details)})" if details else ""
            terminations.append(f"`{name}`{suffix}")
    return (
        ("Scene assets", "; ".join(assets + terrain) or "None"),
        ("Actions", "; ".join(actions) or "None"),
        ("Observations", "; ".join(observations) or "None"),
        ("Rewards", "; ".join(rewards) or "None"),
        ("Episode end", "; ".join(terminations) or "None"),
        ("Control frequency", f"{1 / (cfg.sim.dt * cfg.decimation):g} Hz"),
    )


def load_task_properties(task_id: str) -> tuple[tuple[str, str], ...]:
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    return configuration_properties(parse_env_cfg(task_id))


def capture_screenshots(tasks: list[Task], root: Path, *, refresh: bool = False) -> list[str]:
    """Capture tasks in separate processes to release AGX/graphics state between scenes."""
    failures = []
    for task in tasks:
        output = root / screenshot_path(task.id)
        if output.is_file() and not refresh:
            continue
        print(f"Capturing {task.id}...", flush=True)
        try:
            subprocess.run(
                [sys.executable, str(root / "scripts/capture_task_screenshot.py"), task.id, str(output)],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if not output.is_file():
                raise RuntimeError("Capture process did not produce a screenshot.")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError) as error:
            failures.append(task.id)
            print(f"Screenshot failed for {task.id}: {error}", file=sys.stderr)
            if isinstance(error, subprocess.CalledProcessError):
                print((error.stdout + error.stderr)[-3000:], file=sys.stderr)
    return failures


def discover_policies(root: Path, task_id: str) -> tuple[Policy, ...]:
    """Find each checkpoint under pretrained/<task ID>/<framework>.

    Read SB3's JSON metadata without deserializing its pickled Python objects.
    LFS pointers must be fetched before generating policy commands.
    """
    directory = root / "pretrained" / task_id
    policies = []
    for framework in sorted(directory.iterdir()) if directory.exists() else []:
        if not framework.is_dir():
            continue
        if framework.name == "sb3":
            for checkpoint in sorted(framework.rglob("*.zip")):
                try:
                    with ZipFile(checkpoint) as archive:
                        data = json.loads(archive.read("data"))
                except BadZipFile as error:
                    raise ValueError(f"Cannot read {checkpoint}; fetch Git LFS assets with `git lfs pull`.") from error
                if "clip_range" in data:
                    algorithm = "PPO"
                elif "target_entropy" in data:
                    algorithm = "SAC"
                else:
                    raise ValueError(f"Cannot identify a supported SB3 algorithm in {checkpoint}.")
                command = shlex.join(
                    ["uv", "run", "agxcave", "play", "sb3", task_id, checkpoint.relative_to(root).as_posix()]
                )
                policies.append(Policy(f"SB3 {algorithm}", f"{command} --algorithm {algorithm}"))
        elif framework.name == "lerobot":
            for config in sorted(framework.rglob("config.json")):
                checkpoint = config.parent
                if not (checkpoint / "model.safetensors").is_file():
                    continue
                command = shlex.join(
                    ["uv", "run", "agxcave", "play", "lerobot", task_id, checkpoint.relative_to(root).as_posix()]
                )
                policies.append(Policy("LeRobot", command))
        elif any(path.is_file() and path.name != ".gitkeep" for path in framework.rglob("*")):
            raise ValueError(f"Add playback command support for pretrained framework: {framework.name}")
    return tuple(policies)


def collect_tasks(specs: Iterable[EnvSpec], root: Path) -> list[Task]:
    """Collect bundled task registrations, excluding installed external providers."""
    with (root / DESCRIPTIONS).open("rb") as file:
        descriptions = tomllib.load(file)["tasks"]
    tasks = []
    for spec in sorted(specs, key=lambda spec: spec.id):
        config = spec.kwargs.get("env_cfg_entry_point", "")
        if not config.startswith("agxcave.agxtasks."):
            continue
        module, class_name = config.split(":")
        source = Path(*module.split(".")).with_suffix(".py")
        if not (root / source).is_file():
            raise ValueError(f"Missing configuration source for {spec.id}: {source}")
        description = descriptions.get(spec.id, f"Environment configured by `{class_name}`.")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"Expected a nonempty description for {spec.id} in {DESCRIPTIONS}.")
        tasks.append(
            Task(
                spec.id,
                " ".join(description.split()),
                f"[{class_name}]({GITHUB_SOURCE}/{source.as_posix()})",
                discover_policies(root, spec.id),
                screenshot_path(spec.id).relative_to(CATALOGUE.parent).as_posix()
                if (root / screenshot_path(spec.id)).is_file()
                else None,
                load_task_properties(spec.id),
            )
        )
    if not tasks:
        raise ValueError("No bundled tasks found; refusing to generate an empty catalogue.")
    return tasks


def render_catalogue(tasks: list[Task]) -> str:
    lines = [
        "<!-- Generated by scripts/generate_task_catalogue.py; do not edit directly. -->",
        "# Registered task catalogue",
        "",
        f"All {len(tasks)} bundled task variants are listed below. Complete",
        "[Getting started](../guides/getting_started.md) first and run commands from",
        "the repository root with AGX sourced. Fetch Git LFS assets before playback.",
        "",
        "The zero-agent commands inspect task execution with zero actions.",
        "Tables describe registered defaults; saved",
        "policies and playback profiles may override these settings.",
        "",
        "| Task | Overview | Bundled policies |",
        "| --- | --- | --- |",
    ]
    for task in tasks:
        policies = ", ".join(dict.fromkeys(policy.label for policy in task.policies)) or "None"
        description = task.description.replace("|", "\\|")
        lines.append(f"| [{task.name}](#{task.name.lower()}) | {description} | {policies} |")
    for task in tasks:
        lines.extend(
            [
                "",
                f"## {task.name}",
                "",
                task.description,
                "",
            ]
        )
        if task.screenshot is not None:
            lines.extend([f"![{task.name} initial scene]({task.screenshot})", ""])
        lines.extend(["| Property | Value |", "| --- | --- |"])
        properties = [
            ("Task ID", f"`{task.id}`"),
            ("Environment configuration", task.config),
            *task.properties,
            (
                "Pretrained policies",
                ", ".join(dict.fromkeys(policy.label for policy in task.policies)) or "None bundled",
            ),
        ]
        for name, value in properties:
            lines.append(f"| {name} | {value.replace('|', r'\|')} |")
        lines.append("")
        if task.policies:
            lines.extend(["### Pretrained policies", ""])
            for policy in task.policies:
                lines.extend([f"{policy.label}:", "", "```bash", policy.command, "```", ""])
            if any(policy.label == "LeRobot" for policy in task.policies):
                lines.extend(["Install the `lerobot` extra first: `uv sync --extra lerobot`.", ""])
            lines.extend(["See [Policy playback](../guides/playback.md) for playback options and controls.", ""])
        else:
            lines.extend(
                [
                    "No pretrained policy is bundled for this task. Inspect it with zero actions:",
                    "",
                    "```bash",
                    f"uv run agxcave zero-agent {shlex.quote(task.id)} --num-episodes 1",
                    "```",
                    "",
                ]
            )
    lines.append("[Detailed task guides](../README.md#tasks)")
    return "\n".join(lines) + "\n"


def update_catalogue(root: Path, content: str, *, check: bool = False) -> int:
    target = root / CATALOGUE
    if check:
        if not target.exists() or target.read_text(encoding="utf-8") != content:
            print(f"{CATALOGUE} is out of date. Run: uv run python scripts/generate_task_catalogue.py")
            return 1
        print(f"{CATALOGUE} is up to date.")
    else:
        target.write_text(content, encoding="utf-8")
        print(f"Generated {CATALOGUE}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check", action="store_true", help="Report stale output or missing screenshots without writing files."
    )
    modes.add_argument(
        "--screenshots", action="store_true", help="Capture missing task screenshots before generating Markdown."
    )
    modes.add_argument(
        "--refresh-screenshots",
        nargs="?",
        const="",
        metavar="TASK_ID",
        help="Recapture the specified task's screenshot, or all task screenshots when no task ID is given.",
    )
    args = parser.parse_args()

    # Register tasks only when running the generator, not when importing its helpers.
    from agxcave.agxtasks import iter_registered_task_specs

    tasks = collect_tasks(iter_registered_task_specs(), REPOSITORY)
    failures = []
    if args.screenshots or args.refresh_screenshots is not None:
        capture_tasks = tasks
        if args.refresh_screenshots:
            capture_tasks = [task for task in tasks if task.id == args.refresh_screenshots]
            if not capture_tasks:
                parser.error(f"Unknown bundled task: {args.refresh_screenshots}")
        failures = capture_screenshots(capture_tasks, REPOSITORY, refresh=args.refresh_screenshots is not None)
        tasks = collect_tasks(iter_registered_task_specs(), REPOSITORY)
    result = update_catalogue(REPOSITORY, render_catalogue(tasks), check=args.check)
    if args.check:
        failures = [task.id for task in tasks if task.screenshot is None]
    if failures:
        print(f"Missing or failed screenshots: {', '.join(failures)}", file=sys.stderr)
        return 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
