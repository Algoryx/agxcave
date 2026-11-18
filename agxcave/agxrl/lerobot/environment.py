"""AGX environment creation and configuration for LeRobot workflows."""

from __future__ import annotations

import importlib
import logging
from dataclasses import fields
from typing import TYPE_CHECKING

import gymnasium as gym

import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

if TYPE_CHECKING:
    from .collectors import ControlMode

logger = logging.getLogger(__name__)


def keep_only_max_steps_termination(cfg, max_steps: int | None):
    terms = getattr(cfg, "terminations", None)
    if terms is None:
        raise TypeError("cfg.terminations must be a dataclass instance")

    disabled = []
    for f in fields(terms):
        name = f.name
        if name != "max_steps":
            setattr(terms, name, None)
            disabled.append(name)

    if max_steps is not None:
        ms = getattr(terms, "max_steps", None)
        if ms is None:
            raise ValueError("max_steps termination is missing or None, cannot overrride it.")

        if not hasattr(ms, "params") or "limit" not in ms.params:
            raise TypeError("max_steps must have a params dict containing the key 'limit'.")

        ms.params["limit"] = max_steps
        logger.info("Set max_steps limit to %s", max_steps)

    logger.info(f"Disabled terminations (keeping only max_steps): {', '.join(disabled)}")

    return cfg


def apply_teleoperation(cfg, task, teleop_device):
    teleop_entry = gym.spec(task).kwargs.get("teleoperation_cfg_entry_point")
    if not teleop_entry:
        raise RuntimeError(f"No teleoperation config for task: {task}")

    teleop_mod = importlib.import_module(teleop_entry)
    fn = getattr(teleop_mod, "create_env_cfg_with_teleoperation", None)
    if fn is None:
        raise RuntimeError("Teleoperation module missing 'create_env_cfg_with_teleoperation'")

    cfg = fn(cfg, teleop_device)
    return cfg


def create_env(
    task: str,
    control: ControlMode,
    teleop_device: str | None = None,
    headless: bool = False,
    render_interval: int = 1,
    agx_args: list[str] | None = None,
    clear_screen_text: bool = True,
    keep_only_max_steps: bool = True,
    max_steps: int | None = None,
    *,
    apply_play_mode: bool = False,
) -> gym.Env:
    """Create an environment for collection, replay, or policy playback.

    Policy playback opts into the task's ``play_mode()`` profile with
    ``apply_play_mode=True``.
    Policy-controlled collection and dataset replay retain their configuration
    by default. Operational rendering and episode options take precedence over
    the task profile. Human control requires a teleoperation entry point.
    """
    logger.info("Creating environment: %s", task)
    cfg = parse_env_cfg(task, device="cpu", headless=headless, render_interval=render_interval)

    if apply_play_mode:
        cfg.play_mode()
        cfg.sim.headless = headless
        cfg.sim.render_interval = render_interval

    if control == "human":
        if teleop_device is None:
            raise ValueError("teleop_device must be provided when control='human'")
        cfg = apply_teleoperation(cfg, task, teleop_device)
    if clear_screen_text:
        # reduce overhead
        cfg.scene.scene_decorator.actions_to_screen = False
        cfg.scene.scene_decorator.observations_to_screen = False
        cfg.scene.scene_decorator.rewards_to_screen = False

    if keep_only_max_steps:
        cfg = keep_only_max_steps_termination(cfg, max_steps)

    return gym.make(task, cfg=cfg, agx_args=agx_args if agx_args is not None else [])
