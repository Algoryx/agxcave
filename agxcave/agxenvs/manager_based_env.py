# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import Optional
import logging

import gymnasium as gym
import numpy as np
import torch
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.scene import InteractiveScene
from agxcave.agxenvs.scene.scene_decorator import StepContext
from agxcave.agxenvs.managers import (
    ActionManager,
    ObservationManager,
    RewardManager,
    CostManager,
    CommandManager,
    TerminationManager,
    EventManager,
    TeleoperationManager,
)
from .manger_based_env_cfg import ManagerBasedEnvCfg

logger = logging.getLogger(__name__)


class ManagerBasedEnv(gym.Env):
    """Single‐env wrapper that builds AGX simulation, scene, and managers from config."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, cfg: ManagerBasedEnvCfg, render_mode: Optional[str] = None, **kwargs):
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        # Seed PyTorch / NumPy
        if cfg.seed is not None:
            ManagerBasedEnv.seed(cfg.seed)

        # ────────────────────────────────────────────────────────────────────
        # 0) Build SimulationContext + InteractiveScene
        # ────────────────────────────────────────────────────────────────────

        # SimulationContext constructor takes (SimulationCfg, render_mode)
        self._sim_ctx = SimulationContext(
            cfg.sim, render_mode=render_mode, agx_args=kwargs.get("agx_args", None)
        )
        self.sim = self._sim_ctx.sim  # agxSDK.Simulation instance
        self.app = self._sim_ctx.app  # agxOSG.ExampleApplication or None
        self.root = self._sim_ctx.root
        # Build the scene under that same sim & app
        self.scene = InteractiveScene(cfg.scene, sim=self.sim, app=self.app, root=self.root)
        self._sim_ctx.reset()

        # ────────────────────────────────────────────────────────────────────
        # 1) Instantiate all managers (most are optional)
        # ────────────────────────────────────────────────────────────────────
        self.command_manager = CommandManager(cfg.commands, self)
        logger.info(self.command_manager)
        self.action_manager = ActionManager(cfg.actions, self)
        logger.info(self.action_manager)
        self.observation_manager = ObservationManager(cfg.observations, self)
        logger.info(self.observation_manager)
        self.reward_manager = RewardManager(cfg.rewards, self)
        logger.info(self.reward_manager)
        if cfg.costs is not None:
            self.cost_manager = CostManager(cfg.costs, self)
            logger.info(self.cost_manager)
        else:
            self.cost_manager = None
        if cfg.events is not None:
            self.event_manager = EventManager(cfg.events, self)
            logger.info(self.event_manager)
        else:
            self.event_manager = None
        if cfg.terminations is not None:
            self.termination_manager = TerminationManager(cfg.terminations, self)
            logger.info(self.termination_manager)
        else:
            self.termination_manager = None  # type: ignore
        # Initialize teleoperation manager if configured
        if cfg.teleoperation is not None:
            self.teleoperation_manager = TeleoperationManager(cfg.teleoperation, self)
            logger.info(self.teleoperation_manager)
        else:
            self.teleoperation_manager = None

        # ────────────────────────────────────────────────────────────────────
        # 2) Internal buffers & counters
        # ────────────────────────────────────────────────────────────────────

        self.obs_buf = {}
        self.reward = 0.0
        self.cost_buf = {}
        self._sim_step_count = 0
        self.step_count = 0
        self._closed = False
        self._last_obs = None  # Cache for idle frames
        self.episode_length_buf = torch.zeros(1, device=self.device, dtype=torch.long)

        # ────────────────────────────────────────────────────────────────────
        # 3) Build Gym-compatible spaces
        # ────────────────────────────────────────────────────────────────────

        self._configure_gym_spaces()
        print("[INFO] ManagerBasedEnv initialized.")

    # --------------------------------------------------------------------------
    # Introspection helpers (safe to use from subprocess workers)
    # --------------------------------------------------------------------------
    def get_manager_summaries(self) -> list[str]:
        """Return printable summaries of available managers.

        This returns only plain strings to remain picklable when called via
        subprocess vectors (e.g., SB3's SubprocVecEnv.env_method).
        """
        summaries: list[str] = []
        for attr_name in [
            "action_manager",
            "observation_manager",
            "reward_manager",
            "termination_manager",
            "cost_manager",
            "event_manager",
            "command_manager",
            "teleoperation_manager",
        ]:
            manager_obj = getattr(self, attr_name, None)
            if manager_obj is not None:
                summaries.append(str(manager_obj))
        return summaries

    # ────────────────────────────────────────────────────────────────────────────
    #  Required Gym API
    # ────────────────────────────────────────────────────────────────────────────
    def reset(self, *, seed: Optional[int] = None, options=None):
        # 1) Seed the RNG if provided
        if seed is not None:
            ManagerBasedEnv.seed(seed)

        # 2) Reset the scene assets to their initial transforms
        self._sim_ctx.reset()

        # 3) Reset the AGX simulation itself: destroy all AGX bodies, constraints,
        # etc., then re-init
        self.scene.reset()

        # 4) Reset all managers (in any order)
        if self.command_manager:
            self.command_manager.reset()
        if self.action_manager:
            self.action_manager.reset()
        if self.observation_manager:
            self.observation_manager.reset()
        if self.reward_manager:
            self.reward_manager.reset()
        if self.cost_manager:
            self.cost_manager.reset()
        if self.event_manager:
            self.event_manager.reset()
        if self.termination_manager:
            self.termination_manager.reset()
        if self.teleoperation_manager:
            teleopt_info = self.teleoperation_manager.reset()
            if self.scene.scene_decorator is not None:
                self.scene.update(StepContext(info=teleopt_info.get("keybind_info")))

        # 5) Compute initial observation and reward/cost (dt=0.0 indicates "instantaneous" reset)
        self.obs_buf = self.observation_manager.compute()
        if self.reward_manager:
            self.reward = self.reward_manager.compute(dt=0.0)
        if self.cost_manager:
            self.cost_buf = self.cost_manager.compute(dt=0.0)

        info = {"cost": self.cost_buf} if self.cost_manager else {}
        self.step_count = 0
        self.episode_length_buf = torch.zeros((), device=self.device, dtype=torch.long)
        self._last_obs = self.obs_buf
        return self.obs_buf, info

    def step(self, action: np.ndarray | torch.Tensor | None):
        # Handle keyboard control if enabled
        info = {}
        action_source = "agent" if action is not None else "none"

        if self.teleoperation_manager is not None:
            action_override, teleopt_info = self.teleoperation_manager.compute()
            info.update(teleopt_info)
            if action_override is not None:
                action = action_override
                action_source = "teleop"

        # If no action is provided, we don't need to compute observations, rewards, costs, events
        if action is None:
            # Advance one physics step of the simulation
            self._sim_ctx.step(render=True)
            info["action_source"] = action_source
            if self.scene.scene_decorator is not None:
                self.scene.update(StepContext(info=info.get("keybind_info")))
            return self._last_obs, 0.0, False, False, info

        # Process action if provided, from keyboard or from agent
        self.action_manager.process_action(torch.as_tensor(action).to(self.device))

        # "Inner physics loop" = apply + possibly draw + step + scene.update
        for _ in range(self.cfg.decimation):
            self._sim_step_count += 1
            if self.action_manager:
                self.action_manager.apply_action()

            # Decide whether to render this step
            do_render = (self._sim_step_count % self.cfg.sim.render_interval) == 0 and (
                self.cfg.sim.render_mode is not None
            )
            # Advance one physics step (with optional OSG draw)
            self._sim_ctx.step(render=do_render)

            # Update HUD only when we actually render
            if do_render and self.scene.scene_decorator is not None:
                self.scene.update(
                    StepContext(
                        actions=self.action_manager.get_active_iterable_terms(),
                        observations=self.observation_manager.get_active_iterable_terms(),
                        info=info.get("keybind_info"),
                    )
                )

        # Post‐step: recompute observations, rewards, costs, events
        self.obs_buf = self.observation_manager.compute()
        if self.reward_manager:
            self.reward = self.reward_manager.compute(dt=self.step_dt)
        if self.cost_manager:
            self.cost_buf = self.cost_manager.compute(dt=self.step_dt)
            info["cost"] = self.cost_buf
        if self.command_manager:
            self.command_manager.compute(dt=self.step_dt)

        # Termination check
        terminated = False
        truncated = False
        if self.termination_manager:
            _ = self.termination_manager.compute()
            terminated = self.termination_manager.terminated
            truncated = self.termination_manager.time_outs

        # Check for teleoperation episode termination
        if info.get("teleop_terminate_episode", False):
            terminated = True

        self._last_obs = self.obs_buf
        self.step_count += 1
        info["action_source"] = action_source

        # Add individual reward terms to info for logging
        if self.reward_manager:
            for name, reward_value in self.reward_manager._step_reward.items():
                info[f"reward/{name}"] = float(reward_value)

        return self.obs_buf, float(self.reward), terminated, truncated, info

    # ────────────────────────────────────────────────────────────────────────────
    #  Misc helpers / properties
    # ────────────────────────────────────────────────────────────────────────────

    @property
    def physics_dt(self) -> float:
        return self.cfg.sim.dt

    @property
    def step_dt(self) -> float:
        return self.cfg.sim.dt * self.cfg.decimation

    @property
    def device(self):
        return getattr(self._sim_ctx, "device", torch.device("cpu"))

    @staticmethod
    def seed(seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        return seed

    def close(self):
        if self._closed:
            return

        else:
            self._sim_ctx.close()
            # Delete all managers & scene so SimulationContext can clean up AGX
            for attr in (
                "action_manager",
                "observation_manager",
                "reward_manager",
                "cost_manager",
                "command_manager",
                "event_manager",
                "termination_manager",
                "scene",
                "teleoperation_manager",
            ):
                if hasattr(self, attr):
                    delattr(self, attr)

        # Clear any AGX callbacks (forces, sensors, etc.)
        self._closed = True

    # ────────────────────────────────────────────────────────────────────────────
    #  Internal – Build Gym spaces from managers
    # ────────────────────────────────────────────────────────────────────────────
    def _configure_gym_spaces(self):
        assert hasattr(self.observation_manager, "space"), "ObservationManager must expose .space"
        self.observation_space = self.observation_manager.space

        assert hasattr(self.action_manager, "space"), "ActionManager must expose .space"
        self.action_space = self.action_manager.space
