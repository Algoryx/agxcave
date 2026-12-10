from __future__ import annotations

from typing import Optional
import logging
import random
import time

import agxSDK
import gymnasium as gym
import numpy as np
import torch
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.scene import InteractiveScene
from agxcave.agxenvs.ui import Viewer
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
    CurriculumManager,
)
from .manager_based_env_cfg import ManagerBasedEnvCfg

logger = logging.getLogger(__name__)


class ManagerBasedEnv(gym.Env):
    """Single-env wrapper that builds AGX simulation, scene, and managers from config."""

    difficulty: float

    def __init__(
        self,
        cfg: ManagerBasedEnvCfg,
        **kwargs,
    ):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self._pending_gymnasium_seed = cfg.seed

        # Seed the global RNGs before building the scene and managers.
        if cfg.seed is not None:
            ManagerBasedEnv.seed(cfg.seed)

        # ────────────────────────────────────────────────────────────────────
        # 0) Build SimulationContext + InteractiveScene
        # ────────────────────────────────────────────────────────────────────

        # SimulationContext constructor takes (SimulationCfg)
        self._sim_ctx = SimulationContext(cfg.sim, agx_args=kwargs.get("agx_args", None))
        self.sim: agxSDK.Simulation = self._sim_ctx.sim  # agxSDK.Simulation instance
        self.app = self._sim_ctx.app  # agxRender.Application or None
        self.root = self._sim_ctx.root
        # Build the scene under that same sim & app
        self.scene = InteractiveScene(cfg.scene, sim_ctx=self._sim_ctx)

        # ────────────────────────────────────────────────────────────────────
        # 1) Instantiate all managers (most are optional)
        # ────────────────────────────────────────────────────────────────────

        self.command_manager = CommandManager(cfg.commands, self)
        logger.info(self.command_manager)
        self.action_manager = ActionManager(cfg.actions, self)
        logger.info(self.action_manager)
        self.reward_manager = RewardManager(cfg.rewards, self)
        logger.info(self.reward_manager)
        # Initialize curriculum manager AFTER reward manager so it can access reward terms
        if cfg.curriculums is not None:
            self.curriculum_manager = CurriculumManager(cfg.curriculums, self)
            logger.info(self.curriculum_manager)
        else:
            self.curriculum_manager = None
        # Initialize observations after curriculum so terms may read curriculum state.
        self.observation_manager = ObservationManager(cfg.observations, self)
        logger.info(self.observation_manager)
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
            self.termination_manager = None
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
        self._last_obs = None  # Cache for idle frames
        self.episode_length_buf = torch.zeros(1, device=self.device, dtype=torch.long)

        # Initialize extras dictionary for logging internal state
        self.extras = {}
        self.total_step_count = 0  # For curriculum learning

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
            "curriculum_manager",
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
        gymnasium_seed = seed if seed is not None else self._pending_gymnasium_seed
        super().reset(seed=gymnasium_seed)
        self._pending_gymnasium_seed = None
        if seed is not None:
            ManagerBasedEnv.seed(seed)

        self.extras["log"] = {}

        # Curriculum consumes the completed episode before scene state, counters,
        # or manager statistics are cleared, and prepares the next scene reset.
        if self.curriculum_manager is not None:
            self.curriculum_manager.compute()

        self.extras.pop("termination_reason", None)

        self.scene.reset()
        if self.event_manager is not None:
            self.event_manager.apply(mode="reset")

        relaxation_result = self.scene.post_reset_relaxation()
        # Reset setup may have queried sensors before the physical state settled.
        # Initial observations and manager baselines must sample the settled state.
        for sensor in self.scene.sensors.values():
            sensor.reset_after_relaxation(relaxation_result.steps)
            if self._sim_ctx.render_interval > 0:
                sensor.prepare_initial_observation(self._sim_ctx.render)
        self.extras["log"].update(
            {
                "ResetRelaxation/steps": relaxation_result.steps,
                "ResetRelaxation/stable": float(relaxation_result.stable),
            }
        )

        # Reset manager bookkeeping after establishing the settled scene.
        # Event bookkeeping resets stateful event terms without reapplying events.
        for manager in (
            self.action_manager,
            self.reward_manager,
            self.cost_manager,
            self.curriculum_manager,
            self.command_manager,
            self.event_manager,
            self.termination_manager,
        ):
            if manager is not None:
                self.extras["log"].update(manager.reset())

        # Handle teleoperation separately due to scene update requirement
        if self.teleoperation_manager:
            teleopt_info = self.teleoperation_manager.reset()
            if teleopt_info:
                self.extras["log"].update(teleopt_info)
            if self.scene.scene_decorator is not None:
                self.scene.update_overlay(StepContext(info=teleopt_info.get("keybind_info")))

        # Bookkeeping resets above retain the completed episode's counters.
        # Observation history initialization and dt=0 reward/cost evaluation start at step zero.
        self.step_count = 0
        self.episode_length_buf = torch.zeros((), device=self.device, dtype=torch.long)

        # Fill observation history after other managers and episode counters reset.
        # Read the initialized result without appending the first sample twice.
        self.extras["log"].update(self.observation_manager.reset())
        self.obs_buf = self.observation_manager.observations
        # dt=0.0 indicates "instantaneous" reset for reward/cost evaluation.
        if self.reward_manager:
            self.reward = self.reward_manager.compute(dt=0.0)
        if self.cost_manager:
            self.cost_buf = self.cost_manager.compute(dt=0.0)

        info = {"cost": self.cost_buf} if self.cost_manager else {}
        # Add extras to info for external access
        info["extras"] = self.extras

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

        if info.get("teleop_paused", False):
            if self.scene.scene_decorator is not None:
                self.scene.update_overlay(StepContext(info=info.get("keybind_info")))
            self._sim_ctx.render()
            # Limit CPU polling while paused, since physics no longer paces the loop.
            time.sleep(1 / 60)
            info["action_source"] = "none"
            terminated = info.get("teleop_terminate_episode", False)
            if terminated:
                self._log_task_termination_flags()
            self._update_episode_info(info, terminated=terminated, truncated=False)
            return self._last_obs, 0.0, terminated, False, info

        # If no action is provided, we don't need to compute observations, rewards, costs, events
        if action is None:
            self._sim_step_count += 1
            do_render = self.cfg.sim.render_interval > 0 and (
                (self._sim_step_count % self.cfg.sim.render_interval) == 0
            )
            # Advance one physics step of the simulation
            self._sim_ctx.step(render=do_render)
            for sensor in self.scene.sensors.values():
                sensor.update(self._sim_ctx.dt)
            info["action_source"] = action_source
            if self.scene.scene_decorator is not None:
                self.scene.update_overlay(StepContext(info=info.get("keybind_info")))
            return self._last_obs, 0.0, False, False, info

        # Process action if provided, from keyboard or from agent
        self.action_manager.process_action(torch.as_tensor(action).to(self.device))

        # "Inner physics loop" = apply + possibly draw + step + scene.update
        for _ in range(self.cfg.decimation):
            self._sim_step_count += 1
            if self.action_manager:
                self.action_manager.apply_action()

            # Decide whether to render this step
            do_render = self.cfg.sim.render_interval > 0 and (self._sim_step_count % self.cfg.sim.render_interval) == 0

            # Advance one physics step (with optional OSG draw)
            self._sim_ctx.step(render=do_render)

            for sensor in self.scene.sensors.values():
                sensor.update(self._sim_ctx.dt)

            # Update HUD only when we actually render, and collect only the terms the decorator shows:
            # collecting all terms is costly when they are large, e.g. camera image observations.
            if do_render and self.scene.scene_decorator is not None:
                shown = self.scene.scene_decorator.cfg
                self.scene.update_overlay(
                    StepContext(
                        actions=self.action_manager.get_active_iterable_terms() if shown.actions_to_screen else [],
                        observations=(
                            self.observation_manager.get_active_iterable_terms() if shown.observations_to_screen else []
                        ),
                        rewards=self.reward_manager.get_active_iterable_terms() if shown.rewards_to_screen else [],
                        info=info.get("keybind_info"),
                    )
                )

        self.step_count += 1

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

        if terminated or truncated:
            self._log_task_termination_flags()

        # Score the transition using the command that the policy observed.
        if self.reward_manager:
            self.reward = self.reward_manager.compute(dt=self.step_dt)
        if self.cost_manager:
            self.cost_buf = self.cost_manager.compute(dt=self.step_dt)
            info["cost"] = self.cost_buf
        if self.command_manager:
            self.command_manager.compute(dt=self.step_dt)

        # The next action should see the updated command in its observation.
        self.obs_buf = self.observation_manager.compute()
        self._last_obs = self.obs_buf
        info["action_source"] = action_source

        # Individual reward terms are already captured in self.extras["log"] from managers
        # Add step-level reward terms to extras for immediate monitoring
        if self.reward_manager is not None:
            for term_name in self.reward_manager._term_names:
                step_reward = self.reward_manager._step_reward.get(term_name, 0.0)
                self.extras[f"Step_Reward/{term_name}"] = step_reward

        # Add curriculum state to extras for monitoring
        if self.curriculum_manager is not None:
            for term_name, term_state in self.curriculum_manager._curriculum_state.items():
                for key, value in term_state.items():
                    self.extras[f"Curriculum/{term_name}/{key}"] = value

        # Update total step count for curriculum learning
        self.total_step_count += 1

        self._update_episode_info(info, terminated=terminated, truncated=truncated)

        return self.obs_buf, float(self.reward), terminated, truncated, info

    def _log_task_termination_flags(self) -> None:
        """Record current task termination flags in the episode metadata and log."""
        if self.termination_manager is None:
            return
        for name, flag in self.termination_manager._term_dones.items():
            key = f"Episode_Termination/{name}"
            value = int(flag)
            self.extras[key] = value
            if "log" in self.extras:
                self.extras["log"][key] = value

    def _update_episode_info(self, info: dict, *, terminated: bool, truncated: bool) -> None:
        """Publish episode metadata without advancing simulation or manager state."""
        teleop_terminated = int(info.get("teleop_terminate_episode", False))
        self.extras["Episode_Termination/teleoperation"] = teleop_terminated
        if "log" in self.extras:
            self.extras["log"]["Episode_Termination/teleoperation"] = teleop_terminated

        # Update extras with step-level internal state
        self.extras["episode_length"] = self.step_count
        self.extras["sim_step_count"] = self._sim_step_count
        self.extras["total_step_count"] = self.total_step_count
        self.extras["terminated"] = terminated
        self.extras["truncated"] = truncated

        # Merge log data (including Episode_Termination data) into main extras for wandb
        if "log" in self.extras:
            self.extras.update(self.extras["log"])

        # Add extras to info for external access
        info["extras"] = self.extras

    def render(self) -> None:
        """Draw the current state without advancing physics."""
        self._sim_ctx.render()

    # ────────────────────────────────────────────────────────────────────────────
    #  Misc helpers / properties
    # ────────────────────────────────────────────────────────────────────────────

    @property
    def viewer(self) -> Viewer | None:
        """Camera controller owned by the scene, if rendering is enabled."""
        return self.scene.viewer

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
        random.seed(seed)
        return seed

    def close(self):

        if self.command_manager is not None:
            self.command_manager.set_debug_vis(False)
        self.scene.close()

        self._sim_ctx.close()
        # Delete all managers & scene after scene-owned AGX objects have been closed.
        for attr in (
            "action_manager",
            "observation_manager",
            "reward_manager",
            "cost_manager",
            "command_manager",
            "curriculum_manager",
            "event_manager",
            "termination_manager",
            "scene",
            "teleoperation_manager",
        ):
            if hasattr(self, attr):
                delattr(self, attr)

    # ────────────────────────────────────────────────────────────────────────────
    #  Internal – Build Gym spaces from managers
    # ────────────────────────────────────────────────────────────────────────────
    def _configure_gym_spaces(self):
        assert hasattr(self.observation_manager, "space"), "ObservationManager must expose .space"
        self.observation_space = self.observation_manager.space

        assert hasattr(self.action_manager, "space"), "ActionManager must expose .space"
        self.action_space = self.action_manager.space
