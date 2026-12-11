from __future__ import annotations

import logging
import random
import time
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import agxSDK
import gymnasium as gym
import numpy as np
import torch

# Due to a circular dependency between agxcave.agxenvs.assets and
# agxcave.agxenvs.scene, the scene module must be imported before
# teleoperation's MDP imports reach assets that depend on scene.materials.
from agxcave.agxenvs.scene import InteractiveScene

# Ensure scene module is imported first.
# isort: split

from agxcave.agxenvs.managers import (
    ActionManager,
    CommandManager,
    CostManager,
    CurriculumManager,
    EventManager,
    ObservationManager,
    RewardManager,
    TeleoperationManager,
    TerminationManager,
)
from agxcave.agxenvs.relaxation import ResetRelaxationResult
from agxcave.agxenvs.scene.scene_decorator import StepContext
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.utils.cleanup import CleanupStack

from .manager_based_env_cfg import ManagerBasedEnvCfg

if TYPE_CHECKING:
    import agxRender

    from agxcave.agxenvs.managers.observation_manager import GroupObservation

logger = logging.getLogger(__name__)


class ManagerBasedEnv(gym.Env):
    """Single-env wrapper that builds AGX simulation, scene, and managers from config."""

    difficulty: float

    def __init__(
        self,
        cfg: ManagerBasedEnvCfg,
        *,
        agx_args: list[str] | None = None,
        **_: object,
    ) -> None:
        """Initialize from config and AGX arguments, accepting extra Gym registration and legacy keywords."""
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self._pending_gymnasium_seed = cfg.seed

        # Seed the global RNGs before building the scene and managers.
        if cfg.seed is not None:
            ManagerBasedEnv.seed(cfg.seed)

        self._is_closed = True
        """Ensures `close()` is idempotent."""
        # Ensure resources are cleaned up in reverse order on initialization failure.
        with CleanupStack() as cleanup:
            # Use a nested stack for member references, added to the main stack first so that it is released last.
            reference_cleanup = cleanup.enter_context(CleanupStack())

            self._sim_ctx = SimulationContext(cfg.sim, agx_args=agx_args)
            cleanup.callback(self._sim_ctx.close)

            self.scene = InteractiveScene(cfg.scene, sim_ctx=self._sim_ctx)
            reference_cleanup.callback(delattr, self, "scene")
            cleanup.callback(self.scene.close)

            # Initialize buffers before managers so environment state is available to them.
            self._initialize_buffers()
            self._initialize_managers(resource_cleanup=cleanup, reference_cleanup=reference_cleanup)
            self._configure_gym_spaces()
            logger.info("ManagerBasedEnv initialized.")
            # Transfer cleanup callbacks to a new stack so that they don't automatically run at the end of this block.
            # This clean stack is later used to close all reasources.
            self._cleanup = cleanup.pop_all()
            """Call `close` on this to release all reasources and references."""
        self._is_closed = False

    @property
    def viewer(self) -> Viewer | None:
        """Camera controller owned by the scene, if rendering is enabled."""
        return self.scene.viewer

    @property
    def sim(self) -> agxSDK.Simulation:
        """AGX simulation owned by the simulation context."""
        return self._sim_ctx.sim

    @property
    def app(self) -> agxRender.Application:
        """Application owned by the simulation context."""
        # The constructor creates the context so the application is guaranteed to exist.
        return cast("agxRender.Application", self._sim_ctx.app)

    # TODO: Remove always None property.
    @property
    def root(self) -> None:
        """Legacy scene root."""
        return self._sim_ctx.root

    @property
    def physics_dt(self) -> float:
        return self.cfg.sim.dt

    @property
    def step_dt(self) -> float:
        return self.cfg.sim.dt * self.cfg.decimation

    @property
    def device(self) -> torch.device:
        """CPU device used for environment tensors, independently of the policy device."""
        return torch.device("cpu")

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[dict[str, GroupObservation], dict[str, Any]]:
        gymnasium_seed = seed if seed is not None else self._pending_gymnasium_seed
        super().reset(seed=gymnasium_seed)
        self._pending_gymnasium_seed = None
        if seed is not None:
            ManagerBasedEnv.seed(seed)

        self.extras["log"] = {}

        # Curriculum consumes the completed episode before scene state, counters,
        # or manager statistics are cleared, and prepares the next scene reset.
        self.curriculum_manager.compute()

        self.extras.pop("termination_reason", None)

        relaxation_result = self._reset_scene_state()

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
            self.extras["log"].update(manager.reset())

        # Refresh the overlay with any key bindings reported by teleoperation.
        teleopt_info = self.teleoperation_manager.reset()
        self.extras["log"].update(teleopt_info)
        if teleopt_info:
            self.scene.update_overlay(StepContext(info=teleopt_info.get("keybind_info")))

        # Bookkeeping resets above retain the completed episode's counters.
        # Observation history initialization and dt=0 reward/cost evaluation start at step zero.
        self._reset_episode_counters()

        # Fill observation history after other managers and episode counters reset.
        # Read the initialized result without appending the first sample twice.
        self.extras["log"].update(self.observation_manager.reset())
        self.obs_buf = self.observation_manager.observations
        # dt=0.0 indicates "instantaneous" reset for reward/cost evaluation.
        self.reward = self.reward_manager.compute(dt=0.0)
        self.cost_buf = self.cost_manager.compute(dt=0.0)

        info: dict = {"cost": self.cost_buf} if self.cfg.costs is not None else {}
        # Add extras to info for external access
        info["extras"] = self.extras

        self._last_obs = self.obs_buf
        return self.obs_buf, deepcopy(info)

    def step(
        self, action: np.ndarray | torch.Tensor | None
    ) -> tuple[dict[str, GroupObservation] | None, float, bool, bool, dict[str, Any]]:
        # Handle keyboard control if enabled
        info = {}
        action_source = "agent" if action is not None else "none"

        action_override, teleopt_info = self.teleoperation_manager.compute()
        info.update(teleopt_info)
        if action_override is not None:
            action = action_override
            action_source = "teleop"
        terminated = bool(info.get("teleop_terminate_episode", False))
        paused = bool(info.get("teleop_paused", False))
        info["action_source"] = action_source

        if paused or action is None:
            truncated = False
            if paused:
                self.scene.update_overlay(StepContext(info=info.get("keybind_info")))
                self.render()
                # Limit CPU polling while paused, since physics no longer paces the loop.
                # TODO: We shouldn't sleep for a fixed time. We need to account for the time it took to render.
                time.sleep(1 / 60)
                info["action_source"] = "none"
            else:
                did_render = self._advance_physics()
                if did_render:
                    self.scene.update_overlay(StepContext(info=info.get("keybind_info")))
            if terminated:
                self._log_task_termination_flags()
            self._update_episode_info(info, terminated=terminated, truncated=truncated, should_merge_log=False)
            return self._last_obs, 0.0, terminated, truncated, deepcopy(info)

        # Process action if provided, from keyboard or from agent
        self.action_manager.process_action(torch.as_tensor(action).to(self.device))

        # Apply actions, advance physics, and update the overlay on render steps.
        for _ in range(self.cfg.decimation):
            self.action_manager.apply_action()
            did_render = self._advance_physics()
            if did_render:
                self._update_step_overlay(info.get("keybind_info"))

        self._advance_episode_counters()

        # Task termination check
        self.termination_manager.compute()
        terminated |= self.termination_manager.terminated
        truncated = self.termination_manager.time_outs
        if terminated or truncated:
            self._log_task_termination_flags()

        # Score the transition using the command that the policy observed.
        self.reward = self.reward_manager.compute(dt=self.step_dt)
        self.cost_buf = self.cost_manager.compute(dt=self.step_dt)
        if self.cfg.costs is not None:
            info["cost"] = self.cost_buf
        self.command_manager.compute(dt=self.step_dt)

        # The next action should see the updated command in its observation.
        self.obs_buf = self.observation_manager.compute()
        self._last_obs = self.obs_buf

        self._update_step_extras(info, terminated=terminated, truncated=truncated)

        # Snapshot metadata only; observations retain their existing buffer semantics.
        return self.obs_buf, float(self.reward), terminated, truncated, deepcopy(info)

    def render(self) -> None:
        """Draw the current state without advancing physics."""
        self._sim_ctx.render(viewer=self.viewer)

    def close(self) -> None:
        if self._is_closed:
            return
        self._is_closed = True
        self._cleanup.close()

    def get_manager_summaries(self) -> list[str]:
        """Return printable summaries of available managers.

        This returns only plain strings to remain picklable when called via
        subprocess vectors (e.g., SB3's SubprocVecEnv.env_method).
        """
        summaries: list[str] = []
        for manager in (
            self.action_manager,
            self.observation_manager,
            self.reward_manager,
            self.termination_manager,
            self.cost_manager,
            self.event_manager,
            self.command_manager,
            self.curriculum_manager,
            self.teleoperation_manager,
        ):
            summaries.append(str(manager))
        return summaries

    @staticmethod
    def seed(seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        return seed

    def _initialize_buffers(self) -> None:
        """Initialize observation caches, episode counters, and logging state."""
        self.obs_buf: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {}
        self.reward: float = 0.0
        self.cost_buf: float = 0.0
        self._sim_step_count: int = 0  # Lifetime ordinary physics ticks.
        self.step_count: int = 0  # Action-bearing policy steps in the current episode.
        self._last_obs: dict[str, torch.Tensor | dict[str, torch.Tensor]] | None = None  # Cache for idle frames

        # Initialize extras dictionary for logging internal state
        self.extras: dict = {}
        self.total_step_count: int = 0  # Lifetime action-bearing policy steps for curriculum learning.

    def _initialize_managers(self, *, resource_cleanup: CleanupStack, reference_cleanup: CleanupStack) -> None:
        """Construct managers in dependency order and register their cleanup.

        Absent configuration creates empty managers.

        Cleanup runs even when initialization fails partway, in reverse order.
        """
        cfg = self.cfg

        self.command_manager = CommandManager(cfg.commands, self)
        reference_cleanup.callback(delattr, self, "command_manager")
        resource_cleanup.callback(self.command_manager.set_debug_vis, False)
        logger.info(self.command_manager)

        self.action_manager = ActionManager(cfg.actions, self)
        reference_cleanup.callback(delattr, self, "action_manager")
        logger.info(self.action_manager)

        self.reward_manager = RewardManager(cfg.rewards, self)
        reference_cleanup.callback(delattr, self, "reward_manager")
        logger.info(self.reward_manager)

        # Curriculum terms may access reward terms during initialization.
        self.curriculum_manager = CurriculumManager(cfg.curriculums, self)
        reference_cleanup.callback(delattr, self, "curriculum_manager")
        logger.info(self.curriculum_manager)

        # Observation terms may read command, action, and curriculum state during initialization.
        self.observation_manager = ObservationManager(cfg.observations, self)
        reference_cleanup.callback(delattr, self, "observation_manager")
        logger.info(self.observation_manager)

        self.cost_manager = CostManager(cfg.costs, self)
        reference_cleanup.callback(delattr, self, "cost_manager")
        logger.info(self.cost_manager)

        self.event_manager = EventManager(cfg.events, self)
        reference_cleanup.callback(delattr, self, "event_manager")
        logger.info(self.event_manager)

        self.termination_manager = TerminationManager(cfg.terminations, self)
        reference_cleanup.callback(delattr, self, "termination_manager")
        logger.info(self.termination_manager)

        self.teleoperation_manager = TeleoperationManager(cfg.teleoperation, self)
        reference_cleanup.callback(delattr, self, "teleoperation_manager")
        logger.info(self.teleoperation_manager)

    def _configure_gym_spaces(self) -> None:
        self.observation_space = self.observation_manager.space
        self.action_space = self.action_manager.space

    def _reset_scene_state(self) -> ResetRelaxationResult:
        """Prepare scene state for initial observations and manager baselines.

        On successful return, reset events have been applied, scene-owned
        relaxation has completed under its configured policy, and sensor caches
        are invalidated for initial consumers.
        """
        self.scene.reset()
        self.event_manager.apply(mode="reset")
        relaxation_result = self.scene.post_reset_relaxation()
        # Reset setup may have queried sensors before relaxation completed.
        for sensor in self.scene.sensors.values():
            sensor.reset_after_relaxation(relaxation_result.steps)
            if self._sim_ctx.render_interval > 0:
                sensor.prepare_initial_observation(self.render)
        return relaxation_result

    def _reset_episode_counters(self) -> None:
        """Clear episode progress after callbacks consume the completed episode."""
        self.step_count = 0

    def _update_step_overlay(self, keybind_info: Sequence[str] | None) -> None:
        """Update the scene overlay with active manager terms and keybinding info."""

        # Collect only the terms the decorator shows:
        # collecting all terms is costly when they are large, e.g. camera image observations.
        decorator_cfg = self.scene.scene_decorator.cfg
        actions = self.action_manager.get_active_iterable_terms() if decorator_cfg.actions_to_screen else []
        observations = (
            self.observation_manager.get_active_iterable_terms() if decorator_cfg.observations_to_screen else []
        )
        rewards = self.reward_manager.get_active_iterable_terms() if decorator_cfg.rewards_to_screen else []

        self.scene.update_overlay(
            StepContext(
                actions=actions,
                observations=observations,
                rewards=rewards,
                info=keybind_info,
            )
        )

    def _advance_physics(self) -> bool:
        """Advance one physics step and update sensors, optionally rendering.

        Returns whether rendering was requested for this step."""
        self._sim_step_count += 1
        should_render = self.cfg.sim.render_interval > 0 and (self._sim_step_count % self.cfg.sim.render_interval) == 0
        self._sim_ctx.step(render=should_render, viewer=self.viewer)
        for sensor in self.scene.sensors.values():
            sensor.update(self._sim_ctx.dt)
        return should_render

    def _advance_episode_counters(self) -> None:
        """Count a completed action step before post-step manager evaluation."""
        self.step_count += 1
        self.total_step_count += 1

    def _log_task_termination_flags(self) -> None:
        """Record the latest task flags in the episode metadata and log."""
        metrics = self.termination_manager.get_step_metrics()
        self.extras.update(metrics)
        if "log" in self.extras:
            self.extras["log"].update(metrics)

    def _update_step_extras(self, info: dict[str, Any], *, terminated: bool, truncated: bool) -> None:
        """Publish reward, curriculum, and episode metadata for an action step."""
        # Managers own metric names and units; the environment chooses when to log them.
        self.extras.update(self.reward_manager.get_step_metrics())
        self.extras.update(self.curriculum_manager.get_step_metrics())
        self._update_episode_info(info, terminated=terminated, truncated=truncated)

    def _update_episode_info(
        self, info: dict[str, Any], *, terminated: bool, truncated: bool, should_merge_log: bool = True
    ) -> None:
        """Publish current episode metadata and merge retained logs when requested."""
        self.extras["episode_length"] = self.step_count
        self.extras["sim_step_count"] = self._sim_step_count
        self.extras["total_step_count"] = self.total_step_count
        self.extras["terminated"] = terminated
        self.extras["truncated"] = truncated

        teleop_terminated = int(bool(info.get("teleop_terminate_episode", False)))
        key = "Episode_Termination/teleoperation"
        self.extras[key] = teleop_terminated
        if "log" in self.extras:
            log = self.extras["log"]
            # Paused and idle calls only update the log when the operator ends the episode.
            if should_merge_log or teleop_terminated:
                log[key] = teleop_terminated
            if should_merge_log:
                self.extras.update(log)

        info["extras"] = self.extras
