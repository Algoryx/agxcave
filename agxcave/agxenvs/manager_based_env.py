# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from typing import Optional
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.scene import InteractiveScene
from agxcave.agxenvs.managers import (
    ActionManager, ObservationManager, RewardManager,
    CostManager, CommandManager, TerminationManager, EventManager
)
from agxcave.agxenvs.ui import KeyboardControl
from .manger_based_env_cfg import ManagerBasedEnvCfg


class ManagerBasedEnv(gym.Env):
    """Single‐env wrapper that builds AGX simulation, scene, and managers from config."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self,
                 cfg: ManagerBasedEnvCfg,
                 render_mode: Optional[str] = None,
                 **kwargs):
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
        self._sim_ctx = SimulationContext(cfg.sim, render_mode=render_mode)
        self._sim_ctx.reset()
        self.sim   = self._sim_ctx.sim        # agxSDK.Simulation instance
        self.app   = self._sim_ctx.app        # agxOSG.ExampleApplication or None
        self.root  = self._sim_ctx.root
        # Build the scene under that same sim & app
        self.scene = InteractiveScene(cfg.scene, sim=self.sim, app=self.app, root= self.root)
        # ────────────────────────────────────────────────────────────────────
        # 1) Instantiate all managers (most are optional)
        # ────────────────────────────────────────────────────────────────────
        self.command_manager     = CommandManager(cfg.commands,     self) 
        print("[INFO] Command Manager: ", self.command_manager)
        self.action_manager      = ActionManager(cfg.actions,       self)
        print("[INFO] Action Manager: ", self.action_manager)
        self.observation_manager = ObservationManager(cfg.observations, self)
        print("[INFO] Observation Manager:", self.observation_manager)
        self.reward_manager      = RewardManager(cfg.rewards,       self)
        print("[INFO] Reward Manager:", self.reward_manager)
        if cfg.costs is not None:
            self.cost_manager        = CostManager(cfg.costs,           self)
            print("[INFO] Cost Manager:", self.cost_manager)
        else:
            self.cost_manager        = None
        if cfg.events is not None:
            self.event_manager       = EventManager(cfg.events,         self)
            print("[INFO] Event Manager:", self.event_manager)
        else:
            self.event_manager       = None
        if cfg.terminations is not None:    
            self.termination_manager = TerminationManager(cfg.terminations, self)
            print("[INFO] Termination Manager:", self.termination_manager)
        else:
            self.termination_manager = None # type: ignore

        # Initialize keyboard control if teleoperation is enabled
        if cfg.teleoperation is not None:
            self.teleop = KeyboardControl(cfg.teleoperation.keyboard_control)
            print("\nKeyboard Control Configuration:")
            print(self.teleop)
        else:
            self.teleop = None

        # ────────────────────────────────────────────────────────────────────
        # 2) Internal buffers & counters
        # ────────────────────────────────────────────────────────────────────

        self.obs_buf         = {}
        self.reward          = 0.0
        self.cost_buf        = {}
        self._sim_step_count = 0
        self.step_count      = 0
        self._closed         = False
        self._last_obs       = None  # Cache for idle frames
        # ────────────────────────────────────────────────────────────────────
        # 3) Build Gym-compatible spaces
        # ────────────────────────────────────────────────────────────────────

        self._configure_gym_spaces()
        print("[INFO] ManagerBasedEnv initialized.")

    # ────────────────────────────────────────────────────────────────────────────
    #  Required Gym API
    # ────────────────────────────────────────────────────────────────────────────
    def reset(self, *, seed: Optional[int] = None, options=None):
        # 1) Seed the RNG if provided
        if seed is not None:
            ManagerBasedEnv.seed(seed)

        # 2) Reset the scene assets to their initial transforms
        self._sim_ctx.reset()

        # 3) Reset the AGX simulation itself: destroy all AGX bodies, constraints, etc., then re-init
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
        if self.teleop:
            self.teleop.reset()

        # 5) Compute initial observation and reward/cost (dt=0.0 indicates "instantaneous" reset)
        self.obs_buf = self.observation_manager.compute()
        if self.reward_manager:
            self.reward = self.reward_manager.compute(dt=0.0)
        if self.cost_manager:
            self.cost_buf = self.cost_manager.compute(dt=0.0)

        info = {"cost": self.cost_buf} if self.cost_manager else {}
        self.step_count = 0
        self._last_obs = self.obs_buf
        return self.obs_buf, info

    def step(self, action: np.ndarray | torch.Tensor | None):
        # Handle keyboard control if enabled
        if self.teleop is not None:
            # Check for Ctrl+C
            if self.teleop.should_close():
                print("Closing application...")
                self.close()
                raise SystemExit(0)

            # Get keyboard action
            kb_action = self.teleop.get_action()
            human_on = bool(np.any(kb_action))

            # Use keyboard action if any key is pressed
            if human_on:
                action = torch.as_tensor(kb_action, device=self.device, dtype=torch.float32)
                info = {"keyboard_override": 1, "keyboard_action": kb_action}
            else:
                info = {"keyboard_override": 0}
        else:
            info = {}

        # If no action is provided, we don't need to compute observations, rewards, costs, events
        if action is None:
            # Advance one physics step of the simulation
            self._sim_ctx.step(render=True)
            return self._last_obs, 0.0, False, False, info

        # Process action if provided, from keyboard or from agent
        self.action_manager.process_action(torch.as_tensor(action).to(self.device))

        # "Inner physics loop" = apply + possibly draw + step + scene.update
        for _ in range(self.cfg.decimation):
            self._sim_step_count += 1
            if self.action_manager:
                self.action_manager.apply_action()

            # Decide whether to render this step
            do_render = True
            if (self._sim_step_count % self.cfg.sim.render_interval) == 0 \
               and (self.cfg.sim.render_mode is not None):
                do_render = True
                
            # Advance one physics step (with optional OSG draw)
            self._sim_ctx.step(render=do_render)
        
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

        self._last_obs = self.obs_buf
        self.step_count += 1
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
                "action_manager", "observation_manager", "reward_manager",
                "cost_manager", "command_manager", "event_manager", "termination_manager",
                "scene", "teleop"
            ):
                if hasattr(self, attr):
                    delattr(self, attr)

        # Clear any AGX callbacks (forces, sensors, etc.)
        self._closed = True

    # ────────────────────────────────────────────────────────────────────────────
    #  Internal – Build Gym spaces from managers
    # ────────────────────────────────────────────────────────────────────────────
    def _configure_gym_spaces(self):
        assert hasattr(self.observation_manager, "space"), \
            "ObservationManager must expose .space"
        self.observation_space = self.observation_manager.space

        assert hasattr(self.action_manager, "space"), \
                "ActionManager must expose .space"
        self.action_space = self.action_manager.space