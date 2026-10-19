"""
INTERNAL DEBUG SCRIPT.

Start a Panda scene and instantiate the task-space action term so its internal
state can be inspected while the implementation is still incomplete.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import cast

import agxSDK
import torch
from agxPythonModules.utils.environment import application, init_app, simulation

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePositionActionCfg
from agxcave.agxenvs.mdp.actions.ik_methods_cfg import PositionIKMethodCfg
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpacePositionAction
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.utils.configclass import configclass


logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


@dataclass
class _DebugEnv:
    scene: InteractiveScene
    device: str = "cpu"


class _DebugTaskSpacePositionAction(TaskSpacePositionAction):
    def apply_actions(self) -> None:
        super().apply_actions()


class _TargetSequenceController(agxSDK.StepEventListener):
    def __init__(
        self,
        scene: InteractiveScene,
        chain,
        action: _DebugTaskSpacePositionAction,
        targets: list[tuple[str, list[float]]],
        steps_per_target: int = 50,
    ) -> None:
        super().__init__(agxSDK.StepEventListener.POST_STEP)
        simulation().add(self)
        self._scene = scene
        self._chain = chain
        self._action = action
        self._targets = targets
        self._steps_per_target = steps_per_target
        self._target_idx = 0
        self._step_idx = 0
        self._started = False

    def post(self, time: float) -> None:
        if self._target_idx >= len(self._targets):
            simulation().remove(self)
            application().stop()
            return

        if not self._started:
            self._start_target()
            self._started = True

        self._action.apply_actions()
        self._step_idx += 1

        if self._step_idx >= self._steps_per_target:
            self._finish_target()
            self._target_idx += 1
            self._step_idx = 0
            if self._target_idx < len(self._targets):
                self._start_target()

    def _start_target(self) -> None:
        label, target = self._targets[self._target_idx]
        self._scene.reset()
        q_start = self._action._get_current_q()
        _, pos_b_start = self._chain.compute_FK_b(q_start)
        sample = torch.tensor(target, device=self._action.device)
        self._action.process_actions(sample)
        print(f"Target {label}: {target}")
        print("  Start EE pos b:", pos_b_start)
        print("  Raw action:", self._action.raw_actions.tolist())
        print("  Processed action:", self._action.processed_actions.tolist())

    def _finish_target(self) -> None:
        q_final = self._action._get_current_q()
        rot_b_final, pos_b_final = self._chain.compute_FK_b(q_final)
        print("  Final EE rot b:", rot_b_final)
        print("  Final EE pos b:", pos_b_final)


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot: AssetBaseCfg = FRANKA_PANDA_CFG


def build_scene() -> None:
    sim_ctx = SimulationContext.create_from_agx_env(simulation(), application())
    scene = InteractiveScene(SceneCfg(), sim_ctx=sim_ctx)
    scene.reset()

    env = _DebugEnv(scene=scene)
    cfg = TaskSpacePositionActionCfg(
        asset_name="robot",
        chain_name="arm",
        scale=1.0,
        use_relative_targets=True,
        method=PositionIKMethodCfg(),
    )
    action = _DebugTaskSpacePositionAction(cfg, cast(ManagerBasedEnv, env))
    robot: Articulation = cast(Articulation, scene.assets["robot"])
    chain = robot.kinematic_chains["arm"]

    q_current = action._get_current_q()
    rot_b_current, pos_b_current = chain.compute_FK_b(q_current)

    targets = [
        ("hold", [0.0, 0.0, 0.0]),
        ("x+", [0.02, 0.0, 0.0]),
        ("z+", [0.0, 0.0, 0.02]),
        ("x-z+", [0.02, 0.0, -0.02]),
    ]

    print("Action term:", type(action).__name__)
    print("Action dim:", action.action_dim)
    print("Current EE rot b:", rot_b_current)
    print("Current EE pos b:", pos_b_current)
    print("Joint names:", tuple(action.joint_names))
    print("Num articulation joints:", len(action.joint_names))
    print("Chain joints:", [joint.getName() for joint in chain.joints])
    print("Num chain joints:", len(chain.joints))
    _TargetSequenceController(scene, chain, action, targets)


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
