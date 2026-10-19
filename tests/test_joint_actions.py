from types import SimpleNamespace
from typing import cast

import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_5_SCHUNK_EGPC_FINGER2_VEL_CTRL_CFG
from agxcave.agxenvs.mdp.actions.actions_cfg import JointVelocityActionCfg
from agxcave.agxenvs.mdp.actions.joint_actions import JointVelocityAction
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class _SceneCfg(InteractiveSceneCfg):
    robot: AssetBaseCfg = GOFA_5_SCHUNK_EGPC_FINGER2_VEL_CTRL_CFG


@pytest.mark.parametrize(
    ("raw", "affine_scale", "control_sign", "processed", "limited", "native"),
    [
        (0.0, 2.0, -1.0, 0.25, 0.25, -0.125),
        (-0.5, -2.0, 1.0, -0.75, -0.75, 0.375),
        (2.0, 2.0, 1.0, 1.0, 0.8, 0.4),
        (-2.0, -2.0, -1.0, -1.0, -0.8, -0.4),
    ],
)
def test_joint_velocity_action_converts_processed_command_to_native_velocity(
    sim_ctx, monkeypatch, raw, affine_scale, control_sign, processed, limited, native
):
    scene = InteractiveScene(cfg=_SceneCfg(), sim_ctx=sim_ctx)
    try:
        scene.reset()
        env = cast(ManagerBasedEnv, SimpleNamespace(scene=scene))
        action = JointVelocityAction(
            JointVelocityActionCfg(
                asset_name="robot",
                joint_names=("joint_1",),
                scale=2.0,
                offset=0.25,
                clip={"joint_1": (-1.0, 1.0)},
            ),
            env,
        )
        robot = cast(Articulation, scene.assets["robot"])
        interface = robot.joint_interface
        joint = interface.joints["joint_1"]
        controller = interface.controllers["joint_1"]
        monkeypatch.setattr(joint.affine, "scale", affine_scale)
        monkeypatch.setattr(joint.affine, "offset", 1.25)
        monkeypatch.setattr(joint, "control_sign", control_sign)
        monkeypatch.setattr(controller.cfg, "velocity_limit", 0.8)

        action.process_actions(torch.tensor([raw], device=action.device))
        action.apply_actions()

        assert action.raw_actions.tolist() == pytest.approx([raw])
        assert action.processed_actions.tolist() == pytest.approx([processed])
        assert controller.target.velocity == pytest.approx(processed)
        assert controller.compute() == pytest.approx(native)
        assert controller.target.velocity == pytest.approx(limited)
    finally:
        scene.close()
