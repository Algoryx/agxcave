from types import SimpleNamespace
from typing import cast

import agx
import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    HINGE_KOMATSU_EXCAVATOR_CFG,
    KOMATSU_EXCAVATOR_CFG,
)
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.observations import robot_pitch_from_ypr, robot_yaw_from_ypr, robot_ypr
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.sensors import IdealIMU, IdealIMUCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxtasks import get_registered_task_ids
from agxcave.agxtasks.excavator.mdp.observations import ee_lin_pos_c, ee_lin_vel_c
from agxcave.agxtasks.excavator.mdp.rewards import chassis_stability_penalty
from agxcave.agxtasks.excavator.mdp.terminations import base_motion_termination


@pytest.mark.parametrize(
    "task_id",
    sorted(
        task_id
        for task_id in get_registered_task_ids()
        if any(name in task_id for name in ("Trenching", "Rock-Capturing", "Excavator-Reach", "Forwarder"))
    ),
)
def test_robot_task_configures_scene_imu(task_id):
    cfg = parse_env_cfg(task_id, headless=True, render_interval=0)
    imu_cfg = vars(cfg.scene)["imu"]
    robot_cfg = vars(cfg.scene)["robot"]
    assert isinstance(imu_cfg, IdealIMUCfg)
    if "Forwarder" in task_id:
        assert imu_cfg.attachment_frame_name == "front_frame_observer"
        assert imu_cfg.euler_angle_adjustment == pytest.approx((0, 0, -torch.pi / 2))
    else:
        assert imu_cfg.attachment_frame_name == robot_cfg.plx_cfg.get_full_name("Body.B1_ObserverBase")


@pytest.mark.parametrize(
    "robot_cfg",
    [KOMATSU_EXCAVATOR_CFG, HINGE_KOMATSU_EXCAVATOR_CFG, KOMATSU_FORWARDER_CFG],
    ids=["prismatic_excavator", "hinge_excavator", "forwarder"],
)
def test_imu_terms_select_scene_sensor(simulation):
    body = agx.RigidBody()
    body.setVelocity(agx.Vec3(0.5, 0.0, 0.0))
    simulation.add(body)
    frame = agx.ObserverFrame("measurement_frame", body, agx.AffineMatrix4x4())
    simulation.add(frame)
    imu = IdealIMU(IdealIMUCfg(attachment_frame_name="measurement_frame", euler_angle_adjustment=(0.3, 0.2, 0.1)))
    env = cast(
        ManagerBasedEnv,
        SimpleNamespace(scene=SimpleNamespace(assets={}, sensors={"cabin_imu": imu}), device="cpu", extras={}),
    )
    selection = SceneEntityCfg("cabin_imu")
    selection.resolve(env.scene)
    try:
        torch.testing.assert_close(robot_ypr(env, selection), torch.tensor([[0.3, 0.2, 0.1]]))
        torch.testing.assert_close(robot_pitch_from_ypr(env, selection), torch.tensor([[0.2]]))
        torch.testing.assert_close(robot_yaw_from_ypr(env, selection), torch.tensor([[0.3]]))
        assert chassis_stability_penalty(env, selection).item() > 0.0
        assert base_motion_termination(env, selection).item()
        assert env.extras["termination_reason"] == "fail"
    finally:
        imu.close()
