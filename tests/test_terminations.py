from __future__ import annotations

from types import SimpleNamespace

import agx
import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.terminations import base_height


def test_base_height_uses_ground_height_when_scanner_is_out_of_bounds():
    robot = Articulation.__new__(Articulation)
    robot.ref_body = agx.RigidBody()
    robot.ref_body.setPosition(agx.Vec3(0.0, 0.0, 0.5))
    scanner = SimpleNamespace(get_height_from_point=lambda _point: float("nan"))
    env = SimpleNamespace(
        scene=SimpleNamespace(articulations={"robot": robot}, sensors={"terrain": scanner}),
        device=torch.device("cpu"),
        extras={},
    )

    terminated = base_height(
        env,
        robot_cfg=SceneEntityCfg(name="robot"),
        height_scanner_cfg=SceneEntityCfg(name="terrain"),
        ground_height=0.0,
        limit=0.6,
    )

    assert terminated.item()
    assert env.extras["termination_reason"] == "fallen"
