"""Check rock reset placement against the task's actual scaled mesh."""

from types import SimpleNamespace

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.assets import MeshRigidBody
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.events import reset_asset_state_uniform
from agxcave.agxenvs.utils.agx_math import quat_from
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import RockCapturingEnvCfg
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_easy_cfg import (
    RockCapturingEasy2EnvCfg,
    RockCapturingEasyEnvCfg,
)
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_vision_cfg import RockCapturingVisionEnvCfg


@pytest.mark.parametrize(
    "cfg_type",
    [RockCapturingEnvCfg, RockCapturingEasyEnvCfg, RockCapturingEasy2EnvCfg, RockCapturingVisionEnvCfg],
)
@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.3, -0.4, 1.2)])
def test_rock_reset_places_center_of_mass(application, cfg_type, angles):
    cfg = cfg_type()
    with CleanupStack() as cleanup:
        stone = MeshRigidBody(cfg.scene.stone)
        cleanup.callback(stone.close)
        env = SimpleNamespace(scene=SimpleNamespace(assets={"stone": stone}))
        event = cfg.events.reset_stone
        params = event.params | {
            "orientation_range": {axis: (angle, angle) for axis, angle in zip(("roll", "pitch", "yaw"), angles)}
        }
        rotation = quat_from(*angles)

        # Repeat after moving the body to catch offsets accumulated across resets.
        for position in [(2.0, -1.0, 3.0), (-4.0, 5.0, 2.0)]:
            stone.set_root_pose(position, (0.0, 0.0, 0.0, 1.0))
            stone.set_root_velocity((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
            event.func(env, **params)

            # No physics step: the reset itself must place the center of mass.
            assert tuple(stone.body.getCmPosition()) == pytest.approx((0.1, 4.0, 0.5))
            assert tuple(stone.body.getPosition()) != pytest.approx((0.1, 4.0, 0.5))
            actual_rotation = stone.body.getRotation()
            assert (
                actual_rotation.x(),
                actual_rotation.y(),
                actual_rotation.z(),
                actual_rotation.w(),
            ) == pytest.approx((rotation.x(), rotation.y(), rotation.z(), rotation.w()))
            assert tuple(stone.body.getVelocity()) == pytest.approx((0.0, 0.0, 0.0))
            assert tuple(stone.body.getAngularVelocity()) == pytest.approx((0.0, 0.0, 0.0))


def test_rock_root_reset_defaults_to_body_frame(application):
    with CleanupStack() as cleanup:
        stone = MeshRigidBody(RockCapturingEnvCfg().scene.stone)
        cleanup.callback(stone.close)
        env = SimpleNamespace(scene=SimpleNamespace(assets={"stone": stone}))
        reset_asset_state_uniform(
            env,
            SceneEntityCfg("stone"),
            position_range={"x": (0.1, 0.1), "y": (4.0, 4.0), "z": (0.5, 0.5)},
        )
        assert tuple(stone.body.getPosition()) == pytest.approx((0.1, 4.0, 0.5))
        assert tuple(stone.body.getCmPosition()) != pytest.approx((0.1, 4.0, 0.5))


def test_center_of_mass_reset_requires_rigid_body():
    env = SimpleNamespace(scene=SimpleNamespace(assets={"unsupported": object()}))
    with pytest.raises(TypeError, match="must be a RigidBody"):
        reset_asset_state_uniform(env, SceneEntityCfg("unsupported"), position_is_center_of_mass=True)
