import os
from typing import cast

import gymnasium as gym
import pytest

from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg

if "AGX_DIR" not in os.environ:
    pytest.skip("Source the AGX Dynamics environment before running this test.", allow_module_level=True)

from agxPythonModules.utils.environment import simulation

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxtasks.excavator.bucket_filling.config.bucket_filling_cfg import BucketFillingEnvCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxtasks.registry import agxcave_task_id


def test_debug_logging_replaces_debug_body_on_each_reset(tmp_path):
    env_cfg = cast(
        BucketFillingEnvCfg,
        parse_env_cfg(agxcave_task_id("BucketFilling", version=0), headless=True, render_interval=0),
    )
    heightfield = cast(HeightfieldGeneratorCfg, env_cfg.scene.terrain.heightfield)
    heightfield.recipe.set_parameter("folder", str(tmp_path / "terrain"))
    assert env_cfg.events.randomize_attachment is not None
    env_cfg.events.randomize_attachment.params["debug_logging"] = True
    with CleanupStack() as cleanup:
        env = cast(ManagerBasedEnv, gym.make(agxcave_task_id("BucketFilling", version=0), cfg=env_cfg).unwrapped)
        cleanup.callback(env.close)
        env.reset()
        num_bodies = len(simulation().getRigidBodies())

        env.reset()

        # The debug body from the previous reset is removed before a new one is added.
        assert len(simulation().getRigidBodies()) == num_bodies
