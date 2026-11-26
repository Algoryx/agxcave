"""Every excavator task inherits the shared worksite appearance without a viewer."""

import math
from pathlib import Path
from typing import cast

import gymnasium as gym
import pytest

import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxtasks.excavator.scene_cfg import ExcavatorSceneCfg
from agxcave.agxenvs.terrains import DeformableTerrainCfg, HeightfieldGeneratorCfg
from agxcave.agxenvs.scene import SkyBoxCfg
from agxcave.agxtasks.excavator.reaching.config.reaching_cfg import SceneCfg as ReachingSceneCfg
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import SceneCfg as RockSceneCfg
from agxcave.agxtasks.excavator.trenching.config.trenching_cfg import SceneCfg as TrenchingSceneCfg
from agxcave.agxtasks.excavator.trenching.config.trenching_basic_flat_cfg import SceneCfg as FlatSceneCfg


EXCAVATOR_TASKS = sorted(
    task_id
    for task_id, spec in gym.registry.items()
    if str(spec.kwargs.get("env_cfg_entry_point", "")).startswith("agxcave.agxtasks.excavator.")
)


@pytest.mark.parametrize("task_id", EXCAVATOR_TASKS)
def test_excavator_tasks_inherit_shared_worksite_appearance(task_id):
    cfg = parse_env_cfg(task_id, headless=True, render_interval=0)
    assert isinstance(cfg.scene, ExcavatorSceneCfg)
    assert cfg.scene.scene_decorator.to_dict() == ExcavatorSceneCfg().scene_decorator.to_dict()
    scene = cast(RockSceneCfg | TrenchingSceneCfg | ReachingSceneCfg | FlatSceneCfg, cfg.scene)
    assert type(scene.terrain) is DeformableTerrainCfg
    assert scene.terrain.terrain_material == "sand_1"
    assert scene.terrain.visual_material is not None, "Excavator terrain must have a visual material"
    assert Path(scene.terrain.visual_material).name == "sandy_gravel_02_1k.zip"
    assert scene.terrain.visual_texture_scale == (8.0, 8.0)
    assert scene.terrain.shader_diffuse_color == (1.0, 1.0, 1.0)
    assert cast(HeightfieldGeneratorCfg, scene.terrain.heightfield).recipe.set_parameter("height_scale", 0.4) == 1
    assert Path(scene.terrain.visual_material).is_file()
    skybox_path = Path(cast(SkyBoxCfg, cfg.scene.scene_decorator.sky_box).image_name)
    assert skybox_path.is_file()
    assert "agxtasks/excavator/environment_maps" in skybox_path.as_posix()
    with skybox_path.open("rb") as image:
        assert image.read(10) == b"#?RADIANCE"


def test_shared_appearance_does_not_change_task_cameras_or_terrain_physics():
    rock = parse_env_cfg("agxcave/Rock-Capturing-v0", headless=True, render_interval=0)
    trench = parse_env_cfg("agxcave/Trenching-v0", headless=True, render_interval=0)
    rock_scene = cast(RockSceneCfg, rock.scene)
    trench_scene = cast(TrenchingSceneCfg, trench.scene)
    for scene in (rock_scene, trench_scene):
        assert scene.viewer is not None, "Excavator tasks must configure a camera"
        assert scene.viewer.eye == (16, 3, 5)
        assert scene.viewer.center == (1, 3, 2)
        assert scene.terrain.terrain_material == "sand_1"
    assert (rock_scene.terrain.num_elements_x, rock_scene.terrain.element_size) == (300, 0.1)
    assert (trench_scene.terrain.num_elements_x, trench_scene.terrain.element_size) == (150, 0.2)
    assert rock_scene.terrain.regenerate_each_episode is False
    assert trench_scene.terrain.regenerate_each_episode is True


def test_shared_appearance_is_copied_for_each_task_configuration():
    first = parse_env_cfg("agxcave/Rock-Capturing-v0", headless=True, render_interval=0)
    first.scene.scene_decorator.sun_intensity = 99.0
    cast(RockSceneCfg, first.scene).terrain.shader_diffuse_color = (1.0, 0.0, 0.0)
    second = parse_env_cfg("agxcave/Trenching-v0", headless=True, render_interval=0)
    assert second.scene.scene_decorator.sun_intensity == ExcavatorSceneCfg().scene_decorator.sun_intensity
    assert cast(TrenchingSceneCfg, second.scene).terrain.shader_diffuse_color == (1.0, 1.0, 1.0)


def test_excavator_sun_matches_brightest_region_of_environment_map():
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    cfg = parse_env_cfg("agxcave/Rock-Capturing-v0", headless=True, render_interval=0)
    image = cv2.imread(cast(SkyBoxCfg, cfg.scene.scene_decorator.sky_box).image_name, cv2.IMREAD_UNCHANGED)
    assert image is not None
    luminance = image[:, :, 2] * 0.2126 + image[:, :, 1] * 0.7152 + image[:, :, 0] * 0.0722
    height, width = luminance.shape
    sun_y, sun_x = np.where(luminance > luminance.max() * 0.5)
    weights = luminance[sun_y, sun_x]
    center_x = np.average(sun_x, weights=weights)
    center_y = np.average(sun_y, weights=weights)

    x, y, z = cfg.scene.scene_decorator.sun_direction
    assert math.sqrt(x * x + y * y + z * z) == pytest.approx(1.0, abs=1e-6)
    # Invert agxRender's static sky lookup, accounting for the AGX Z-up axes.
    u = (1.0 - math.atan2(y, x) / math.pi) * 0.5
    v = (1.0 - z) * 0.5
    assert u * width - 0.5 == pytest.approx(center_x, abs=1.0)
    assert v * height - 0.5 == pytest.approx(center_y, abs=1.0)
