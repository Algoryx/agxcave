"""Adapt pretrained H1 locomotion to regenerated deformable terrain."""

from copy import deepcopy
from typing import Any, override

from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_DEFORMABLE_CFG
from agxcave.agxenvs.managers import CurriculumTermCfg, EventTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.terrains import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import (
    AndSetDifficulty,
    CombinedHeightfieldRecipeCfg,
    AndFlatInCenterCfg,
)
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.locomotion.mdp.commands.velocity_command_cfg import UniformVelocityCommandCfg
from agxcave.agxtasks.locomotion.mdp.curriculums import WalkingCurriculum
from agxcave.agxtasks.locomotion.mdp.events import reset_h1_on_terrain
from agxcave.agxtasks.locomotion.mdp.terrain_curriculum import TerrainDifficultyCurriculum

from . import base_locomotion_cfg as shared

_DEFORMABLE_MODEL_NAME = UNITREE_H1_DEFORMABLE_CFG.plx_cfg.get_full_model_name()
_DEFORMABLE_ROOT = UNITREE_H1_DEFORMABLE_CFG.plx_cfg.get_full_name(UNITREE_H1_DEFORMABLE_CFG.reference_body_name)
_LEGACY_DEFORMER_CLASS = "agxcave.agxenvs.assets.unitree_h1.unitree_h1_deformers:UnitreeH1FootDeformers"


@configclass
class DeformableSceneCfg(shared.H1SceneCfg):
    """Declare terrain before the robot so native tool initialization can find it."""

    terrain: DeformableTerrainCfg = DeformableTerrainCfg(
        name="UnitreeH1.DeformableTerrain",
        terrain_material="sand_1",
        num_elements_x=751,
        num_elements_y=751,
        element_size=0.08,
        soil_particle_size_scaling=1.0,
        initial_compaction=0.85,
        initial_compaction_depth=0.10,
        max_depth=1.0,
        seed=None,
        heightfield=HeightfieldGeneratorCfg(
            flat_patch=AndFlatInCenterCfg(width=0.8, transition_width=0.25, randomize_orientation=False),
            recipe=CombinedHeightfieldRecipeCfg(
                children=[
                    [
                        (
                            "Octaves",
                            {
                                "num_octaves": 3,
                                "start": 2.0,
                                "persistence": 0.6,
                                "amplitude_start": 0.03,
                                "random_amp": 0.0,
                                "random_sign": False,
                            },
                        ),
                        ("WeightedSum", {}),
                    ],
                    AndSetDifficulty(difficulty=0.0),
                ]
            ),
        ),
        regenerate_each_episode=True,
        render_compaction=True,
    )
    robot = UNITREE_H1_DEFORMABLE_CFG
    viewer = shared.H1_VIEWER_CFG.replace(origin_name=_DEFORMABLE_ROOT)
    terrain_height_scanner = shared.H1_HEIGHT_SCANNER_CFG.replace(
        height_field_geometry_name="UnitreeH1.DeformableTerrain",
        origin_name=_DEFORMABLE_ROOT,
        update_terrain_heights_every="step",
        height_read_mode="live",
    )
    contact_sensor = shared.H1_CONTACT_SENSOR_CFG.replace(model_name=_DEFORMABLE_MODEL_NAME)


@configclass
class DeformableCommandsCfg(shared.CommandsCfg):
    """Start with the full command envelope already learned on rigid ground."""

    base_velocity = shared.CommandsCfg().base_velocity.replace(
        curriculum=False,
        ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(-1.0, 2.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0)),
    )


@configclass
class DeformableCurriculumCfg(shared.CurriculumCfg):
    # Keep the gait clock used by the shared observation and reward functions.
    vel_prog = CurriculumTermCfg(func=WalkingCurriculum, params={"initial_cycle_time": 0.54872})
    terrain_prog = CurriculumTermCfg(
        func=TerrainDifficultyCurriculum,
        params={
            "enabled": True,
            "initial_difficulty": 0.0,
            "max_difficulty": 5.0,
            "difficulty_step": 0.5,
            "min_episode_steps": 2000,
            "window_size": 5,
            "promote_success_rate": 0.8,
            "demote_success_rate": 0.2,
            "tracking_thresholds": {
                "tracking_lin_vel_x": 0.8,
                "tracking_lin_vel_y": 0.7,
                "tracking_ang_vel": 0.4,
            },
        },
    )


@configclass
class DeformableEventsCfg:
    place_on_terrain = EventTermCfg(
        func=reset_h1_on_terrain,
        mode="reset",
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "height_scanner_cfg": SceneEntityCfg("terrain_height_scanner"),
            "clearance": 0.005,
        },
    )


@configclass
class DeformableLocomotionEnvCfg(shared.H1LocomotionEnvCfg):
    """Shared policy contract with task-specific soil, reset and curricula."""

    scene: DeformableSceneCfg = DeformableSceneCfg()
    commands: DeformableCommandsCfg = DeformableCommandsCfg()
    curriculums: DeformableCurriculumCfg = DeformableCurriculumCfg()
    events: DeformableEventsCfg = DeformableEventsCfg()

    @override
    def from_dict(self, data: dict[str, Any]) -> None:
        """Upgrade saved H1 configs that used the temporary Python foot deformers."""
        scene = data.get("scene") or {}
        robot = scene.get("robot") or {}
        if robot.get("class_type") == _LEGACY_DEFORMER_CLASS:
            data = deepcopy(data)
            data.pop("foot_deformer_backend", None)
            scene = data["scene"]
            robot = scene["robot"]
            for key in (
                "class_type",
                "foot_x_range",
                "foot_half_width",
                "cutting_edge_z",
                "top_edge_z",
                "debug_render_deformers",
            ):
                robot.pop(key, None)
            plx = robot.get("plx_cfg", {})
            plx.pop("model_name", None)
            plx.pop("model_path", None)
            for name in ("viewer", "terrain_height_scanner"):
                attached = scene.get(name)
                target = attached.get("origin_name") if attached else None
                if isinstance(target, str) and target.startswith(f"{shared.UNITREE_H1_MODEL_NAME}."):
                    attached["origin_name"] = _DEFORMABLE_MODEL_NAME + target.removeprefix(shared.UNITREE_H1_MODEL_NAME)
            contact_sensor = scene.get("contact_sensor")
            if contact_sensor and contact_sensor.get("model_name") == shared.UNITREE_H1_MODEL_NAME:
                contact_sensor["model_name"] = _DEFORMABLE_MODEL_NAME
        super().from_dict(data)

    def play_mode(self) -> None:
        """Use fine terrain and fixed roughness for checkpoint playback."""
        super().play_mode()

        terrain = self.scene.terrain
        terrain.num_elements_x = terrain.num_elements_y = 801
        terrain.element_size = 0.02
        terrain.soil_particle_size_scaling = 0.5
        terrain.terrain_material = "sand_1"
        terrain.initial_compaction = 0.85
        terrain.initial_compaction_depth = 0.10
        terrain.max_depth = 1.0
        terrain.regenerate_each_episode = True
        terrain.render_compaction = True
        if isinstance(terrain.heightfield, HeightfieldGeneratorCfg):
            terrain.heightfield.flat_patch = AndFlatInCenterCfg(
                width=0.8, transition_width=0.25, randomize_orientation=False
            )

        if self.scene.viewer is not None:
            self.scene.viewer.camera_mode = "orbit"
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.curriculums.terrain_prog.params.update(enabled=False, initial_difficulty=5.0, max_difficulty=5.0)
        self.terminations.max_steps.params["limit"] = 2000
