"""H1 locomotion on rigid terrain, specializing the shared locomotion config."""

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_CFG
from agxcave.agxenvs.scene.materials.contact_material_cfg import FrictionModelCfg
from agxcave.agxenvs.terrains.terrain_model_cfg import RigidTerrainCfg
from agxcave.agxenvs.utils.configclass import configclass

from .base_locomotion_cfg import (
    H1_CONTACT_SENSOR_CFG,
    H1_FOOT_GROUND_CM_CFG,
    H1_HEIGHT_SCANNER_CFG,
    H1_VIEWER_CFG,
    H1LocomotionEnvCfg,
    H1SceneCfg,
)

# Preserve existing public configuration imports while sharing their definitions.
from .base_locomotion_cfg import (
    ActionCfg as ActionCfg,
    CommandsCfg as CommandsCfg,
    CurriculumCfg as CurriculumCfg,
    ObservationsCfg as ObservationsCfg,
    RewardsCfg as RewardsCfg,
    TerminationsCfg as TerminationsCfg,
)

UNITREE_H1_MODEL_NAME = UNITREE_H1_CFG.plx_cfg.get_full_model_name()


@configclass
class SceneCfg(H1SceneCfg):
    """Ordinary H1, rigid terrain and a reset-only height scanner."""

    terrain: RigidTerrainCfg = RigidTerrainCfg(
        name="UnitreeH1.RigidTerrain",
        material_name="UnitreeH1.FloorMaterial",
        num_elements_x=201,
        num_elements_y=201,
        element_size=0.2,
        color=(0.62, 0.65, 0.68),
        # Grid image supplied by AGX; repeat it to provide ground-motion cues.
        texture="textures/grid.png",
        texture_scale=(30.0, 30.0),
    )

    robot: ArticulationCfg = UNITREE_H1_CFG
    viewer = H1_VIEWER_CFG.replace(origin_name=robot.plx_cfg.get_full_name(robot.reference_body_name))
    terrain_height_scanner = H1_HEIGHT_SCANNER_CFG.replace(
        height_field_geometry_name=terrain.name,
        anchor=H1_HEIGHT_SCANNER_CFG.anchor.replace(source_name=viewer.origin_name),
    )
    contact_sensor = H1_CONTACT_SENSOR_CFG.replace(model_name=robot.plx_cfg.get_full_model_name())
    # Specify the same ScaleBox friction model that OpenPLX supplied in the robot-first scene.
    foot_ground_cm = H1_FOOT_GROUND_CM_CFG.replace(friction_model=FrictionModelCfg())


@configclass
class LocomotionEnvCfg(H1LocomotionEnvCfg):
    """Rigid-ground locomotion with the original training defaults."""

    scene: SceneCfg = SceneCfg()

    def play_mode(self) -> None:
        super().play_mode()
        if self.scene.foot_ground_cm.friction_model is None:
            self.scene.foot_ground_cm.friction_model = FrictionModelCfg()
