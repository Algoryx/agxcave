import math
from pathlib import Path
from typing import cast

from scipy.spatial.transform import Rotation

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets import ArticulationCfg, OpenPlxRigidBodyCfg, PileCfg, RigidBodyCollectionCfg
from agxcave.agxenvs.assets.GoFa.gofa import (
    GOFA_12_WARA_SCHUNK_EGU_60_CFG,
    GOFA_ARM_JOINTS,
    GOFA_WARA_DEFAULT_JOINT_POSITIONS,
)
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg, OpenPLXWithSignalInterfaceCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.managers.action_manager import ActionTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp import UniformPositionCommandCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
)
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
)
from agxcave.agxenvs.scene.scene_decorator_cfg import RectangularLightCfg, SceneDecoratorCfg
from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, RelaxedBodyCfg, ResetRelaxationCfg
from agxcave.agxenvs.sensors import OpenPLXCameraCfg, SensorAnchorCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.utils.configclass import MISSING, ConfigBase, configclass
from agxcave.agxtasks.manipulation.lift import mdp

RIGID_CONTACT_YOUNGS_MODULUS = 1.0e9

GRIPPER_CM_PARAMS = ContactMaterialParametersCfg(
    youngs_modulus=RIGID_CONTACT_YOUNGS_MODULUS,
    restitution=0.0,
    friction_coefficient=1.0,
)

WARA_ASSETS_DIR = Path(__file__).resolve().parents[3] / "agxenvs/assets/wara_assets"
SKYBOX_DIR = Path(__file__).resolve().parents[1] / "volvo_workshop"

GOFA_ARM_DEFAULTS = {joint_name: GOFA_WARA_DEFAULT_JOINT_POSITIONS[joint_name] for joint_name in GOFA_ARM_JOINTS}

FINGER_MATERIAL_NAME = "SchunkEGU60.GripperMaterial"
FINGER_JOINT_NAME = "tool.finger_joint_1"

# Local collision bounds from pallet.openplx (center Z + half height).
PALLET_HEIGHT = 0.143432
PALLET_TOP_OFFSET = -0.071717 + PALLET_HEIGHT / 2

TIME_STEP = 1 / 100
DECIMATION = 2

# The fixed camera calibration is expressed with AGX's +X forward and +Z up axes.
FIXED_CAMERA_ROTATION = (1.5545355749740404, (-0.027233812665126474, 0.9947356824777028, -0.09878887312516325))
# PLB-522 rear mount = calibrated optical center (0.74252, 0.39614, 1.49402)
# minus the local mount-to-lens offset (0.0463, -0.120, 0) rotated into world coordinates.
FIXED_CAMERA_POSITION = (0.750388482, 0.520707592, 1.525079492)
# Align camera forward and up with the wrist observer's +Z and -Y axes.
WRIST_CAMERA_ROTATION = (2 * math.pi / 3, (1 / math.sqrt(3), -1 / math.sqrt(3), 1 / math.sqrt(3)))

PART_G_LIFT_MIN_HEIGHT = 0.24


def _rack_screens_cfg(rack_cfg: OpenPlxRigidBodyCfg, model_path: Path) -> RigidBodyCollectionCfg:
    """Six touching screens around the rack's left, back, and right sides."""
    screen_length, screen_thickness, screen_height = 0.9, 0.1, 1.57
    rack_width, rack_depth, tube_radius = 0.53, 0.83, 0.015
    clearance = 0.4
    back_x = rack_width / 2 + tube_radius + clearance + screen_thickness / 2
    left_y = rack_depth / 2 + tube_radius + clearance + screen_thickness / 2
    left_x = back_x - screen_thickness / 2 - screen_length / 2
    back_start_y = left_y + screen_thickness / 2 - screen_length / 2
    right_y = -(rack_depth / 2 + tube_radius + 0.8 + screen_thickness / 2)
    rack_rotation = Rotation.from_quat(rack_cfg.init_state.rot)
    bodies = {}
    for name, x, y, yaw in (
        ("screen_left", left_x, left_y, 0.0),
        ("screen_back_left", back_x, back_start_y, 90.0),
        ("screen_back_middle", back_x, back_start_y - screen_length, 90.0),
        ("screen_back_right", back_x, back_start_y - 2 * screen_length, 90.0),
        ("screen_right_back", left_x, right_y, 0.0),
        ("screen_right_front", left_x - screen_length, right_y, 0.0),
    ):
        position = rack_rotation.apply((x, y, screen_height / 2)) + rack_cfg.init_state.pos
        rotation = rack_rotation * Rotation.from_euler("z", yaw, degrees=True)
        bodies[name] = OpenPlxRigidBodyCfg(
            name=name,
            plx_cfg=OpenPLXLoadCfg(namespace=None, model_path=model_path, model_name="gray_screen"),
            body_name="gray_screen",
            material_name="ScreenMaterial",
            motion_control="static",
            init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
                pos=tuple(position),
                rot=tuple(rotation.as_quat()),
            ),
        )
    return RigidBodyCollectionCfg(rigid_bodies=bodies)


@configclass
class WaraChallengeSceneCfg(InteractiveSceneCfg):
    reset_relaxation: ResetRelaxationCfg = ResetRelaxationCfg(max_steps=2000, stable_steps=50)

    # ----- Assets ------
    robot: ArticulationCfg = GOFA_12_WARA_SCHUNK_EGU_60_CFG

    floor = OpenPlxRigidBodyCfg(
        name="floor",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None, model_path=WARA_ASSETS_DIR / "workshop/workshop.openplx", model_name="WorkshopFloor"
        ),
        body_name="floor",
        material_name="FloorMaterial",
        motion_control="static",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(pos=(0.0, 0.0, -0.298297)),
    )
    robot_pedestal = OpenPlxRigidBodyCfg(
        name="robot_pedestal",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None, model_path=WARA_ASSETS_DIR / "workshop/workshop.openplx", model_name="RobotPedestal"
        ),
        body_name="pedestal",
        material_name="PedestalMaterial",
        motion_control="static",
    )

    # Top pallet is used as the table.
    table = OpenPlxRigidBodyCfg(
        name="table",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=WARA_ASSETS_DIR / "pallet/pallet.openplx",
            model_name="pallet",
        ),
        body_name="pallet",
        material_name="TableMaterial",
        motion_control="static",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(0.6465, 0.054, 0.132 - PALLET_TOP_OFFSET),
            rot=(0.0, 0.0, -0.01009946, 0.99994900),
        ),
    )
    pallet_middle = table.replace(
        name="pallet_middle",
        plx_cfg=table.plx_cfg.replace(model_name="pallet_middle"),
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(table.init_state.pos[0], table.init_state.pos[1], table.init_state.pos[2] - PALLET_HEIGHT),
            rot=table.init_state.rot,
        ),
    )
    pallet_bottom = table.replace(
        name="pallet_bottom",
        plx_cfg=table.plx_cfg.replace(model_name="pallet_bottom"),
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(table.init_state.pos[0], table.init_state.pos[1], table.init_state.pos[2] - 2 * PALLET_HEIGHT),
            rot=table.init_state.rot,
        ),
    )

    # Storage boxes on the work table.
    # The real scene has a lid instead of the right box.
    box_table_right = OpenPlxRigidBodyCfg(
        name="box_table_right",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=WARA_ASSETS_DIR / "box_b.001/box_b.001.openplx",
            model_name="box_b_001",
        ),
        body_name="box_b_001",
        material_name="ContainerMaterial",
        motion_control="dynamics",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(0.634164048550230, -0.205011407863226, 0.132 - 0.011448),
            rot=(0.0, 0.0, -0.721032387514593, 0.692901361057262),
        ),
    )
    box_table_left = OpenPlxRigidBodyCfg(
        name="box_table_left",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=WARA_ASSETS_DIR / "box_b.001/box_b.001.openplx",
            model_name="box_b_001",
        ),
        body_name="box_b_001",
        material_name="ContainerMaterial",
        motion_control="dynamics",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(0.737161883941396, 0.421027581475552, 0.132 - 0.011448),
            rot=(0.0, 0.0, -0.721822742622415, 0.692077978433829),
        ),
    )

    # Rack-mounted storage boxes.
    rack = OpenPlxRigidBodyCfg(
        name="rack",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=WARA_ASSETS_DIR / "rack_b/rack_b.openplx",
            model_name="rack_b",
        ),
        body_name="body",
        material_name="RackMaterial",
        motion_control="static",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(1.322892842642614, 0.062764793671691, 0.489 - 0.785),
            rot=table.init_state.rot,
        ),
    )

    screens = _rack_screens_cfg(rack_cfg=rack, model_path=WARA_ASSETS_DIR / "gray_screen/gray_screen.openplx")

    box_rack_middle_center = OpenPlxRigidBodyCfg(
        name="box_rack_middle_center",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=WARA_ASSETS_DIR / "box_b.001/box_b.001.openplx",
            model_name="box_b_001",
        ),
        body_name="box_b_001",
        material_name="BoxMaterial",
        motion_control="dynamics",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(
                rack.init_state.pos[0],
                rack.init_state.pos[1] + 0.15,
                rack.init_state.pos[2] + 0.785 + 0.015 + 0.008547,
            ),
            rot=(0.0, 0.0, -0.714212114788345, 0.699929321495793),
        ),
    )
    # Long parts in the remaining middle-center rack box.
    # part_d.001 is long along its local Z axis. The pile rotation maps that
    # axis into the rack's local X direction, where there is no variation.
    pile_part_d_rack_middle = PileCfg(
        object_cfg=OpenPlxRigidBodyCfg(
            name="part_d",
            plx_cfg=OpenPLXLoadCfg(
                namespace=None,
                model_path=WARA_ASSETS_DIR / "part_d.001/part_d.001.openplx",
                model_name="part_d_001",
            ),
            body_name="part_d_001",
            material_name="RubberMaterial",
            motion_control="dynamics",
        ),
        num_objects=3,
        init_state=PileCfg.InitialStateCfg(
            pos=(
                box_rack_middle_center.init_state.pos[0],
                box_rack_middle_center.init_state.pos[1],
                box_rack_middle_center.init_state.pos[2] + 0.1,
            ),
            rot=(0.5, -0.5, -0.5, 0.5),
        ),
        sigma_pos=(0.1, 0.03, 0.0),
        sigma_rot=(0.0, 0.0, 0.0),
        # The part extends about 105 mm from its origin toward the wall on the negative local X side.
        position_bounds=((-0.065, 0.1), (-0.03, 0.03), (0.0, 0.0)),
    )

    # Part in the left table box; the right box is empty.
    part_g = OpenPlxRigidBodyCfg(
        name="part_g",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None, model_path=WARA_ASSETS_DIR / "part_g.001/part_g.001.openplx", model_name="part_g_001"
        ),
        body_name="part_g_001",
        material_name="HardPlasticMaterial",
        motion_control="dynamics",
        relaxation=RelaxationCfg(
            bodies=(RelaxedBodyCfg(body="part_g", max_linear_velocity=0.01, max_angular_velocity=0.05),)
        ),
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(
                box_table_left.init_state.pos[0],
                box_table_left.init_state.pos[1],
                box_table_left.init_state.pos[2] + 0.2,
            ),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    # Optional pile of aluminium parts in the left table box.
    """
    pile_part_b_table_left = PileCfg(
        object_cfg=OpenPlxRigidBodyCfg(
            name="part_b",
            plx_cfg=OpenPLXLoadCfg(
                namespace=None,
                model_path=WARA_ASSETS_DIR / "part_b.002/part_b.002.openplx",
                model_name="part_b_002",
            ),
            body_name="part_b_002",
            material_name="AluminiumMaterial",
            motion_control="dynamics",
        ),
        num_objects=3,
        init_state=PileCfg.InitialStateCfg(
            pos=(
                box_table_left.init_state.pos[0],
                box_table_left.init_state.pos[1],
                box_table_left.init_state.pos[2] + 0.1,
            ),
            rot=box_table_left.init_state.rot,
        ),
        sigma_pos=(0.03, 0.04, 0.02),
        sigma_rot=(0.0, 0.0, 0.0),
        position_bounds=((-0.04, 0.04), (-0.05, 0.05), (0.0, 0.03)),
    )
    """

    # ----- Contact Materials -----
    # asset_name identifies an asset from which to resolve the named material.
    hard_plastic_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="part_g", material_name="HardPlasticMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        parameters=ContactMaterialParametersCfg(
            youngs_modulus=RIGID_CONTACT_YOUNGS_MODULUS,
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    rubber_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="pile_part_d_rack_middle", material_name="RubberMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    # Boxes grip the rough pallet timber; the part slides on the boxes' smooth plastic.
    container_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.8,
        ),
        friction_model=FrictionModelCfg(),
    )
    container_container_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="box_table_left", material_name="ContainerMaterial"),
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    container_hard_plastic_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_left", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="part_g", material_name="HardPlasticMaterial"),
        parameters=ContactMaterialParametersCfg(
            youngs_modulus=RIGID_CONTACT_YOUNGS_MODULUS,
            restitution=0.0,
            friction_coefficient=0.3,
        ),
        friction_model=FrictionModelCfg(),
    )
    container_rubber_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="pile_part_d_rack_middle", material_name="RubberMaterial"),
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    hard_plastic_hard_plastic_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="part_g", material_name="HardPlasticMaterial"),
        entity2=AssetMaterialRef(asset_name="part_g", material_name="HardPlasticMaterial"),
        parameters=ContactMaterialParametersCfg(
            youngs_modulus=RIGID_CONTACT_YOUNGS_MODULUS,
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    hard_plastic_rack_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="part_g", material_name="HardPlasticMaterial"),
        entity2=AssetMaterialRef(asset_name="rack", material_name="RackMaterial"),
        parameters=ContactMaterialParametersCfg(
            youngs_modulus=RIGID_CONTACT_YOUNGS_MODULUS,
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    box_rack_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_rack_middle_center", material_name="BoxMaterial"),
        entity2=AssetMaterialRef(asset_name="rack", material_name="RackMaterial"),
        parameters=ContactMaterialParametersCfg(
            youngs_modulus=RIGID_CONTACT_YOUNGS_MODULUS,
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    rubber_rubber_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="pile_part_d_rack_middle", material_name="RubberMaterial"),
        entity2=AssetMaterialRef(asset_name="pile_part_d_rack_middle", material_name="RubberMaterial"),
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    finger_container_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    finger_hard_plastic_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="part_g", material_name="HardPlasticMaterial"),
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    finger_rack_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="rack", material_name="RackMaterial"),
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    finger_rubber_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="pile_part_d_rack_middle", material_name="RubberMaterial"),
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )

    fixed_camera_above = OpenPLXCameraCfg(
        update_period=TIME_STEP * DECIMATION,
        anchor=SensorAnchorCfg(sensor_offset=FIXED_CAMERA_POSITION, sensor_rotation=FIXED_CAMERA_ROTATION),
        hold_last_frame=True,
        plx_cfg=OpenPLXWithSignalInterfaceCfg(
            namespace="WaraCameras",
            model_path=WARA_ASSETS_DIR / "cameras/SickCamera.openplx",
            model_name="SickCamera",
            signal_interface_name="signal_interface",
        ),
        output_names=("color_output",),
    )

    wrist_mounted_camera = OpenPLXCameraCfg(
        anchor=SensorAnchorCfg(
            source_type="observer",
            source_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name("tool.gripper_house.wrist_camera_frame"),
            sensor_rotation=WRIST_CAMERA_ROTATION,
        ),
        hold_last_frame=True,
        plx_cfg=OpenPLXWithSignalInterfaceCfg(
            namespace="WaraCameras",
            model_path=WARA_ASSETS_DIR / "cameras/D405Camera.openplx",
            model_name="D405Camera",
            signal_interface_name="signal_interface",
        ),
        output_names=("color_output",),
    )

    # ---- Visuals ----
    scene_decorator = SceneDecoratorCfg(
        sky_box=SkyBoxCfg(
            image_name="workshop_equirect",
            directory=SKYBOX_DIR,
            file_type=".jpg",
            size=500,
        ),
        enable_logo=True,
        # Broad ceiling fixtures and room fill, with only a weak directional key.
        sun_color=(1.0, 1.0, 1.0, 1.0),
        sun_direction=(-0.15, 0.15, 1.0),
        sun_intensity=0.35,
        environment_map_intensity=1.0,
        exposure=1.25,
        rectangular_lights={
            "ceiling_key": RectangularLightCfg(
                position=(-0.6, 0.5, 1.8),
                normal=(1.0, -0.5, -1.45),
                right=(0.5, 1.0, 0.0),
                width=1.2,
                height=0.5,
                intensity=10.0,
            ),
            "ceiling_fill": RectangularLightCfg(position=(0.8, -0.7, 2.7), width=1.4, height=0.5, intensity=4.0),
        },
        enable_bloom=False,
        enable_fog=False,
        enable_ssgi=True,
        # Screen-space reflections shimmer on the rack's thin metal tubes.
        enable_ssr=False,
        shadow_map_resolution=2048,
    )
    viewer = ViewerCfg(
        eye=(-0.1629, 2.0104, 0.4636),
        center=(0.3754, -0.0898, 0.3373),
        up=(0, 0, 1),
    )


@configclass
class VisualObservationsCfg(ConfigBase):
    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from both ee-mounted and stationary cameras."""

        wrist_camera = ObservationTermCfg(
            func=mdp.camera_rgb,
            params={"camera_cfg": SceneEntityCfg(name="wrist_mounted_camera"), "output_name": "color_output"},
        )
        fixed_camera_above = ObservationTermCfg(
            func=mdp.camera_rgb,
            params={"camera_cfg": SceneEntityCfg(name="fixed_camera_above"), "output_name": "color_output"},
        )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    @configclass
    class StateCfg(ObservationGroupCfg):
        """State observations from the robot (proprioceptive observations, etc.)"""

        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        ee_pose = ObservationTermCfg(
            func=mdp.end_effector_pose_6d_in_robot_root_frame,
            params={"robot_cfg": SceneEntityCfg("robot")},
        )

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class EnvironmentStateCfg(ObservationGroupCfg):
        """Additional state observations from the environment."""

        object_position = ObservationTermCfg(
            func=mdp.object_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("part_g"),
            },
        )
        object_rotation = ObservationTermCfg(
            func=mdp.object_rotation_6d_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("part_g"),
            },
        )
        object_position_in_ee_frame = ObservationTermCfg(
            func=mdp.object_position_in_end_effector_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("part_g"),
            },
        )
        object_rotation_in_ee_frame = ObservationTermCfg(
            func=mdp.object_rotation_6d_in_end_effector_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("part_g"),
            },
        )

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class CommandsCfg(ObservationGroupCfg):
        """Commanded object goal expressed in the robot root frame."""

        target_object_position = ObservationTermCfg(
            func=mdp.goal_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "command_name": "object_goal",
            },
        )

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class ActionHistoryCfg(ObservationGroupCfg):
        """Most recent input action, available to the next policy decision."""

        last_action = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True

    images: CameraCfg = CameraCfg()
    state: StateCfg = StateCfg()
    environment_state: EnvironmentStateCfg = EnvironmentStateCfg()
    commands: CommandsCfg = CommandsCfg()
    action_history: ActionHistoryCfg = ActionHistoryCfg()


@configclass
class EventsCfg(ConfigBase):
    """This class decides what should happen att environment reset."""

    reset_cube_position = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("part_g"),
            "position_range": {
                "x": tuple(
                    WaraChallengeSceneCfg().box_table_left.init_state.pos[0] + offset for offset in (-0.12, 0.12)
                ),
                "y": tuple(
                    WaraChallengeSceneCfg().box_table_left.init_state.pos[1] + offset for offset in (-0.06, 0.06)
                ),
                "z": (WaraChallengeSceneCfg().part_g.init_state.pos[2],) * 2,
            },
            "orientation_range": {"yaw": (-math.pi, math.pi)},
        },
    )

    randomize_part_g_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("part_g"), "mass_range": (0.8, 1.2)},
    )


@configclass
class TerminationsCfg(ConfigBase):
    object_dropping = TerminationTermCfg(
        func=mdp.object_dropping,
        time_out=False,
        params={"minimum_height": -0.05, "object_cfg": SceneEntityCfg("part_g")},
    )

    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 500},
    )


@configclass
class GoFaActionCfg(ConfigBase):
    arm_action: ActionTermCfg = MISSING
    gripper_action: BinaryJointPositionActionCfg = MISSING


@configclass
class LiftCommandsCfg(ConfigBase):
    object_goal: UniformPositionCommandCfg = UniformPositionCommandCfg(
        frame_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name(
            cast(str, GOFA_12_WARA_SCHUNK_EGU_60_CFG.ee_frame_name)
        ),
        resampling_time_range=(5.0, 5.0),
        debug_vis=False,
        reached_threshold=0.04,
        position_range={
            "x": (0.40, 0.60),
            "y": (-0.25, 0.25),
            # Table-box rims reach about 0.333 m world Z. Keep goals above
            # them with at least 0.25 m clearance for the part and gripper.
            "z": (0.60, 0.70),
        },
    )


@configclass
class RewardsCfg(ConfigBase):
    reaching_object = RewardTermCfg(
        func=mdp.object_ee_distance,
        weight=1.0,
        params={
            "std": 0.1,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("part_g"),
        },
    )

    lifting_object = RewardTermCfg(
        func=mdp.object_is_lifted,
        weight=15.0,
        params={"minimal_height": PART_G_LIFT_MIN_HEIGHT, "object_cfg": SceneEntityCfg("part_g")},
    )

    tracking_goal_coarse = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=16.0,
        params={
            "std": 0.3,
            "minimal_height": PART_G_LIFT_MIN_HEIGHT,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("part_g"),
        },
    )

    tracking_goal_fine = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=5.0,
        params={
            "std": 0.05,
            "minimal_height": PART_G_LIFT_MIN_HEIGHT,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("part_g"),
        },
    )

    action_rate = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-1.0e-4,
    )

    joint_vel_penalty = RewardTermCfg(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot"), "joint_names": GOFA_ARM_JOINTS},
    )


@configclass
class LiftCurriculumCfg(ConfigBase):
    action_rate_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "action_rate",
            "weight": -1e-1,
            "num_steps": 625_000,
        },
    )

    joint_vel_penalty_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "joint_vel_penalty",
            "weight": -1e-1,
            "num_steps": 625_000,
        },
    )


@configclass
class WaraBasicEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=TIME_STEP, headless=False)
    decimation: int = DECIMATION
    commands: LiftCommandsCfg = LiftCommandsCfg()
    curriculums: LiftCurriculumCfg = LiftCurriculumCfg()
    scene: WaraChallengeSceneCfg = WaraChallengeSceneCfg()
    actions: GoFaActionCfg = GoFaActionCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations = VisualObservationsCfg()


@configclass
class WaraJointSpaceActionEnv(WaraBasicEnvCfg):
    def __post_init__(self):
        self.actions.arm_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=GOFA_ARM_JOINTS,
            scale=0.5,
            offset=GOFA_ARM_DEFAULTS,
            action_bounds=(-100, 100),
        )
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=(FINGER_JOINT_NAME,),
            open_command={FINGER_JOINT_NAME: 0.06},
            close_command={FINGER_JOINT_NAME: 0.0},
        )


@configclass
class WaraTaskSpaceActionEnv(WaraBasicEnvCfg):
    def __post_init__(self):
        self.actions.arm_action = TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=0.5,
            action_bounds=(-0.1, 0.1),
            use_relative_targets=True,
            tilt_frame="base",
        )
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=(FINGER_JOINT_NAME,),
            open_command={FINGER_JOINT_NAME: 0.06},
            close_command={FINGER_JOINT_NAME: 0.0},
        )
