from pathlib import Path

from scipy.spatial.transform import Rotation

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets import ArticulationCfg, OpenPlxRigidBodyCfg, PileCfg, RigidBodyCollectionCfg
from agxcave.agxenvs.assets.GoFa.gofa import (
    GOFA_12_WARA_SCHUNK_EGU_60_CFG,
    GOFA_ARM_JOINTS,
    GOFA_DEFAULT_JOINT_POSITIONS,
)
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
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
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from agxcave.agxtasks.manipulation.lift import mdp

GRIPPER_CM_PARAMS = ContactMaterialParametersCfg(
    restitution=0.0,
    friction_coefficient=1.0,
)

GOFA_ARM_DEFAULTS = {joint_name: GOFA_DEFAULT_JOINT_POSITIONS[joint_name] for joint_name in GOFA_ARM_JOINTS}

FINGER_MATERIAL_NAME = "SchunkEGU60.GripperMaterial"
FINGER_JOINT_NAME = "tool.finger_joint_1"

SICK_CAMERA_RESOLUTION = (309, 258)
"""Actual resolution of SICK PLB-521/522 is 8 times larger: 2472x2064."""
SICK_CAMERA_VERTICAL_FOV = 50.46

D405_CAMERA_RESOLUTION = (512, 288)
"""Actual resolution of RealSense D405 is 2.5 times larger: 1280x720."""
D405_CAMERA_VERTICAL_FOV = 58.0

# Local collision bounds from pallet.openplx (center Z + half height).
PALLET_HEIGHT = 0.143432
PALLET_TOP_OFFSET = -0.071717 + PALLET_HEIGHT / 2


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
    # ----- Assets ------
    robot: ArticulationCfg = GOFA_12_WARA_SCHUNK_EGU_60_CFG

    # Define wara_assets folder
    wara_assets = Path(__file__).resolve().parents[3] / "agxenvs/assets/wara_assets"

    # Top pallet is used as the table.
    table = OpenPlxRigidBodyCfg(
        name="table",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=wara_assets / "pallet/pallet.openplx",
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
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(table.init_state.pos[0], table.init_state.pos[1], table.init_state.pos[2] - PALLET_HEIGHT),
            rot=table.init_state.rot,
        ),
    )
    pallet_bottom = table.replace(
        name="pallet_bottom",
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
            model_path=wara_assets / "box_b.001/box_b.001.openplx",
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
            model_path=wara_assets / "box_b.001/box_b.001.openplx",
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
            model_path=wara_assets / "rack_b/rack_b.openplx",
            model_name="rack_b",
        ),
        body_name="body",
        material_name="BoxMaterial",
        motion_control="static",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(1.322892842642614, 0.062764793671691, 0.489 - 0.785),
            rot=table.init_state.rot,
        ),
    )

    screens = _rack_screens_cfg(rack_cfg=rack, model_path=wara_assets / "gray_screen/gray_screen.openplx")

    box_rack_middle_center = OpenPlxRigidBodyCfg(
        name="box_rack_middle_center",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=wara_assets / "box_b.001/box_b.001.openplx",
            model_name="box_b_001",
        ),
        body_name="box_b_001",
        material_name="BoxMaterial",
        motion_control="dynamics",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(
                rack.init_state.pos[0],
                rack.init_state.pos[1],
                rack.init_state.pos[2] + 0.785 + 0.015 + 0.008547,
            ),
            rot=(0.0, 0.0, -0.714212114788345, 0.699929321495793),
        ),
    )
    box_rack_top_right = OpenPlxRigidBodyCfg(
        name="box_rack_top_right",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=wara_assets / "box_b.001/box_b.001.openplx",
            model_name="box_b_001",
        ),
        body_name="box_b_001",
        material_name="BoxMaterial",
        motion_control="dynamics",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(
                rack.init_state.pos[0] - 0.004221446378229,
                rack.init_state.pos[1] - 0.208961690961869,
                rack.init_state.pos[2] + 1.020 + 0.015 + 0.008547,
            ),
            rot=box_rack_middle_center.init_state.rot,
        ),
    )
    box_rack_top_left = OpenPlxRigidBodyCfg(
        name="box_rack_top_left",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=wara_assets / "box_b.001/box_b.001.openplx",
            model_name="box_b_001",
        ),
        body_name="box_b_001",
        material_name="BoxMaterial",
        motion_control="dynamics",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(
                rack.init_state.pos[0] + 0.004221446378229,
                rack.init_state.pos[1] + 0.208961690961869,
                rack.init_state.pos[2] + 1.020 + 0.015 + 0.008547,
            ),
            rot=box_rack_middle_center.init_state.rot,
        ),
    )

    # Aluminum parts in the middle-center rack box.
    pile_part_b_rack_middle = PileCfg(
        object_cfg=OpenPlxRigidBodyCfg(
            name="part_b",
            plx_cfg=OpenPLXLoadCfg(
                namespace=None,
                model_path=wara_assets / "part_b.002/part_b.002.openplx",
                model_name="part_b_002",
            ),
            body_name="part_b_002",
            material_name="AluminiumMaterial",
            motion_control="dynamics",
        ),
        num_objects=5,
        init_state=PileCfg.InitialStateCfg(
            pos=(
                box_rack_middle_center.init_state.pos[0],
                box_rack_middle_center.init_state.pos[1],
                box_rack_middle_center.init_state.pos[2] + 0.1,
            ),
            rot=box_rack_middle_center.init_state.rot,
        ),
        sigma_pos=(0.1, 0.16, 0.05),
        sigma_rot=(0.4, 0.4, 3.14),
        position_bounds=((-0.12, 0.12), (-0.2, 0.2), (0.0, 0.12)),
    )

    # Long parts in the top-right rack box.
    # part_d.001 is long along its local Z axis. The pile rotation maps that
    # axis into the rack's local X direction, where there is no variation.
    pile_part_d_rack_top_right = PileCfg(
        object_cfg=OpenPlxRigidBodyCfg(
            name="part_d",
            plx_cfg=OpenPLXLoadCfg(
                namespace=None,
                model_path=wara_assets / "part_d.001/part_d.001.openplx",
                model_name="part_d_001",
            ),
            body_name="part_d_001",
            material_name="RubberMaterial",
            motion_control="dynamics",
        ),
        num_objects=5,
        init_state=PileCfg.InitialStateCfg(
            pos=(
                box_rack_top_right.init_state.pos[0],
                box_rack_top_right.init_state.pos[1],
                box_rack_top_right.init_state.pos[2] + 0.1,
            ),
            rot=(0.5, -0.5, -0.5, 0.5),
        ),
        sigma_pos=(0.1, 0.03, 0.0),
        sigma_rot=(0.0, 0.0, 0.0),
        position_bounds=((-0.1, 0.1), (-0.03, 0.03), (0.0, 0.0)),
    )

    # Single part in the top-left rack box.
    part_c_001 = OpenPlxRigidBodyCfg(
        name="part_c_001",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None,
            model_path=wara_assets / "part_c.001/part_c.001.openplx",
            model_name="part_c_001",
        ),
        body_name="part_c_001",
        material_name="RubberMaterial",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(
                box_rack_top_left.init_state.pos[0],
                box_rack_top_left.init_state.pos[1],
                box_rack_top_left.init_state.pos[2] + 0.15,
            ),
            rot=box_rack_top_left.init_state.rot,
        ),
    )

    # Single part in the right table box.
    part_a = OpenPlxRigidBodyCfg(
        name="part_a",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None, model_path=wara_assets / "part_a.004/part_a.004.openplx", model_name="part_a_004"
        ),
        body_name="part_a_004",
        material_name="HardPlasticMaterial",
        motion_control="dynamics",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(
                box_table_right.init_state.pos[0],
                box_table_right.init_state.pos[1],
                box_table_right.init_state.pos[2] + 0.08,
            ),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    # Loose parts in the left table box.
    part_b_collection = RigidBodyCollectionCfg(
        rigid_bodies={
            "part_b_0": OpenPlxRigidBodyCfg(
                plx_cfg=OpenPLXLoadCfg(
                    namespace=None,
                    model_path=wara_assets / "part_b.002/part_b.002.openplx",
                    model_name="part_b_002",
                ),
                body_name="part_b_002",
                material_name="AluminiumMaterial",
                init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
                    pos=(
                        box_table_left.init_state.pos[0] - 0.04,
                        box_table_left.init_state.pos[1] - 0.03,
                        box_table_left.init_state.pos[2] + 0.08,
                    ),
                ),
            ),
            "part_b_1": OpenPlxRigidBodyCfg(
                plx_cfg=OpenPLXLoadCfg(
                    namespace=None,
                    model_path=wara_assets / "part_b.002/part_b.002.openplx",
                    model_name="part_b_002",
                ),
                body_name="part_b_002",
                material_name="AluminiumMaterial",
                init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
                    pos=(
                        box_table_left.init_state.pos[0] + 0.04,
                        box_table_left.init_state.pos[1] - 0.03,
                        box_table_left.init_state.pos[2] + 0.08,
                    ),
                ),
            ),
            "part_b_2": OpenPlxRigidBodyCfg(
                plx_cfg=OpenPLXLoadCfg(
                    namespace=None,
                    model_path=wara_assets / "part_b.002/part_b.002.openplx",
                    model_name="part_b_002",
                ),
                body_name="part_b_002",
                material_name="AluminiumMaterial",
                init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
                    pos=(
                        box_table_left.init_state.pos[0],
                        box_table_left.init_state.pos[1] + 0.04,
                        box_table_left.init_state.pos[2] + 0.11,
                    ),
                ),
            ),
        }
    )

    # ----- Contact Materials -----
    # asset_name identifies an asset from which to resolve the named material.
    aluminium_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="part_b_collection", material_name="AluminiumMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    hard_plastic_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="part_a", material_name="HardPlasticMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    rubber_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="pile_part_d_rack_top_right", material_name="RubberMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    container_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    container_container_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="box_table_left", material_name="ContainerMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.5,
        ),
        friction_model=FrictionModelCfg(),
    )
    container_hard_plastic_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="part_a", material_name="HardPlasticMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    container_aluminium_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="part_b_collection", material_name="AluminiumMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    container_rubber_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        entity2=AssetMaterialRef(asset_name="pile_part_d_rack_top_right", material_name="RubberMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    hard_plastic_hard_plastic_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="part_a", material_name="HardPlasticMaterial"),
        entity2=AssetMaterialRef(asset_name="part_a", material_name="HardPlasticMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    aluminium_aluminium_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="part_b_collection", material_name="AluminiumMaterial"),
        entity2=AssetMaterialRef(asset_name="part_b_collection", material_name="AluminiumMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    rubber_rubber_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="pile_part_d_rack_top_right", material_name="RubberMaterial"),
        entity2=AssetMaterialRef(asset_name="pile_part_d_rack_top_right", material_name="RubberMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    finger_container_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="box_table_right", material_name="ContainerMaterial"),
        mode="create",
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    finger_hard_plastic_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="part_a", material_name="HardPlasticMaterial"),
        mode="create",
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    finger_aluminium_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="part_b_collection", material_name="AluminiumMaterial"),
        mode="create",
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    finger_rubber_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="pile_part_d_rack_top_right", material_name="RubberMaterial"),
        mode="create",
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )

    # ----- Cameras (aspect ratio, and FOV based on SICK PLB-521/522 and RealSense D405) ------
    fixed_camera_behind = CameraSensorCfg(
        origin_type="body",
        origin_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name(
            GOFA_12_WARA_SCHUNK_EGU_60_CFG.reference_body_name
        ),
        show_in_viewer=False,
        width=SICK_CAMERA_RESOLUTION[0],
        height=SICK_CAMERA_RESOLUTION[1],
        fovy=SICK_CAMERA_VERTICAL_FOV,
        near=0.1,
        far=600.0,
        depth_camera=False,
        eye_relative=(0.0629, -0.1673, 1.2),
        center_relative=(0.4013, -0.0227, 0.5440),
        up=(0.9071, 0.2053, 0.3674),
    )

    fixed_camera_front = CameraSensorCfg(
        origin_type="body",
        origin_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name(
            GOFA_12_WARA_SCHUNK_EGU_60_CFG.reference_body_name
        ),
        show_in_viewer=False,
        width=SICK_CAMERA_RESOLUTION[0],
        height=SICK_CAMERA_RESOLUTION[1],
        fovy=SICK_CAMERA_VERTICAL_FOV,
        near=0.1,
        far=600.0,
        depth_camera=False,
        eye_relative=(1.4, 0, 0.3),
        center_relative=(0.3433, 0, 0.3486),
        up=(0.0272, 0.0164, 0.9995),
    )

    wrist_mounted_camera = CameraSensorCfg(
        origin_type="observer",
        origin_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name("tool.gripper_house.wrist_camera_frame"),
        show_in_viewer=True,
        width=D405_CAMERA_RESOLUTION[0],
        height=D405_CAMERA_RESOLUTION[1],
        fovy=D405_CAMERA_VERTICAL_FOV,
        near=0.001,
        far=600.0,
        depth_camera=False,
        eye_relative=(0.0, 0.0, 0.0),
        center_relative=(0.0, 0.0, 1.0),
        up=(0.0, -1.0, 0.0),
    )

    # ---- Visuals ----
    skybox_path = Path(__file__).resolve().parents[1] / "volvo_workshop"
    scene_decorator = SceneDecoratorCfg(
        sky_box=SkyBoxCfg(
            image_name="workshop_",
            directory=skybox_path,
            file_type=".png",
            size=500,
        ),
        enable_logo=True,
        enable_shaders=True,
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
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="wrist_mounted_camera")}
        )
        fixed_camera_behind = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="fixed_camera_behind")}
        )
        fixed_camera_front = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="fixed_camera_front")}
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

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class EnvironmentStateCfg(ObservationGroupCfg):
        """Additional state observations from the environment."""

        object_position = ObservationTermCfg(
            func=mdp.object_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("part_a"),
            },
        )

        def __post_init__(self):
            self.concatenate_terms = True

    images: CameraCfg = CameraCfg()
    state: StateCfg = StateCfg()
    environment_state: EnvironmentStateCfg = EnvironmentStateCfg()


@configclass
class EventsCfg(ConfigBase):
    """This class decides what should happen att environment reset."""

    reset_cube_position = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("part_a"),
            "position_range": {
                "x": tuple(
                    WaraChallengeSceneCfg().box_table_right.init_state.pos[0] + offset for offset in (-0.18, 0.18)
                ),
                "y": tuple(
                    WaraChallengeSceneCfg().box_table_right.init_state.pos[1] + offset for offset in (-0.1, 0.1)
                ),
                "z": (WaraChallengeSceneCfg().part_a.init_state.pos[2],) * 2,
            },
        },
    )

    randomize_finger_aluminium_friction = EventTermCfg(
        func=mdp.randomize_contact_material_parameters,
        mode="reset",
        params={
            "low": ContactMaterialParametersCfg(friction_coefficient=0.4),
            "high": ContactMaterialParametersCfg(friction_coefficient=0.7),
            "cm_cfg": SceneEntityCfg("finger_aluminium_cm"),
        },
    )

    randomize_part_a_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("part_a"), "mass_range": (0.001, 0.05)},
    )

    randomize_part_b_collection_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("part_b_collection"), "mass_range": (0.05, 0.2)},
    )


@configclass
class TerminationsCfg(ConfigBase):
    object_dropping = TerminationTermCfg(
        func=mdp.object_dropping,
        time_out=False,
        params={"minimum_height": -0.05, "object_cfg": SceneEntityCfg("part_a")},
    )

    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 250},
    )


@configclass
class GoFaActionCfg(ConfigBase):
    arm_action: ActionTermCfg = MISSING
    gripper_action: BinaryJointPositionActionCfg = MISSING


@configclass
class LiftCommandsCfg(ConfigBase):
    object_goal: UniformPositionCommandCfg = UniformPositionCommandCfg(
        frame_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name(GOFA_12_WARA_SCHUNK_EGU_60_CFG.ee_frame_name),
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        reached_threshold=0.04,
        position_range={
            "x": (0.40, 0.60),
            "y": (-0.25, 0.25),
            "z": (0.25, 0.50),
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
            "object_cfg": SceneEntityCfg("part_a"),
        },
    )

    lifting_object = RewardTermCfg(
        func=mdp.object_is_lifted,
        weight=15.0,
        params={"minimal_height": 0.04, "object_cfg": SceneEntityCfg("part_a")},
    )

    tracking_goal_coarse = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=16.0,
        params={
            "std": 0.3,
            "minimal_height": 0.04,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("part_a"),
        },
    )

    tracking_goal_fine = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=5.0,
        params={
            "std": 0.05,
            "minimal_height": 0.04,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("part_a"),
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
    sim: SimulationCfg = SimulationCfg(dt=1 / 100, headless=False)
    decimation: int = 2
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
        )
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=(FINGER_JOINT_NAME,),
            open_command={FINGER_JOINT_NAME: 0.06},
            close_command={FINGER_JOINT_NAME: 0.0},
        )
