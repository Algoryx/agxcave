"""Stable-grip task configuration, shared by RL and scripted experiments."""

import agx

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.grippers.schunk_EGU_60.stable_grip import StableGripGripperCfg
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
    EventTermCfg,
)
from agxcave.agxenvs.mdp.actions.actions_cfg import JointVelocityActionCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, ResetRelaxationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    ContactReductionMode,
    FrictionModelCfg,
)
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.sim.simulation_cfg import SolverCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

from . import mdp
from .sensing import GripSensorCfg
from .visuals import GridBackdrop


def cone_friction(_scene, solve=agx.FrictionModel.DIRECT):
    model = agx.IterativeProjectedConeFriction(solve)
    model.setEnableDirectExactConeProjection(solve == agx.FrictionModel.DIRECT)
    return model


@configclass
class GripSceneCfg(InteractiveSceneCfg):
    # The shader state produces a blank scene with the current AGX viewer setup.
    scene_decorator: SceneDecoratorCfg = SceneDecoratorCfg(enable_shaders=False, enable_shadows=True)
    gravity: UniformGravityFieldCfg = UniformGravityFieldCfg(z=-9.81)
    # Look along world +y, so lateral x and vertical z motion remain visible.
    viewer: ViewerCfg = ViewerCfg(
        camera_mode="free",
        eye=(0, -0.75, 0.74),
        center=(0, 0, 0.74),
        fov=45.0,
        near_clip=0.005,
    )
    reset_relaxation: ResetRelaxationCfg = ResetRelaxationCfg(max_steps=100, stable_steps=2)
    gripper: StableGripGripperCfg = StableGripGripperCfg()
    backdrop: BoxRigidBodyCfg = BoxRigidBodyCfg(
        class_type=GridBackdrop,
        name="grip_grid_backdrop",
        # Local xy face becomes a vertical world xz plane facing the camera.
        size=(1.2, 1.2, 0.002),
        motion_control="static",
        material_name="GripBackdropMaterial",
        texture_file="textures/grid.png",
        texture_scale=(2.0, 2.0),
        init_state=BoxRigidBodyCfg.InitialStateCfg(
            pos=(0, 0.15, 0.74),
            rot=(0.7071067811865476, 0, 0, 0.7071067811865476),
        ),
    )
    cube: BoxRigidBodyCfg = BoxRigidBodyCfg(
        name="cube",
        size=(0.04, 0.04, 0.04),
        density=1000.0,
        # Center the cube between the asymmetric WARA tip planes.
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0, -0.0007353, 0.636504)),
        relaxation=RelaxationCfg(),
        color=(0.8, 0.2, 0.2),
    )
    support: BoxRigidBodyCfg = BoxRigidBodyCfg(
        class_type=mdp.InvisibleSupport,
        name="support",
        size=(0.03, 0.03, 0.01),
        motion_control="static",
        material_name="GripSupportMaterial",
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0, -0.0007353, 0.611504)),
    )
    finger_cube_contact: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="gripper", material_name="SchunkEGU60.GripperMaterial"),
        entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            friction_coefficient=1.0,
            restitution=0.0,
            youngs_modulus=3.5e9,
            contact_reduction_mode=ContactReductionMode.REDUCE_ALL,
        ),
        friction_model=FrictionModelCfg(),
    )
    cube_support_contact: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        entity2=AssetMaterialRef(asset_name="support", material_name="GripSupportMaterial"),
        mode="create",
        # The temporary support permits lateral centering during grasp acquisition.
        parameters=ContactMaterialParametersCfg(friction_coefficient=0.0, restitution=0.0, youngs_modulus=3.5e9),
        friction_model=FrictionModelCfg(),
    )
    grip_sensor: GripSensorCfg = GripSensorCfg()


@configclass
class GripActionsCfg(ConfigBase):
    fingers: JointVelocityActionCfg = JointVelocityActionCfg(
        asset_name="gripper",
        joint_names=("finger_joint_1",),
        scale=-0.01,
        action_bounds=(-1, 1),
        clip={"finger_joint_1": (-0.01, 0.01)},
    )


@configclass
class GripPolicyCfg(ObservationGroupCfg):
    state: ObservationTermCfg = ObservationTermCfg(func=mdp.policy_observation)


@configclass
class GripObservationsCfg(ConfigBase):
    policy: GripPolicyCfg = GripPolicyCfg()


@configclass
class GripRewardsCfg(ConfigBase):
    retention: RewardTermCfg = RewardTermCfg(func=mdp.retained, weight=1.0)
    displacement: RewardTermCfg = RewardTermCfg(func=mdp.displacement_cost, weight=-1.0)
    slip: RewardTermCfg = RewardTermCfg(func=mdp.slip_cost, weight=-0.1)
    normal_force: RewardTermCfg = RewardTermCfg(func=mdp.normal_force_cost, weight=-0.01)
    excessive_force: RewardTermCfg = RewardTermCfg(func=mdp.excessive_force_cost, weight=-10000.0)
    drop: RewardTermCfg = RewardTermCfg(func=mdp.dropped, weight=-10000.0)


@configclass
class GripTerminationsCfg(ConfigBase):
    max_steps: TerminationTermCfg = TerminationTermCfg(func=mdp.time_out, time_out=True)
    drop: TerminationTermCfg = TerminationTermCfg(func=mdp.dropped)
    excessive_force: TerminationTermCfg = TerminationTermCfg(func=mdp.excessive_force)


@configclass
class GripEventsCfg(ConfigBase):
    prepare_grasp: EventTermCfg = EventTermCfg(func=mdp.prepare_grasp, mode="reset")


@configclass
class StableGripEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=0.002, headless=True, render_interval=0)
    decimation: int = 5
    scene: GripSceneCfg = GripSceneCfg()
    actions: GripActionsCfg = GripActionsCfg()
    observations: GripObservationsCfg = GripObservationsCfg()
    rewards: GripRewardsCfg = GripRewardsCfg()
    terminations: GripTerminationsCfg = GripTerminationsCfg()
    events: GripEventsCfg = GripEventsCfg()
    preparation: mdp.GraspPreparationCfg = mdp.GraspPreparationCfg()
    episode_seconds: float = 10.0
    drop_displacement: float = 0.04
    excessive_force: float = 50.0
    record_diagnostics: bool = False
    seed: int = 42

    @property
    def static_hold_force(self):
        mass = self.scene.cube.density
        if mass is None or mass <= 0:
            raise ValueError("Static hold prediction requires a positive cube density.")
        for dimension in self.scene.cube.size:
            mass *= dimension
        friction = self.scene.finger_cube_contact.parameters.friction_coefficient
        if not isinstance(friction, (float, int)) or friction <= 0:
            raise ValueError("Static hold prediction requires a positive isotropic friction coefficient.")
        gravity = abs(self.scene.gravity.z)
        if self.scene.gravity.x != 0 or self.scene.gravity.y != 0:
            raise ValueError("Static hold prediction assumes vertical gravity.")
        return mass * gravity / (2 * friction)

    def force_targets(self):
        return [1.1 * self.static_hold_force * 1.5**index for index in range(5)]

    def validate(self):
        super().validate()
        if abs(self.sim.dt * self.decimation - 0.01) > 1e-9:
            raise ValueError("Stable grip control period must be 0.01 seconds (100 Hz).")
        if min(self.episode_seconds, self.drop_displacement, self.excessive_force) <= 0:
            raise ValueError("Episode duration and termination thresholds must be positive.")
        # Keep asset/action contracts consistent after Hydra overrides.
        limit = self.scene.gripper.jaw_velocity_limit
        self.actions.fingers.scale = -limit
        self.actions.fingers.clip = {"finger_joint_1": (-limit, limit)}
        self.scene.gripper.motion.duration = self.episode_seconds


def configure_physics(
    cfg: StableGripEnvCfg, model: str, solve: str, iterations: int | None = None, force_iterative: bool = False
):
    solve_type = {
        "direct": agx.FrictionModel.DIRECT,
        "iterative": agx.FrictionModel.ITERATIVE,
        "split": agx.FrictionModel.SPLIT,
    }[solve]
    if model not in ("box", "cone"):
        raise ValueError("Contact model must be box or cone.")
    cfg.scene.finger_cube_contact.friction_model = FrictionModelCfg(
        model=agx.ScaleBoxFrictionModel,
        solve=solve_type,
        factory=cone_friction if model == "cone" else None,
        params={"solve": solve_type},
    )
    cfg.sim.solver = SolverCfg(
        force_iterative=force_iterative,
        resting_iterations=iterations,
        impact_iterations=iterations,
        dry_friction_iterations=iterations,
    )
