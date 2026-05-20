from agxcave.agxenvs.assets.articulation import Articulation
from agxPythonModules.utils.environment import application, root
from agxcave.agxenvs.control import JointInterface
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints

from typing import TYPE_CHECKING
import torch

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.unitree.unitree_cfg import UnitreeH1Cfg

class UnitreeH1(Articulation):
    cfg: 'UnitreeH1Cfg'
    joint_interface: JointInterface

    def __init__(self, cfg):
        super().__init__(cfg)
        
    def _initialize_impl(self):
        # 1. Load OpenPLX scene
        self._openplx_result = application().loadOpenPlxFile(str(self.cfg.plx_cfg.model_path), root())
        self._assembly = self._openplx_result.assembly().get()

        # apply initial state from config
        self.set_root_pose(self.cfg.init_state.pos, self.cfg.init_state.rot)

        # 2. Map the joints
        self.joint_interface = JointInterface(self)

        # # 3. SET Kp AND Kd (STIFFNESS AND DAMPING) 
        # kp_dict = {
        #     'left_hip_yaw_joint': 150.0,
        #     'left_hip_roll_joint': 150.0,
        #     'left_hip_pitch_joint': 150.0,
        #     'left_knee_joint': 200.0,
        #     'left_ankle_joint': 40.0,
        #     'right_hip_yaw_joint': 150.0,
        #     'right_hip_roll_joint': 150.0,
        #     'right_hip_pitch_joint': 150.0,
        #     'right_knee_joint': 200.0,
        #     'right_ankle_joint': 40.0,
        #     'torso_joint': 300.0,
        #     'left_shoulder_pitch_joint': 150.0,
        #     'left_shoulder_roll_joint': 150.0,
        #     'left_shoulder_yaw_joint': 150.0,
        #     'left_elbow_joint': 100.0,
        #     'right_shoulder_pitch_joint': 150.0,
        #     'right_shoulder_roll_joint': 150.0,
        #     'right_shoulder_yaw_joint': 150.0,
        #     'right_elbow_joint': 100.0
        # }

        # kd_dict = {
        #     'left_hip_yaw_joint': 2.0,
        #     'left_hip_roll_joint': 2.0,
        #     'left_hip_pitch_joint': 2.0,
        #     'left_knee_joint': 4.0,
        #     'left_ankle_joint': 2.0,
        #     'right_hip_yaw_joint': 2.0,
        #     'right_hip_roll_joint': 2.0,
        #     'right_hip_pitch_joint': 2.0,
        #     'right_knee_joint': 4.0,
        #     'right_ankle_joint': 2.0,
        #     'torso_joint': 6.0,
        #     'left_shoulder_pitch_joint': 2.0,
        #     'left_shoulder_roll_joint': 2.0,
        #     'left_shoulder_yaw_joint': 2.0,
        #     'left_elbow_joint': 2.0,
        #     'right_shoulder_pitch_joint': 2.0,
        #     'right_shoulder_roll_joint': 2.0,
        #     'right_shoulder_yaw_joint': 2.0,
        #     'right_elbow_joint': 2.0
        # }

        # import agxUtil # Required for the Kp/Kd conversion

        # # 4. Inject them directly into the AGX C++ Constraints!
        # for c in self._constraints:
        #     name = c.getName()
        #     for joint_name in self.cfg.joint_names:
        #         # Match the constraint name (e.g., "Scene...unitreeH1.left_knee_joint")
        #         if name.endswith(joint_name):
        #             # Cast the generic constraint to an AGX Hinge
        #             hinge = c.asHinge()
        #             if hinge:
        #                 # The Lock1D IS the Position Controller in AGX
        #                 lock = hinge.getLock1D()
        #                 lock.setEnable(True)
                        
        #                 kp = kp_dict[joint_name]
        #                 kd = kd_dict[joint_name]
                        
        #                 # Convert Kp and Kd into AGX Spook parameters
        #                 compliance = agxUtil.convertSpringConstantToCompliance(kp)
        #                 spook_damping = agxUtil.convertDampingCoefficientToSpookDamping(kd, kp)
                        
        #                 # Apply them to the C++ controller
        #                 lock.getRegularizationParameters().setCompliance(compliance)
        #                 lock.getRegularizationParameters().setDamping(spook_damping)

        # 5. Set reference body and cache constraints and bodies
        self.ref_body = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.unitreeH1.pelvis")
        self._bodies = self._collect_bodies()
        self._constraints = self._collect_constraints()
        
        # 6. Native AGX caching: Save the actual RigidBody objects for the feet
        self.left_foot_body = None
        self.right_foot_body = None
        for rb in self._bodies:
            name = rb.getName()
            if name.endswith("left_ankle_link"):
                self.left_foot_body = rb
            elif name.endswith("right_ankle_link"):
                self.right_foot_body = rb

        # Takes a "snapshot" of the robot's initial pose so reset() can use it later!
        self.cache_body_transforms()

    # @property: Turns a method into a property that can be accessed like a variable. This is useful for things that are conceptually attributes but require some computation to retrieve. 
    @property
    def foot_positions(self):
        """Helper function: Returns the XYZ world coordinates of both feet."""
        if not self.left_foot_body or not self.right_foot_body:
            return None
            
        left_pos = self.left_foot_body.getPosition()
        right_pos = self.right_foot_body.getPosition()
        
        # We wrap it in a Tensor shaped (1, 2, 3) -> [Batch, Feet, XYZ] for the Reward Manager
        return torch.tensor([
            [
                [left_pos.x(), left_pos.y(), left_pos.z()],
                [right_pos.x(), right_pos.y(), right_pos.z()]
            ]
        ], dtype=torch.float32)
    

    def reset(self):
        """
        Instantly teleports the robot back to its initial rest pose and 
        zeroes out all velocities and controller targets.
        """
        # 1. Reset all rigid bodies to their initial transforms and zero their velocities
        reset_bodies(self._bodies, self._body_transforms)
        
        # 2. Reset all joints/constraints to their initial states
        reset_constraints(self._constraints, rebind=False)

        # 3. Restore the assembly's root pose (the whole robot's position in the world)
        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        # 4. Zero out EFFORT and VELOCITY (we want it to start still)
        zero_targets = dict.fromkeys(self.joint_interface.controllers, 0.0)
        self.joint_interface.set_effort_target(zero_targets)
        self.joint_interface.set_velocity_target(zero_targets)
        
        # 5. Dynamically pull the rest pose from the config
        rest_pose = self.cfg.joint_positions
        initial_positions = {k: rest_pose[k] for k in self.joint_interface.controllers if k in rest_pose}
        self.joint_interface.set_position_target(initial_positions)     
        
        # 5. Reset the internal state of the controllers
        self.joint_interface.reset()        



# def reset(self):
#         """
#         Instantly teleports the robot back to its initial rest pose and 
#         zeroes out all velocities and controller targets.
#         """
#         # 1. Reset all rigid bodies to their initial transforms and zero their velocities
#         reset_bodies(self._bodies, self._body_transforms)
        
#         # 2. Reset all joints/constraints to their initial states
#         reset_constraints(self._constraints, rebind=False)

#         # 3. Restore the assembly's root pose (the whole robot's position in the world)
#         self._assembly.setPosition(self._assembly_transform.getTranslate())
#         self._assembly.setRotation(self._assembly_transform.getRotate())

#         # 4. Zero out EFFORT and VELOCITY (we want it to start still)
#         zero_targets = dict.fromkeys(self.joint_interface.controllers, 0.0)
#         self.joint_interface.set_effort_target(zero_targets)
#         self.joint_interface.set_velocity_target(zero_targets)

#         # THE FIX: Set POSITION targets to the actual resting pose!
#         rest_pose = {
#             'unitreeH1.left_hip_yaw_joint': 0.0,
#             'unitreeH1.left_hip_roll_joint': 0.0,
#             'unitreeH1.left_hip_pitch_joint': -0.1,
#             'unitreeH1.left_knee_joint': 0.3,
#             'unitreeH1.left_ankle_joint': -0.2,
#             'unitreeH1.right_hip_yaw_joint': 0.0,
#             'unitreeH1.right_hip_roll_joint': 0.0,
#             'unitreeH1.right_hip_pitch_joint': -0.1,
#             'unitreeH1.right_knee_joint': 0.3,
#             'unitreeH1.right_ankle_joint': -0.2,
#             'unitreeH1.torso_joint': 0.0,
#             'unitreeH1.left_shoulder_pitch_joint': 0.0,
#             'unitreeH1.left_shoulder_roll_joint': 0.0,
#             'unitreeH1.left_shoulder_yaw_joint': 0.0,
#             'unitreeH1.left_elbow_joint': 1.2,
#             'unitreeH1.right_shoulder_pitch_joint': 0.0,
#             'unitreeH1.right_shoulder_roll_joint': 0.0,
#             'unitreeH1.right_shoulder_yaw_joint': 0.0,
#             'unitreeH1.right_elbow_joint': 1.2,
#         }
        
#         # Apply the resting pose only to the joints that actually have controllers
#         initial_positions = {k: rest_pose[k] for k in self.joint_interface.controllers if k in rest_pose}
#         self.joint_interface.set_position_target(initial_positions)
        
#         # 5. Reset the internal state of the controllers
#         self.joint_interface.reset()        



        
    # def reset(self):
    #     """
    #     Instantly teleports the robot back to its initial rest pose and 
    #     zeroes out all velocities and controller targets.
    #     """
    #     # 1. Reset all rigid bodies to their initial transforms and zero their velocities
    #     reset_bodies(self._bodies, self._body_transforms)
        
    #     # 2. Reset all joints/constraints to their initial states
    #     reset_constraints(self._constraints, rebind=False)

    #     # 3. Restore the assembly's root pose (the whole robot's position in the world)
    #     self._assembly.setPosition(self._assembly_transform.getTranslate())
    #     self._assembly.setRotation(self._assembly_transform.getRotate())

    #     # 4. Zero out all signal targets so the PD controllers don't hold old commands
    #     empty_targets = dict.fromkeys(self.joint_interface.controllers, 0.0)
    #     self.joint_interface.set_effort_target(empty_targets)
    #     self.joint_interface.set_velocity_target(empty_targets)
    #     self.joint_interface.set_position_target(empty_targets)
        
    #     # 5. Reset the internal state of the controllers
    #     self.joint_interface.reset()
