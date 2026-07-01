from typing import TYPE_CHECKING
import agx
import agxOpenPLX
import agxOSG
import torch

from agxPythonModules.utils.environment import application, root
from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints
from agxcave.agxenvs.control import JointInterface

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.unitree.unitree_cfg import UnitreeH1Cfg


class UnitreeH1(Articulation):
    cfg: 'UnitreeH1Cfg'
    joint_interface: JointInterface

    def __init__(self, cfg):
        super().__init__(cfg)
        
    def _initialize_impl(self):
        # Load OpenPLX scene
        opt_params = agxOpenPLX.OptParams().withModelName(self.cfg.model_name).withSignalQueues()
        self._openplx_result = application().loadOpenPlxFile(str(self.cfg.plx_cfg.model_path), root(), opt_params)
        self._assembly = self._openplx_result.assembly().get()

        # Apply initial state from config
        self.set_root_pose(self.cfg.init_state.pos, self.cfg.init_state.rot)

        # Map the joints
        self.joint_interface = JointInterface(self)

        # Set reference body and cache constraints and bodies
        self.ref_body = self._assembly.getRigidBody(f"{self.cfg.model_name}.unitreeH1.pelvis")
        self._bodies = self._collect_bodies()
        self._constraints = self._collect_constraints()
        self._apply_visual_colors()
        
        # Native AGX caching: Save the actual RigidBody objects for the feet
        self.left_foot_body = None
        self.right_foot_body = None
        for rb in self._bodies:
            name = rb.getName()
            if name.endswith("left_ankle_link"):
                self.left_foot_body = rb
                self._register_foot_material(rb)
            elif name.endswith("right_ankle_link"):
                self.right_foot_body = rb
                self._register_foot_material(rb)

        # Takes a "snapshot" of the robot's initial pose so reset() can use it later
        self._cache_body_transforms()

    def _register_foot_material(self, body: agx.RigidBody) -> None:
        """Expose the OpenPLX foot collision material to agxcave contact-material configs."""
        for geometry in body.getGeometries():
            if not geometry.getEnableCollisions():
                continue

            material = geometry.getMaterial()
            if material is None:
                continue

            self.materials["UnitreeH1.FootMaterial"] = material
            return

        raise RuntimeError(f"No collision material found on foot body {body.getName()!r}")

    def _apply_visual_colors(self) -> None:
        """Override imported URDF visual colors for better command-play readability."""
        body_color = self.cfg.visual_body_color
        logo_color = self.cfg.visual_logo_color
        if body_color is None and logo_color is None:
            return

        for body in self._bodies:
            color = logo_color if "logo_link" in body.getName() else body_color
            if color is None:
                continue

            rgba = agx.Vec4f(color[0], color[1], color[2], 1.0)
            for geometry in body.getGeometries():
                node = agxOSG.findGeometryNode(geometry, root())
                if node:
                    agxOSG.setDiffuseColor(node, rgba)

 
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

        # 4. Zero out effort and velocity (we want it to start still)
        zero_targets = dict.fromkeys(self.joint_interface.controllers, 0.0)
        self.joint_interface.set_effort_target(zero_targets)
        self.joint_interface.set_velocity_target(zero_targets)
        
        # 5. Dynamically pull the rest pose from the config
        rest_pose = self.cfg.joint_positions
        initial_positions = {k: rest_pose[k] for k in self.joint_interface.controllers if k in rest_pose}
        self.joint_interface.set_position_target(initial_positions)     
        
        # 6. Reset the internal state of the controllers
        self.joint_interface.reset()
