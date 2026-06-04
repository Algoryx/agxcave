from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import agx
import agxModel
import agxOpenPLX

from agxPythonModules.utils.environment import application, root

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints
from agxcave.agxenvs.scene.materials.material import apply_material
from agxcave.agxenvs.control import JointInterface

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.Franka.franka_cfg import FrankaPandaCfg


logger = logging.getLogger(__name__)


class FrankaPanda(Articulation):
    """Minimal Franka Panda articulation backed by an OpenPLX model."""

    cfg: FrankaPandaCfg
    joint_interface: JointInterface
    materials: dict[str, agx.Material]
    ee_frame: agx.ObserverFrame
    panda_hand: agx.RigidBody
    left_finger: agx.RigidBody
    right_finger: agx.RigidBody
    kinematic_chain: agxModel.SerialKinematicChain

    EE_OFFSET: agx.AffineMatrix4x4 = agx.AffineMatrix4x4.translate(agx.Vec3(0.0, 0.0, 0.1034))

    def __init__(self, cfg: FrankaPandaCfg):
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        opt_params = agxOpenPLX.OptParams().withModelName(self.cfg.plx_model_name).withSignalQueues()
        self._openplx_result = application().loadOpenPlxFile(str(self.cfg.plx_cfg.model_path), root(), opt_params)
        self._assembly = self._openplx_result.assembly().get()  # type: ignore
        self.joint_interface = JointInterface(self)

        self.ref_body = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.panda_link0")  # type: ignore
        self.panda_hand = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.panda_hand")  # type: ignore
        self.right_finger = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.panda_rightfinger")  # type: ignore
        self.left_finger = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.panda_leftfinger")  # type: ignore

        # set up end-effector frame and kinematic chain
        self.ee_frame = self._create_ee_frame(self.panda_hand)
        self.kinematic_chain = self._create_chain(
            self.ref_body,
            self.panda_hand,
            FrankaPanda.EE_OFFSET,
        )

        self._bodies = self._collect_bodies()
        self._constraints = self._collect_constraints()

        if self.cfg.init_state.joint_pos is not None:
            self.set_joint_positions(
                self.cfg.init_state.joint_pos,
                rebind=self.cfg.init_state.rebind,
            )
            self.joint_interface.set_position_target(self.cfg.init_state.joint_pos)
            self.joint_interface.set_velocity_target(dict.fromkeys(self.joint_interface.controllers, 0.0))
        self.set_root_pose(self.cfg.init_state.pos, self.cfg.init_state.rot)

        self.cache_body_transforms()
        self.materials = self._setup_materials()

    def reset(self) -> None:
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)

        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        if self.cfg.init_state.joint_pos is not None:
            self.joint_interface.set_position_target(self.cfg.init_state.joint_pos)
        self.joint_interface.set_velocity_target(dict.fromkeys(self.joint_interface.controllers, 0.0))

    def _setup_materials(self) -> dict[str, agx.Material]:
        gripper_material = agx.Material(f"material_gripper_{self.cfg.plx_model_name}")
        self.sim.add(gripper_material)
        apply_material(gripper_material, self.right_finger)  # type: ignore
        apply_material(gripper_material, self.left_finger)  # type: ignore
        return {"left_finger": gripper_material, "right_finger": gripper_material}

    def _create_ee_frame(
        self,
        ee_body: agx.RigidBody,
        name: str = "ee_frame",
    ) -> agx.ObserverFrame:
        frame = agx.ObserverFrame(name, ee_body, FrankaPanda.EE_OFFSET)
        self.sim.add(frame)
        return frame

    def _create_chain(
        self,
        base: agx.RigidBody,
        end: agx.RigidBody,
        ee_offset: agx.AffineMatrix4x4 | None = None,
    ) -> agxModel.SerialKinematicChain:
        ee_offset = ee_offset if ee_offset is not None else agx.AffineMatrix4x4()
        chain = agxModel.SerialKinematicChain(self.sim, base, end, ee_offset)
        if not chain.isValid():
            raise RuntimeError("Failed to create Panda kinematic chain.")
        return chain
