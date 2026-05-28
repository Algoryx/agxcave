from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import agx
import agxModel
import agxOpenPLX
import numpy as np

from agxPythonModules.utils.environment import application, root

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints
from agxcave.agxenvs.scene.materials.material import apply_material
from agxcave.agxenvs.control import JointInterface

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.GoFa.gofa_cfg import GoFaCfg


logger = logging.getLogger(__name__)


class GoFa(Articulation):
    """ABB GoFa articulation backed by bundled OpenPLX models."""

    cfg: GoFaCfg
    joint_interface: JointInterface
    ee_frame: agx.ObserverFrame
    ee_body: agx.RigidBody
    kinematic_chain: agxModel.SerialKinematicChain

    def __init__(self, cfg: GoFaCfg):
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        opt_params = agxOpenPLX.OptParams().withModelName(self.cfg.plx_model_name)
        self._openplx_result = application().loadOpenPlxFile(str(self.cfg.plx_cfg.model_path), root(), opt_params)
        self._assembly = self._openplx_result.assembly().get()  # type: ignore
        self.joint_interface = JointInterface(self)

        self.ref_body = self._require_body("base_link")
        self.ee_body = self._require_body(self.cfg.ee_body_name)

        self.ee_frame = self._create_ee_frame(self.ee_body)
        self.kinematic_chain = self._create_chain(
            self.ref_body,
            self.ee_body,
            self._ee_offset_matrix(),
        )

        self._bodies = self._collect_bodies()
        self._constraints = self._collect_constraints()

        if self.cfg.init_state.joint_pos is not None:
            self.set_joint_positions(
                self.cfg.init_state.joint_pos,
                rebind=self.cfg.init_state.rebind,
            )
        self._apply_default_targets()
        self.set_root_pose(self.cfg.init_state.pos, self.cfg.init_state.rot)

        self.cache_body_transforms()
        self.materials = self._setup_materials()

    def reset(self) -> None:
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)

        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        self._apply_default_targets()

    def _apply_default_targets(self) -> None:
        if self.cfg.control_mode == "position" and self.cfg.init_state.joint_pos is not None:
            self.joint_interface.set_position_target(self.cfg.init_state.joint_pos)
            return

        zeros = dict.fromkeys(self.joint_interface.controllers, 0.0)
        if self.cfg.control_mode == "velocity":
            self.joint_interface.set_velocity_target(zeros)
            return

        self.joint_interface.set_effort_target(zeros)

    def _setup_materials(self) -> dict[str, agx.Material]:
        materials: dict[str, agx.Material] = {}
        finger_bodies = {
            "left_finger": self._get_body("tool.left_finger"),
            "right_finger": self._get_body("tool.right_finger"),
        }

        for name, body in finger_bodies.items():
            if body is None:
                continue
            material = agx.Material(f"material_{name}_{self.cfg.plx_model_name}")
            self.sim.add(material)
            apply_material(material, body)
            materials[name] = material

        return materials

    def _create_ee_frame(
        self,
        ee_body: agx.RigidBody,
        name: str = "ee_frame",
    ) -> agx.ObserverFrame:
        frame = agx.ObserverFrame(name, ee_body, self._ee_offset_matrix())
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
            raise RuntimeError("Failed to create GoFa kinematic chain.")
        return chain

    def _ee_offset_matrix(self) -> agx.AffineMatrix4x4:
        return agx.AffineMatrix4x4.translate(agx.Vec3(*self.cfg.ee_offset))

    def _require_body(self, body_name: str) -> agx.RigidBody:
        body = self._get_body(body_name)
        if body is None:
            raise RuntimeError(
                f"Rigid body {body_name!r} was not found in GoFa model {self.cfg.plx_model_name!r}."
            )
        return body

    def _get_body(self, body_name: str) -> agx.RigidBody | None:
        return self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.{body_name}")  # type: ignore

    def get_joint_names(self) -> list[str]:
        return list(self.cfg.joint_names)

    def get_joint_positions(self, joint_names: Sequence[str] | None = None) -> np.ndarray:
        names = tuple(joint_names or self.cfg.joint_names)
        return np.array([self.joint_interface.position(name) for name in names], dtype=float)

    def get_joint_velocities(self, joint_names: Sequence[str] | None = None) -> np.ndarray:
        names = tuple(joint_names or self.cfg.joint_names)
        return np.array([self.joint_interface.velocity(name) for name in names], dtype=float)

    def set_joint_positions(
        self,
        joint_positions: dict[str, float] | Iterable[float],
        rebind: bool = False,
    ) -> None:
        if isinstance(joint_positions, dict):
            super().set_joint_positions(joint_positions, rebind=rebind)
            return
        targets = {name: float(value) for name, value in zip(self.cfg.joint_names, joint_positions)}
        super().set_joint_positions(targets, rebind=rebind)

    def set_joint_velocities(
        self,
        joint_velocities: dict[str, float] | Iterable[float],
    ) -> None:
        if isinstance(joint_velocities, dict):
            self.joint_interface.set_velocity_target(joint_velocities)
            return
        targets = {name: float(value) for name, value in zip(self.cfg.joint_names, joint_velocities)}
        self.joint_interface.set_velocity_target(targets)

    def set_joint_torques(
        self,
        joint_torques: dict[str, float] | Iterable[float],
    ) -> None:
        if isinstance(joint_torques, dict):
            self.joint_interface.set_effort_target(joint_torques)
            return
        targets = {name: float(value) for name, value in zip(self.cfg.joint_names, joint_torques)}
        self.joint_interface.set_effort_target(targets)

    def get_tt_pose(self) -> agx.AffineMatrix4x4:
        return self.ee_frame.getLocalMatrix()

    def rotate_around_base(self, alpha: float) -> None:
        base_pose = self.ref_body.getFrame().getMatrix()
        translation = base_pose.getTranslate()
        rotation = agx.AffineMatrix4x4.rotate(alpha, agx.Vec3(0, 0, 1))
        rotation.setTranslate(translation)
        self._assembly.getFrame().setMatrix(rotation)

    def enable_motors(self, enable: bool) -> None:
        for joint in self.joint_interface.actuated_joints.values():
            actuator = joint.constraints.actuator
            if actuator is not None and hasattr(actuator, "setEnable"):
                actuator.setEnable(enable)

    def enable_locks(self, enable: bool) -> None:
        self.joint_interface.lock_joints(self.cfg.joint_names, enable)
