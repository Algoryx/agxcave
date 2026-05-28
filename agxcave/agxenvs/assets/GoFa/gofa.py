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
            raise RuntimeError(f"Rigid body {body_name!r} was not found in GoFa model {self.cfg.plx_model_name!r}.")
        return body

    def _get_body(self, body_name: str) -> agx.RigidBody | None:
        return self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.{body_name}")  # type: ignore
