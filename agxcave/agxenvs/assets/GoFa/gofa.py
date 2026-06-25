from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import agx
import agxOSG
import agxOpenPLX

from agxPythonModules.utils.environment import application, root

from agxcave.agxenvs.assets import KinematicChain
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
    kinematic_chain: KinematicChain

    def __init__(self, cfg: GoFaCfg):
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        opt_params = agxOpenPLX.OptParams().withModelName(self.cfg.model_name).withSignalQueues()
        self._openplx_result = application().loadOpenPlxFile(str(self.cfg.plx_cfg.model_path), root(), opt_params)
        self._assembly = self._openplx_result.assembly().get()  # type: ignore
        self.joint_interface = JointInterface(self)

        self.ref_body = self.get_rigid_body("base_link")
        if self.cfg.ee_frame_name is None:
            raise RuntimeError("GoFaCfg must define ee_frame_name.")
        self.ee_frame = self.get_observer_frame(self.cfg.ee_frame_name)
        assert self.cfg.kinematic_chain is not None
        self.kinematic_chain = KinematicChain(self, self.cfg.kinematic_chain)

        self._bodies = self._collect_bodies()
        self._constraints = self._collect_constraints()

        if self.cfg.init_state.joint_pos is not None:
            self.set_joint_positions(
                self.cfg.init_state.joint_pos,
                rebind=self.cfg.init_state.rebind,
            )
            self.joint_interface.set_position_target(self.cfg.init_state.joint_pos)
        self.set_root_pose(self.cfg.init_state.pos, self.cfg.init_state.rot)

        self._cache_body_transforms()
        self.materials = self._setup_materials()

    def reset(self) -> None:
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)

        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        if self.cfg.init_state.joint_pos is not None:
            self.joint_interface.set_position_target(self.cfg.init_state.joint_pos)

    def _setup_materials(self) -> dict[str, agx.Material]:
        if "ParallelGripper" not in self.cfg.model_name:
            return {}

        gripper_material = agx.Material(f"material_gripper_{self.cfg.model_name}")
        self.sim.add(gripper_material)
        apply_material(gripper_material, self.get_rigid_body("tool.right_finger"))
        apply_material(gripper_material, self.get_rigid_body("tool.left_finger"))
        return {"left_finger": gripper_material, "right_finger": gripper_material}
