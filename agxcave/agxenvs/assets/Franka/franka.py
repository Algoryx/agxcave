from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import agx

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.scene.materials.material import apply_material

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.Franka.franka_cfg import FrankaPandaCfg


logger = logging.getLogger(__name__)


class FrankaPanda(Articulation):
    """Minimal Franka Panda articulation backed by an OpenPLX model."""

    cfg: FrankaPandaCfg
    materials: dict[str, agx.Material]
    ee_frame: agx.ObserverFrame
    panda_hand: agx.RigidBody
    left_finger: agx.RigidBody
    right_finger: agx.RigidBody

    def __init__(self, cfg: FrankaPandaCfg):
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.panda_hand = self.get_rigid_body("panda_hand")
        self.right_finger = self.get_rigid_body("panda_rightfinger")
        self.left_finger = self.get_rigid_body("panda_leftfinger")

        self.ee_frame = self.get_observer_frame("panda_hand.ee_frame")

        self.materials = self._setup_materials()

    def _setup_materials(self) -> dict[str, agx.Material]:
        gripper_material = agx.Material(f"material_gripper_{self.cfg.model_name}")
        self.sim.add(gripper_material)
        apply_material(gripper_material, self.right_finger)  # type: ignore
        apply_material(gripper_material, self.left_finger)  # type: ignore
        return {"left_finger": gripper_material, "right_finger": gripper_material}
