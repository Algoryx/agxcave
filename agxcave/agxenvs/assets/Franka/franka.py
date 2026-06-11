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

        self.panda_hand = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.panda_hand")  # type: ignore
        self.right_finger = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.panda_rightfinger")  # type: ignore
        self.left_finger = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.panda_leftfinger")  # type: ignore

        self.ee_frame = self.sim.getObserverFrame(f"{self.cfg.plx_model_name}.panda_hand.ee_frame")  # type: ignore
        if self.ee_frame is None:
            raise RuntimeError("Observer frame, ee_frame, for panda hand not found in simulation.")

        self.materials = self._setup_materials()

    def _setup_materials(self) -> dict[str, agx.Material]:
        gripper_material = agx.Material(f"material_gripper_{self.cfg.model_name}")
        self.sim.add(gripper_material)
        apply_material(gripper_material, self.right_finger)  # type: ignore
        apply_material(gripper_material, self.left_finger)  # type: ignore
        return {"left_finger": gripper_material, "right_finger": gripper_material}
