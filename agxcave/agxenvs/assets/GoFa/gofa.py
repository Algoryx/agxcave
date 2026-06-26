from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import agx

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.scene.materials.material import apply_material

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.GoFa.gofa_cfg import GoFaCfg


logger = logging.getLogger(__name__)


class GoFa(Articulation):
    """ABB GoFa articulation backed by bundled OpenPLX models."""

    cfg: GoFaCfg

    def __init__(self, cfg: GoFaCfg):
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        self.materials = self._setup_materials()

    def _setup_materials(self) -> dict[str, agx.Material]:
        if "ParallelGripper" not in self.cfg.model_name:
            return {}

        gripper_material = agx.Material(f"material_gripper_{self.cfg.model_name}")
        self.sim.add(gripper_material)
        apply_material(gripper_material, self.get_rigid_body("tool.right_finger"))
        apply_material(gripper_material, self.get_rigid_body("tool.left_finger"))
        return {"left_finger": gripper_material, "right_finger": gripper_material}
