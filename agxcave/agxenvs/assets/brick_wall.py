from __future__ import annotations

from typing import TYPE_CHECKING

import agx
from agxcave.agxenvs.assets.rigid_body_collection import RigidBodyCollection

if TYPE_CHECKING:
    from .brick_wall_cfg import BrickWallCfg


class BrickWall(RigidBodyCollection):
    """RigidBodyCollection that spawns a staggered brick wall."""

    def __init__(self, cfg: BrickWallCfg):
        super().__init__(cfg)
        # TODO: can we have some utility that does this automagically?
        # NOTE: In the Cfg files we do not want to use agx stuff.
        # for example the agx.Vec3 etc. Because it will not be possible
        # to configure with the hydra and config files?
        # Also separate away AGX related stuff. But the implementation files
        # it must be ok. So then we can do this sort of copying?
    
    def _initialize_impl(self) -> None:
        self.cfg.rigid_bodies = self._build_brick_cfgs()
        super()._initialize_impl()

    def _build_brick_cfgs(self):
        cfgs = {}
        base_cfg = self.cfg.base_body_cfg()

        length, depth, height = self._axis_sizes()
        step_length = length + self.cfg.gap
        step_height = height + self.cfg.gap
        stagger_offset = self.cfg.stagger_fraction * length if self.cfg.stagger else 0.0

        for r in range(self.cfg.rows):
            offset = stagger_offset if (self.cfg.stagger and r % 2 == 1) else 0.0
            for c in range(self.cfg.cols):
                brick_cfg = base_cfg.copy()
                brick_cfg.name = f"brick_{r:03d}_{c:03d}"
                pos = self._make_position(r, c, step_length, step_height, offset)
                brick_cfg.init_state.pos = pos
                brick_cfg.init_state.rot = (1.0, 0.0, 0.0, 0.0)
                cfgs[brick_cfg.name] = brick_cfg

        return cfgs

    def _axis_sizes(self):
        length, depth, height = self.cfg.box_size
        return length, depth, height

    def _make_position(self, row, col, step_length, step_height, offset):
        ox, oy, oz = self.cfg.origin
        x = ox + col * step_length + offset
        y = oy
        z = oz + row * step_height
        return (x, y, z)

