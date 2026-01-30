from __future__ import annotations

from typing import TYPE_CHECKING

from agxcave.agxenvs.assets.rigid_body_collection import RigidBodyCollection

if TYPE_CHECKING:
    from .brick_wall_cfg import BrickWallCfg


class BrickWall(RigidBodyCollection):
    """RigidBodyCollection that spawns a staggered brick wall."""

    def __init__(self, cfg: BrickWallCfg):
        super().__init__(cfg)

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
        sx, sy, sz = self.cfg.box_size
        if self.cfg.wall_axis == "x":
            length = sx
            depth = sy
        else:
            length = sy
            depth = sx

        if self.cfg.up_axis == "z":
            height = sz
        elif self.cfg.up_axis == "y":
            height = sy
        else:
            height = sx

        return length, depth, height

    def _make_position(self, row, col, step_length, step_height, offset):
        ox, oy, oz = self.cfg.origin

        if self.cfg.wall_axis == "x":
            x = ox + col * step_length + offset
            y = oy
        else:
            x = ox
            y = oy + col * step_length + offset

        if self.cfg.up_axis == "z":
            z = oz + row * step_height
        elif self.cfg.up_axis == "y":
            y = oy + row * step_height
            z = oz
        else:
            x = ox + row * step_height
            z = oz

        return (x, y, z)

