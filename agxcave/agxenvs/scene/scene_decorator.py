from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple, Sequence
import numpy as np

import agx
import agxRender
from agxPythonModules.utils.environment import application

if TYPE_CHECKING:
    import agxOSG
    from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg


@dataclass(frozen=True)
class StepContext:
    """Keep only what the overlay needs, in insertion order."""

    actions: Sequence[Tuple[str, Sequence[float]]] | None = None
    observations: Sequence[Tuple[str, Sequence[float]]] | None = None
    rewards: Sequence[Tuple[str, Sequence[float]]] | None = None
    info: Sequence[str] | None = None


class SceneDecorator:
    def __init__(self, cfg: SceneDecoratorCfg):
        self.cfg = cfg
        self.app = application()
        self.sd: agxOSG.SceneDecorator = self.app.getSceneDecorator()

        self.sd.setBackgroundColor(agx.Vec4f(*self.cfg.background_colour))
        self.sd.setEnableLogo(self.cfg.enable_logo)
        if self.cfg.enable_shader_state is not None:
            self.sd.setEnableShaderState(self.cfg.enable_shader_state)
        # Since shader state is not explicitly disabled, enable it for skybox.
        elif self.cfg.sky_box is not None:
            self.sd.setEnableShaderState(True)

        self.sd.setEnableShadows(self.cfg.enable_shadows)
        self.sd.setShadowMethod(self.cfg.shadow_method)
        self.sd.setFontSize(self.cfg.font_size)

        if self.cfg.sky_box is not None and self.sd.getEnableShaderState():
            skybox_cls = self.cfg.sky_box.class_type
            skybox_cls(self.cfg.sky_box)

        # simple colors
        self.c_header = agxRender.Color.OrangeRed().asVec4f()
        self.c_act = agxRender.Color.OrangeRed().asVec4f()
        self.c_obs = agxRender.Color.OrangeRed().asVec4f()
        self.c_rew = agxRender.Color.OrangeRed().asVec4f()
        self.c_info = agxRender.Color.OrangeRed().asVec4f()

        self._max_rows = getattr(self.cfg, "max_rows", 24)

    def _fmt(self, name: str, vals: np.ndarray, prec: int = 3) -> str:
        if vals.ndim == 1:
            return f"{name}: " + " ".join(f"{v:.{prec}f}" for v in vals)
        return f"{name}: array w/ shape: {vals.shape}"

    def on_context(self, ctx: StepContext) -> None:
        """Render HUD sections: info, actions, observations."""
        row = 0
        sep = "-" * 50

        def write_block(start_row: int, lines: list[str], color) -> int:
            """Write a block at start_row and return how many rows to advance."""
            if not lines:
                return 0
            self.sd.setText(start_row, "\n".join(lines), color)
            return len(lines) // 2 + 1

        # Info (e.g., teleop)
        if ctx.info:
            row += write_block(row, list(ctx.info), self.c_info)

        # Actions
        if self.cfg.actions_to_screen and ctx.actions:
            act_lns = ["Actions", sep, *(self._fmt(name, np.array(v)) for name, v in ctx.actions)]
            row += write_block(row, act_lns, self.c_act)

        # Observations
        if self.cfg.observations_to_screen and ctx.observations:
            obs_lns = [
                "Observations",
                sep,
                *(self._fmt(name, np.array(v)) for name, v in ctx.observations),
            ]
            row += write_block(row, obs_lns, self.c_obs)

        # rewards
        if self.cfg.rewards_to_screen and ctx.rewards:
            obs_lns = ["Rewards", sep, *(self._fmt(name, np.array(v)) for name, v in ctx.rewards)]
            row += write_block(row, obs_lns, self.c_rew)

        # Clear remaining rows so old text doesn't linger
        for r in range(row, self._max_rows):
            self.sd.setText(r, "", self.c_header)
