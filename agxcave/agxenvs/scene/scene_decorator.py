from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple, Sequence
import numpy as np

import agx
import agxRender

if TYPE_CHECKING:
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
        agxRender.setEnableLogo(self.cfg.enable_logo)
        agxRender.setEnableShadows(self.cfg.enable_shadows)
        agxRender.setEnableEyeAdaption(False)
        agxRender.setExposure(self.cfg.exposure)

        if self.cfg.sky_box is not None:
            # An explicit background color overrides the renderer sky/environment map.
            agxRender.resetBackground()
            skybox_cls = self.cfg.sky_box.class_type
            skybox_cls(self.cfg.sky_box)
        else:
            sun = agxRender.getDefaultSunLight()
            agxRender.setLightDirection(sun, agx.Vec3f(*self.cfg.sun_direction).normal())
            agxRender.setLightColor(sun, agx.Vec4f(1.0, 0.96, 0.88, 1.0))
            agxRender.setLightIntensity(sun, self.cfg.sun_intensity)
            # A background color does not light PBR materials. Supply ambient light
            # and reflections, as in agxRender's outdoor excavator examples.
            if self.cfg.environment_map is None:
                agxRender.removeEnvironmentMap()
            else:
                if not agxRender.setEnvironmentMap(self.cfg.environment_map):
                    raise RuntimeError(f"agxRender could not load environment map: {self.cfg.environment_map}")
                agxRender.setEnvironmentMapIntensity(self.cfg.environment_map_intensity)
            agxRender.setBackgroundColor(agx.Vec4f(*self.cfg.background_colour))

        # simple colors
        self.c_header = agx.Vec4f(1.0, 0.27, 0.0, 1.0)
        self.c_act = agx.Vec4f(1.0, 0.27, 0.0, 1.0)
        self.c_obs = agx.Vec4f(1.0, 0.27, 0.0, 1.0)
        self.c_rew = agx.Vec4f(1.0, 0.27, 0.0, 1.0)
        self.c_info = agx.Vec4f(1.0, 0.27, 0.0, 1.0)
        self._hud = agxRender.createHudText("", agx.Vec2f(0.02, 0.02), self.cfg.font_size, self.c_header)

    def _fmt(self, name: str, vals: np.ndarray, prec: int = 3) -> str:
        if vals.ndim == 1:
            return f"{name}: " + " ".join(f"{v:.{prec}f}" for v in vals)
        return f"{name}: array w/ shape: {vals.shape}"

    def on_context(self, ctx: StepContext) -> None:
        """Render HUD sections: info, actions, observations."""
        sep = "-" * 50
        lines: list[str] = []

        # Info (e.g., teleop)
        if ctx.info:
            lines.extend(ctx.info)

        # Actions
        if self.cfg.actions_to_screen and ctx.actions:
            act_lns = ["Actions", sep, *(self._fmt(name, np.array(v)) for name, v in ctx.actions)]
            lines.extend(act_lns)

        # Observations
        if self.cfg.observations_to_screen and ctx.observations:
            obs_lns = [
                "Observations",
                sep,
                *(self._fmt(name, np.array(v)) for name, v in ctx.observations),
            ]
            lines.extend(obs_lns)

        # rewards
        if self.cfg.rewards_to_screen and ctx.rewards:
            obs_lns = ["Rewards", sep, *(self._fmt(name, np.array(v)) for name, v in ctx.rewards)]
            lines.extend(obs_lns)

        agxRender.setHudText(self._hud, "\n".join(lines))
