from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple, Sequence
import numpy as np

import agx
import agxRender

from agxcave.agxenvs.utils.cleanup import CleanupStack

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
        self._lights: dict[str, agxRender.LightHandle] = {}
        agxRender.setEnableLogo(self.cfg.enable_logo)
        agxRender.setEnableShadows(self.cfg.enable_shadows)
        agxRender.setEnableEyeAdaption(self.cfg.enable_eye_adaption)
        agxRender.setExposure(self.cfg.exposure)
        self._configure_render_settings()

        sun = agxRender.getDefaultSunLight()
        agxRender.setLightDirection(sun, agx.Vec3f(*self.cfg.sun_direction).normal())
        agxRender.setLightColor(sun, agx.Vec4f(*self.cfg.sun_color))
        agxRender.setLightIntensity(sun, self.cfg.sun_intensity)
        with CleanupStack() as cleanup:
            cleanup.callback(self._lights.clear)
            for name, light in self.cfg.rectangular_lights.items():
                handle = agxRender.createRectangularLight(
                    agx.Vec3f(*light.position),
                    agx.Vec3f(*light.normal).normal(),
                    agx.Vec3f(*light.right).normal(),
                    light.width,
                    light.height,
                    agx.Vec4f(*light.color),
                    light.intensity,
                )
                cleanup.callback(agxRender.destroyLight, handle)
                self._lights[name] = handle

            if self.cfg.sky_box is not None:
                # An explicit background color overrides the renderer sky/environment map.
                agxRender.resetBackground()
                skybox_cls = self.cfg.sky_box.class_type
                skybox_cls(self.cfg.sky_box)
            else:
                # Ambient environment lighting is optional behind the solid background.
                if self.cfg.environment_map is None:
                    agxRender.removeEnvironmentMap()
                else:
                    if not agxRender.setEnvironmentMap(self.cfg.environment_map):
                        raise RuntimeError(f"agxRender could not load environment map: {self.cfg.environment_map}")
                agxRender.setBackgroundColor(agx.Vec4f(*self.cfg.background_colour))

            # Removing the map leaves the previous intensity active on the procedural sky.
            agxRender.setEnvironmentMapIntensity(self.cfg.environment_map_intensity)

            # simple colors
            self.c_header = agx.Color.OrangeRed()
            self.c_act = agx.Color.OrangeRed()
            self.c_obs = agx.Color.OrangeRed()
            self.c_rew = agx.Color.OrangeRed()
            self.c_info = agx.Color.OrangeRed()
            self._hud = agxRender.createHudText("", agx.Vec2f(0.02, 0.02), self.cfg.font_size, self.c_header)
            cleanup.callback(agxRender.destroyHudText, self._hud)
            # Transfer cleanup callbacks to a new stack so that they don't automatically run at the end of this block.
            # This clean stack is later used to close all reasources.
            self._cleanup = cleanup.pop_all()

    def close(self) -> None:
        self._cleanup.close()

    def _configure_render_settings(self) -> None:
        """Apply all configured renderer effects explicitly for this scene."""
        for enabled, setter in (
            (self.cfg.enable_bloom, agxRender.setEnableBloom),
            (self.cfg.enable_fog, agxRender.setEnableFog),
            (self.cfg.enable_ssgi, agxRender.setEnableSSGI),
            (self.cfg.enable_ssr, agxRender.setEnableSSR),
            (self.cfg.enable_raytraced_diffuse, agxRender.setEnableRaytracedDiffuse),
            (self.cfg.enable_surfel_gi, agxRender.setEnableSurfelGI),
            (self.cfg.enable_ddgi, agxRender.setEnableDDGI),
            (self.cfg.hud_visible, agxRender.setHudVisible),
        ):
            setter(enabled)
        method = {
            0: agxRender.ShadowMethod.SHADOW_MAPS,
            1: agxRender.ShadowMethod.RAY_TRACED,
        }[self.cfg.shadow_method]
        agxRender.setShadowMethod(method)
        agxRender.setShadowMapResolution(self.cfg.shadow_map_resolution)
        settings = agxRender.getDepthOfField()
        settings.enabled = self.cfg.enable_depth_of_field
        agxRender.setDepthOfField(settings)

    def _fmt(self, name: str, vals: np.ndarray, prec: int = 3) -> str:
        if vals.ndim == 1:
            return f"{name}: " + " ".join(f"{v:.{prec}f}" for v in vals)
        return f"{name}: array w/ shape: {vals.shape}"

    def on_context(self, ctx: StepContext) -> None:
        """Render HUD sections: info, actions, observations."""
        sep = "-" * 50
        lines: list[str] = []

        # Info (e.g., teleop)
        if self.cfg.info_to_screen and ctx.info:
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
