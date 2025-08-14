
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Tuple, Sequence

import agx
import agxRender
from agxPythonModules.utils.environment import simulation, application, root

if TYPE_CHECKING:
    from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv


@dataclass(frozen=True)
class StepContext:
    """Keep only what the overlay needs, in insertion order."""
    actions: Sequence[Tuple[str, Sequence[float]]]
    observations: Sequence[Tuple[str, Sequence[float]]]
    extras: Sequence[Tuple[str, Sequence[str]]] = ()


class SceneDecorator:
    def __init__(self, cfg: SceneDecoratorCfg):
        self.cfg = cfg
        self.app = application()
        self.sd = self.app.getSceneDecorator()

        self.sd.setBackgroundColor(agx.Vec4f(*self.cfg.background_colour))
        self.sd.setEnableLogo(self.cfg.enable_logo)
        self.sd.setEnableShadows(self.cfg.enable_shadows)
        self.sd.setShadowMethod(self.cfg.shadow_method)

        # simple colors
        self.c_header = agxRender.Color_Black().asVec4f()
        self.c_act = agxRender.Color_Orange().asVec4f()
        self.c_obs = agxRender.Color_Orange().asVec4f()
        self.c_misc   = agxRender.Color_Cyan().asVec4f()

        self._max_rows = getattr(self.cfg, "max_rows", 24)

    def _fmt(self, name: str, vals: Sequence[float], prec: int = 3) -> str:
        return f"{name}: " + " ".join(f"{v:.{prec}f}" for v in vals)

    def on_context(self, step_ctx: StepContext) -> None:
        row = 0

        # Header: Actions
        self.sd.setText(row, "[actions]", self.c_header)
        row += 1

        for name, vals in step_ctx.actions:
            self.sd.setText(row, self._fmt(name, vals), self.c_act)
            row += 1

        # Header: Observations
        self.sd.setText(row, "[observations]", self.c_header)
        row += 1
        for name, vals in step_ctx.observations:
            self.sd.setText(row, self._fmt(name, vals), self.c_obs)
            row += 1

        # extras (e.g., teleop)
        for title, lines in step_ctx.extras:
            self.sd.setText(row, f"[{title}]", self.c_header); row += 1
            for ln in lines:
                self.sd.setText(row, ln, self.c_misc); row += 1

        # Clear remaining rows so old text doesn't linger
        while row < self._max_rows:
            self.sd.setText(row, "", self.c_header)
            row += 1
