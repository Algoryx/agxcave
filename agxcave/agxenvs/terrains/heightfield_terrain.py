from typing import Callable, Optional
import math
import numpy as np

import agxCollide
import agxTerrain

from agxPythonModules.agxGym.envs.models.terrains import TerrainModel
from agxPythonModules.utils.numpy_utils import wrap_vector_as_numpy_array
from .terrain_generator_cfg import (
    FlatFnCfg,
    GaussianFnCfg,
    SinusoidFnCfg,
    RadialFnCfg,
    HeightFnCfg,
)


def build_height_fn(cfg: HeightFnCfg) -> Callable[[float, float], float]:
    """
    Given either a HeightFnCfg subclass *or* an instance, return f(x,y) -> z.
    """

    match cfg:
        case FlatFnCfg():
            return lambda x, y: 0.0

        case GaussianFnCfg(amplitude=A, sigma_x=sx, sigma_y=sy, center=(cx, cy)):

            def gaussian(x: float, y: float) -> float:
                dx = x - cx
                dy = y - cy
                return A * math.exp(
                    -((dx * dx) / (2 * sx * sx) + (dy * dy) / (2 * sy * sy))
                )

            return gaussian

        case SinusoidFnCfg(amplitude=A, freq_x=fx, freq_y=fy):
            return lambda x, y: A * 0.5 * (math.sin(fx * x) + math.sin(fy * y))

        case RadialFnCfg(amplitude=A, R=R, deltaR=dR, n=n, offset_x=ox):

            def fn(x: float, y: float) -> float:
                r = math.hypot(x, y)
                return A * max(0.0, ((R + ox) - r) / dR) ** n

            return fn

        case _:
            raise ValueError(f"Unsupported height-fn config: {cfg!r}")


class HeightFieldTerrain(TerrainModel):
    def __init__(
        self,
        *,
        height_fn_cfg: HeightFnCfg = FlatFnCfg(),
        base_height: float = 5.0,
        terrain_size: float = 25.0,
        element_size: float = 0.22,
        terrain_material: str = "GRAVEL_1",
    ):
        self.height_fn_cfg: HeightFnCfg = height_fn_cfg
        self.base_height: float = base_height
        self._initial_heights: Optional[np.ndarray] = None

        super().__init__(
            terrain_size, terrain_size, element_size, terrain_material=terrain_material
        )

    def _init_height_field(self):
        rx, ry = self.getResolutionX(), self.getResolutionY()
        sx, sy = self.getSize().x(), self.getSize().y()  # type: ignore
        hf = agxCollide.HeightField(rx, ry, sx, sy)

        xs = np.linspace(-sx / 2, sx / 2, rx)
        ys = np.linspace(-sy / 2, sy / 2, ry)
        f = build_height_fn(self.height_fn_cfg)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                hf.setHeight(i, j, f(x, y))  # type: ignore

        terr = agxTerrain.Terrain.createFromHeightField(hf, self.base_height)  # type: ignore

        rf = terr.getResizedHeightField(1, 1)  # type: ignore[attr-defined]
        self._initial_heights = wrap_vector_as_numpy_array(rf, np.float64).copy()

        return terr

    def reset(self, np_rng=None):
        hf = self.getResizedHeightField(1, 1)  # type: ignore[attr-defined]
        arr = wrap_vector_as_numpy_array(hf, np.float64)
        arr[:] = self._initial_heights
        self.setHeights(hf, resetCompaction=True)
