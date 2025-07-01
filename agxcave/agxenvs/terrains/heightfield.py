from typing import Callable, Union
import numpy as np

from .terrain_model_cfg import (
    FlatFnCfg,
    GaussianFnCfg,
    SinusoidFnCfg,
    RadialFnCfg,
    HeightFnCfg,
)


HeightFn = Callable[
    [Union[float, np.ndarray], Union[float, np.ndarray]], Union[float, np.ndarray]
]


def build_height_fn(cfg: HeightFnCfg) -> HeightFn:
    """
    Given either a HeightFnCfg subclass or instance, return f(x,y)->z
    that accepts floats or numpy arrays.
    """
    match cfg:
        case FlatFnCfg():
            return lambda x, y: np.zeros_like(x)

        case GaussianFnCfg(amplitude=A, sigma_x=sx, sigma_y=sy, center=(cx, cy)):

            def gaussian(
                x: Union[float, np.ndarray],
                y: Union[float, np.ndarray],
            ) -> Union[float, np.ndarray]:
                dx = x - cx
                dy = y - cy
                expo = -((dx * dx) / (2 * sx * sx) + (dy * dy) / (2 * sy * sy))
                return A * np.exp(expo)

            return gaussian

        case SinusoidFnCfg(amplitude=A, freq_x=fx, freq_y=fy):

            def sinusoid(
                x: Union[float, np.ndarray],
                y: Union[float, np.ndarray],
            ) -> Union[float, np.ndarray]:
                return A * 0.5 * (np.sin(fx * x) + np.sin(fy * y))

            return sinusoid

        case RadialFnCfg(amplitude=A, R=R, deltaR=dR, n=n, offset_x=ox):

            def radial(
                x: Union[float, np.ndarray],
                y: Union[float, np.ndarray],
            ) -> Union[float, np.ndarray]:
                r = np.hypot(x, y)
                return A * np.maximum(0.0, ((R + ox) - r) / dR) ** n

            return radial

        case _:
            raise ValueError(f"Unsupported height-fn config: {type(cfg).__name__}")
