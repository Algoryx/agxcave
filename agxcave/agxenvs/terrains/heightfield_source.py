from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import artificial_terrains as at
import numpy as np

if TYPE_CHECKING:
    from .heightfield_source_cfg import (
        HeightfieldGeneratorCfg,
        HeightfieldSourceCfg,
        NpzHeightfieldCfg,
    )


@dataclass(frozen=True)
class HeightfieldData:
    heights: np.ndarray
    position_xy: np.ndarray
    extent: np.ndarray

    @property
    def resolution(self) -> tuple[int, int]:
        return self.heights.shape

    @property
    def size(self) -> tuple[float, float]:
        x_min, x_max, y_min, y_max = self.extent
        return x_max - x_min, y_max - y_min


class HeightfieldSource(ABC):
    def __init__(self, cfg: HeightfieldSourceCfg) -> None:
        self.cfg = cfg

    @abstractmethod
    def generate(
        self,
        *,
        resolution: tuple[int, int],
        size: tuple[float, float],
        rng: np.random.Generator,
    ) -> HeightfieldData:
        raise NotImplementedError


def validate_heightfield(
    data: HeightfieldData,
    *,
    resolution: tuple[int, int],
    size: tuple[float, float],
) -> None:
    if data.resolution != resolution:
        raise ValueError(f"Heightfield resolution mismatch: got {data.resolution}, expected {resolution}.")

    if not np.allclose(data.size, size):
        raise ValueError(f"Heightfield size mismatch: got {data.size}, expected {size}.")


class HeightfieldGenerator(HeightfieldSource):
    cfg: HeightfieldGeneratorCfg

    def generate(self, *, resolution, size, rng) -> HeightfieldData:
        seed = int(rng.integers(0, 2**32))
        base_cfg = [
            ("Seed", seed),
            ("Size", list(size)),
            ("GridSize", list(resolution)),
        ]

        modules = base_cfg + self.cfg.recipe.modules
        if self.cfg.flat_patch is not None:
            modules += self.cfg.flat_patch.modules
        at.run(modules)
        terrain = at.get_terrain()
        if terrain is None:
            raise RuntimeError("Artificial terrain generation failed.")

        data = HeightfieldData(
            heights=terrain.array,
            extent=terrain.extent,
            position_xy=terrain.position,
        )

        validate_heightfield(
            data,
            resolution=resolution,
            size=size,
        )

        return data


def _load_npz_heightfield(filename: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(filename, allow_pickle=False) as data:
        heights = np.asarray(data["heights"], dtype=np.float64)
        extent = np.asarray(data["extent"], dtype=np.float64)

    return heights, extent


class NpzHeightfieldSource(HeightfieldSource):
    cfg: NpzHeightfieldCfg

    def generate(
        self,
        *,
        resolution: tuple[int, int],
        size: tuple[float, float],
        rng: np.random.Generator,
    ) -> HeightfieldData:
        heights, extent = _load_npz_heightfield(self.cfg.filename)
        x_min, x_max, y_min, y_max = extent

        data = HeightfieldData(
            heights=heights,
            extent=extent,
            position_xy=np.array(
                [
                    (x_min + x_max) * 0.5,
                    (y_min + y_max) * 0.5,
                ],
                dtype=np.float64,
            ),
        )

        validate_heightfield(
            data,
            resolution=resolution,
            size=size,
        )

        return data
