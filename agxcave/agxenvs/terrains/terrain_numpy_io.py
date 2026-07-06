from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .terrain_model_cfg import DeformableTerrainCfg


def load_npz_terrain(
    filename: str,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(filename, allow_pickle=False) as data:
        heights = np.asarray(data["heights"], dtype=np.float64)
        extent = np.asarray(data["extent"], dtype=np.float64)

    return heights, extent


def validate_heights_shape_against_terrain(
    heights: np.ndarray,
    terrain,
) -> None:
    expected_shape = (terrain.getResolutionX(), terrain.getResolutionY())
    if heights.shape != expected_shape:
        npz_nx, npz_ny = heights.shape
        raise ValueError(
            "Terrain heights shape mismatch: "
            f"got {heights.shape}, expected terrain shape {expected_shape}. "
            f"Set DeformableTerrainCfg(num_elements_x={npz_nx}, num_elements_y={npz_ny})."
        )


def validate_extent_size_against_terrain_and_cfg(
    extent: np.ndarray,
    heights_shape: tuple[int, ...],
    terrain,
    cfg: DeformableTerrainCfg,
) -> None:
    x_min, x_max, y_min, y_max = extent
    extent_size = np.array([x_max - x_min, y_max - y_min], dtype=np.float64)
    expected_size = np.array(
        [terrain.getSize().x(), terrain.getSize().y()],  # type: ignore
        dtype=np.float64,
    )
    if not np.allclose(extent_size, expected_size):
        nx, _ = heights_shape
        np_elem_size_x = extent_size[0] / max(nx - 1, 1)
        raise ValueError(
            "Terrain extent size mismatch: "
            f"got {extent_size.tolist()}, expected terrain size {expected_size.tolist()}. "
            f"Set DeformableTerrainCfg(element_size={np_elem_size_x:.6g}) "
            f"(current element_size={cfg.element_size:.6g})."
        )
