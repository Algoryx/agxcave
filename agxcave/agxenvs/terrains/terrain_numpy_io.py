from __future__ import annotations

import numpy as np


def load_npz_terrain(
    filename: str,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(filename, allow_pickle=False) as data:
        heights = np.asarray(data["heights"], dtype=np.float64)
        extent = np.asarray(data["extent"], dtype=np.float64)

    return heights, extent
