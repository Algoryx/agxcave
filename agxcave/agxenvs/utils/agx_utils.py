# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import List
import numpy as np

import agx


def agx_affine_matrix4x4_to_list(matrix: agx.AffineMatrix4x4) -> List[float]:
    to_list = []
    for r in range(4):
        for c in range(4):
            to_list.append(matrix.at(r, c))
    return to_list


def list_to_agx_affine_matrix4x4(data: List) -> agx.AffineMatrix4x4:
    # Check if list is np.array
    if isinstance(data, np.ndarray):
        data = data.flatten().tolist()

    return agx.AffineMatrix4x4(*data)
