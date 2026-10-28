# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import List
import numpy as np
import torch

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


def vec3_to_tensor(vec_or_xyz, device):
    """Convert AGX Vec3 or array-like (x,y,z) to torch tensor.

    Args:
        vec_or_xyz: Either an AGX Vec3 object with x(), y(), z() methods,
                   or an array-like object (list, tuple, numpy array) with 3 elements
        device: torch device to place the tensor on

    Returns:
        torch.Tensor: 3D tensor with (x, y, z) coordinates

    Raises:
        ValueError: If vec_or_xyz doesn't have 3 elements when array-like
        AttributeError: If vec_or_xyz doesn't have x,y,z methods when AGX object
    """
    if hasattr(vec_or_xyz, "x") and callable(getattr(vec_or_xyz, "x")):
        # AGX Vec3 object with x(), y(), z() methods
        try:
            xyz = [vec_or_xyz.x(), vec_or_xyz.y(), vec_or_xyz.z()]
        except AttributeError as e:
            raise AttributeError(f"Object appears to be AGX Vec3 but missing methods: {e}")
    else:
        # Array-like object (list, tuple, numpy array, etc.)
        try:
            if len(vec_or_xyz) != 3:
                raise ValueError(f"Expected 3 elements for (x,y,z), got {len(vec_or_xyz)}")
            xyz = [vec_or_xyz[0], vec_or_xyz[1], vec_or_xyz[2]]
        except (TypeError, IndexError) as e:
            raise ValueError(f"vec_or_xyz must be array-like with 3 elements: {e}")

    return torch.as_tensor(xyz, device=device, dtype=torch.float32)


def transform_point_to_local(point: agx.Vec3, frame: agx.ObserverFrame) -> tuple[float, float, float]:
    """Return a world-space point as (x, y, z) in ``frame``.

    Applies both translation and rotation. The frame may be attached to a
    machine or fixed in the world; the input point is left unchanged.
    """
    local = frame.transformPointToLocal(point)
    return local.x(), local.y(), local.z()


def transform_vector_to_local(vector: agx.Vec3, frame: agx.ObserverFrame) -> tuple[float, float, float]:
    """Return a world-space vector as (x, y, z) components in ``frame``.

    Applies rotation only. This changes coordinates without subtracting the
    frame's velocity; the input vector is left unchanged.
    """
    local = frame.transformVectorToLocal(vector)
    return local.x(), local.y(), local.z()
