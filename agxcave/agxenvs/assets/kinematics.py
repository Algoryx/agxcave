from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxModel


if TYPE_CHECKING:
    from .articulation import Articulation
    from .kinematics_cfg import KinematicChainCfg


class KinematicChain:
    def __init__(
        self,
        articulation: Articulation,
        cfg: KinematicChainCfg,
    ) -> None:
        self._cfg = cfg
        self._chain = _create_chain(articulation, cfg)


def _create_chain(
    articulation: Articulation,
    cfg: KinematicChainCfg,
) -> agxModel.SerialKinematicChain:
    prefix = articulation.cfg.plx_model_name
    assembly = articulation.assembly
    base_name = f"{prefix}.{cfg.base_body}"
    end_name = f"{prefix}.{cfg.end_body}"

    base = assembly.getRigidBody(base_name)
    end = assembly.getRigidBody(end_name)

    if base is None:
        raise RuntimeError(f"Failed to create kinematic chain: body {base_name!r} not in assembly.")
    if end is None:
        raise RuntimeError(f"Failed to create kinematic chain: body {end_name!r} not in assembly.")

    ee_offset = agx.AffineMatrix4x4()
    if cfg.ee_offset is not None:
        ee_offset = agx.AffineMatrix4x4(
            agx.Quat(*cfg.ee_offset.rot),
            agx.Vec3(*cfg.ee_offset.pos),
        )

    chain = agxModel.SerialKinematicChain(articulation.sim, base, end, ee_offset)
    if not chain.isValid():
        raise RuntimeError("Failed to create kinematic chain.")
    return chain
