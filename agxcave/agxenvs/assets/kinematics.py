from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxModel
from agxPythonModules.utils.environment import simulation

if TYPE_CHECKING:
    from .kinematics_cfg import KinematicChainCfg


class KinematicChain:
    def __init__(
        self,
        cfg: KinematicChainCfg,
    ) -> None:
        self._cfg = cfg
        self._chain = _create_chain(cfg)


def _create_chain(
    cfg: KinematicChainCfg,
) -> agxModel.SerialKinematicChain:
    sim = simulation()

    base = sim.getRigidBody(cfg.base_body)  # type: ignore
    end = sim.getRigidBody(cfg.end_body)  # type: ignore

    assert base is not None, f"No body in with name {cfg.base_body!r} in sim"
    assert end is not None, f"No body in with name {cfg.end_body!r} in sim"

    if cfg.ee_offset is None:
        ee_offset = agx.AffineMatrix4x4()
    else:
        ee_offset = agx.AffineMatrix4x4(agx.Quat(*cfg.ee_offset.rot), agx.Vec3(*cfg.ee_offset.pos))

    chain = agxModel.SerialKinematicChain(simulation(), base, end, ee_offset)
    if not chain.isValid():
        raise RuntimeError("Failed to create kinematic chain.")
    return chain
