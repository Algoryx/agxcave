from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxModel

if TYPE_CHECKING:
    from .articulation import Articulation
    from .kinematic_chain_cfg import KinematicChainCfg


class KinematicChain:
    """Wrapper around ``agxModel.SerialKinematicChain`` for articulated assets.

    The chain is constructed from an :class:`Articulation` instance together with a
    :class:`KinematicChainCfg`. The configuration specifies the base and end body,
    and optionally a fixed end-effector offset relative to the end body.

    If no explicit ``ee_offset`` is provided, the chain uses
    ``articulation.cfg.ee_frame_name`` when available to derive the local end-effector
    offset from an existing mate connector (observer frame) in the OpenPLX model.

    Example:
        In an articulation config:

        .. code-block:: python

            kinematic_chain = KinematicChainCfg(
                base_body="panda_link0",
                end_body="panda_hand",
            )

        Access the underlying AGX chain through :attr:`chain`.
    """

    def __init__(
        self,
        articulation: Articulation,
        cfg: KinematicChainCfg,
    ) -> None:
        self._cfg = cfg
        self._chain = _create_agx_serial_chain(articulation, cfg)

    @property
    def cfg(self) -> KinematicChainCfg:
        return self._cfg

    @property
    def chain(self) -> agxModel.SerialKinematicChain:
        return self._chain


def _create_agx_serial_chain(
    articulation: Articulation,
    cfg: KinematicChainCfg,
) -> agxModel.SerialKinematicChain:
    base = articulation.get_rigid_body(cfg.base_body)
    end = articulation.get_rigid_body(cfg.end_body)

    end_effector_offset = _get_end_effector_offset(
        articulation=articulation,
        end=end,
        cfg=cfg,
    )

    chain = agxModel.SerialKinematicChain(
        articulation.sim,
        base,
        end,
        end_effector_offset,
    )

    if not chain.isValid():
        raise RuntimeError(f"Failed to create kinematic chain: base={base.getName()!r}, end={end.getName()!r}.")

    return chain


def _get_end_effector_offset(
    articulation: Articulation,
    end: agx.RigidBody,
    cfg: KinematicChainCfg,
) -> agx.AffineMatrix4x4:
    if cfg.ee_offset is not None:
        return agx.AffineMatrix4x4(
            agx.Quat(*cfg.ee_offset.rot),
            agx.Vec3(*cfg.ee_offset.pos),
        )

    if articulation.cfg.ee_frame_name is not None:
        observer = articulation.get_observer_frame(articulation.cfg.ee_frame_name)
        observer_world_transform = observer.getFrame().getMatrix()
        end_world_transform = end.getFrame().getMatrix()
        return observer_world_transform * end_world_transform.inverse()

    return agx.AffineMatrix4x4()
