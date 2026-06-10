from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxSDK
import agxModel

if TYPE_CHECKING:
    from .articulation import Articulation
    from .kinematic_chain_cfg import KinematicChainCfg


class KinematicChain:
    """Wrapper around ``agxModel.SerialKinematicChain`` for articulated assets.

    The chain is constructed from an :class:`Articulation` instance together with a
    :class:`KinematicChainCfg`. The configuration specifies the base and end body,
    and optionally either:

    - a fixed end-effector offset relative to the end body, or
    - an observer frame on the end body whose relative transform should be used as the
      end-effector offset.

    Example:
        In an articulation config:

        .. code-block:: python

            kinematic_chain = KinematicChainCfg(
                base_body="panda_link0",
                end_body="panda_hand",
                offset_from_observer="ee_frame",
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

    if cfg.offset_from_observer is not None:
        observer = articulation.get_observer_frame(f"{cfg.end_body}.{cfg.offset_from_observer}")
        observer_world_transform = observer.getFrame().getMatrix()
        end_world_transform = end.getFrame().getMatrix()
        return observer_world_transform * end_world_transform.inverse()

    if cfg.ee_offset is not None:
        return agx.AffineMatrix4x4(
            agx.Quat(*cfg.ee_offset.rot),
            agx.Vec3(*cfg.ee_offset.pos),
        )

    return agx.AffineMatrix4x4()
