from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from agxcave.agxenvs.assets.articulation import Articulation

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.Franka.franka_cfg import FrankaPandaCfg


logger = logging.getLogger(__name__)


class FrankaPanda(Articulation):
    """Minimal Franka Panda articulation backed by an OpenPLX model."""

    cfg: FrankaPandaCfg

    def _initialize_impl(self) -> None:
        super()._initialize_impl()
