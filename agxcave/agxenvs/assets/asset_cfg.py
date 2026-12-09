from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.relaxation_cfg import DISABLED_RELAXATION_CFG, RelaxationCfg
from agxcave.agxenvs.utils.configclass import MISSING, ConfigBase, configclass


@configclass
class AssetBaseCfg(ConfigBase):
    """
    In real code this would include init_state, etc.
    """

    # must point to your Python class that spawns it
    class_type: type[AssetBase] = MISSING

    name: str | None = None
    relaxation: RelaxationCfg = DISABLED_RELAXATION_CFG

    @configclass
    class InitialStateCfg(ConfigBase):
        """
        In real code this would include init_state, etc.
        """

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Root position in world coordinates."""
        rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
        """Root rotation quaternion stored as ``(x, y, z, w)``."""

    init_state: InitialStateCfg = InitialStateCfg()
