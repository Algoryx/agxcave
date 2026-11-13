# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from agxcave.agxenvs.assets.mesh_object import MeshObject
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.relaxation_cfg import DISABLED_RELAXATION_CFG, RelaxationCfg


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


@configclass
class MeshObjectCfg(AssetBaseCfg):
    """Config for any convex-mesh rigid object."""

    mesh_file: str = MISSING
    """Path to the .obj/.ply/.stl file defining this body."""

    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Per-axis scaling applied to the raw mesh."""

    density: float = 1000.0
    """Material density (kg/m³)."""

    material_name: str = "MeshObjectMaterial"
    """AGX material name used for contact-material lookup."""

    class_type: type[MeshObject] = MeshObject
    """Points the spawner to our MeshObject class."""

    color: tuple[float, float, float] = (0.7, 0.7, 0.7)
    """Diffuse color for the OSG visual (values 0-1)."""

    cm_frame_visual: bool = False
    """Visualize the center of mass frame """
