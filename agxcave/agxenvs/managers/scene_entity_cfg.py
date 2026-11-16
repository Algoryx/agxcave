from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

if TYPE_CHECKING:
    from agxcave.agxenvs.scene import InteractiveScene


@configclass
class SceneEntityCfg(ConfigBase):
    """Reference to a top-level asset, sensor or frame registered in a scene."""

    name: str = MISSING

    _resolved: bool = field(default=False, init=False)

    # ================================================================== #
    # public API
    # ================================================================== #
    def resolve(self, scene: InteractiveScene) -> None:
        """Validate the name against the asset, sensor and frame registries."""
        if self._resolved:
            return

        sensors = scene.sensors
        if self.name not in scene.assets and self.name not in sensors and self.name not in scene.frames:
            available_assets = list(scene.assets.keys())
            available_sensors = list(sensors.keys())
            raise ValueError(
                f"Scene has no entity '{self.name}'. "
                f"Available assets: {available_assets}, "
                f"Available sensors: {available_sensors}, "
                f"Available frames: {list(scene.frames)}"
            )

        self._resolved = True
