# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import field, MISSING
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class SceneEntityCfg:
    # ------------------------------------------------------------------ #
    # user-settable Felder
    # ------------------------------------------------------------------ #
    name: str = MISSING                       # Schlüssel in scene.assets

    # interne Flags / Variablen
    _resolved: bool = field(default=False, init=False)

    # ================================================================== #
    # public API
    # ================================================================== #
    def resolve(self, scene) -> None:
        """Resolve regex → Indizes nur einmal pro Szene."""
        if self._resolved:
            return

        # Check both assets and sensors
        if self.name in scene.assets:
            entity = scene.assets[self.name]
        elif hasattr(scene, 'sensors') and self.name in scene.sensors:
            entity = scene.sensors[self.name]
        else:
            available_assets = list(scene.assets.keys())
            available_sensors = list(scene.sensors.keys()) if hasattr(scene, 'sensors') else []
            raise ValueError(
                f"Scene has no entity '{self.name}'. "
                f"Available assets: {available_assets}, "
                f"Available sensors: {available_sensors}"
            )

        # For sensors, we don't need to resolve asset internals - just mark as resolved
        if hasattr(scene, 'sensors') and self.name in scene.sensors:
            self._resolved = True
            return

        self._resolved = True
