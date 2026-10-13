# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import field

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass


@configclass
class SceneEntityCfg(ConfigBase):
    # ------------------------------------------------------------------ #
    # user-settable Felder
    # ------------------------------------------------------------------ #
    name: str = MISSING  # Schlüssel in scene.assets

    # interne Flags / Variablen
    _resolved: bool = field(default=False, init=False)

    # ================================================================== #
    # public API
    # ================================================================== #
    def resolve(self, scene) -> None:
        """Resolve regex → Indizes nur einmal pro Szene."""
        if self._resolved:
            return

        sensors = getattr(scene, "sensors", {})
        if self.name not in scene.assets and self.name not in sensors:
            available_assets = list(scene.assets.keys())
            available_sensors = list(sensors.keys())
            raise ValueError(
                f"Scene has no entity '{self.name}'. "
                f"Available assets: {available_assets}, "
                f"Available sensors: {available_sensors}"
            )

        self._resolved = True
