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

    signal_names: str | list[str] | None = None  # str | list[str] | None
    signal_ids: slice | list[int] = slice(None)  # slice | list[int]

    body_names: str | list[str] | None = None   # str | list[str] | None
    body_ids: slice | list[int] = slice(None)   # slice | list[int]

    preserve_order: bool = False

    # interne Flags / Variablen
    _resolved: bool = field(default=False, init=False)
    _body_ids: slice | list[int] = field(default=slice(None), init=False)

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

        # For sensors, we don't need to resolve signals/bodies - just mark as resolved
        if hasattr(scene, 'sensors') and self.name in scene.sensors:
            self._resolved = True
            return

        # ---------------- joints ----------------
        if self.signal_names is not None or self.signal_ids != slice(None):
            self._resolve_signal_names(entity)

        # ---------------- bodies ----------------
        if self.body_names is not None or self.body_ids != slice(None):
            self._resolve_body_names(entity)

        self._resolved = True

    # ------------------------------------------------------------------ #
    # Hilfsfunktionen
    # ------------------------------------------------------------------ #
    def _resolve_signal_names(self, entity) -> None:
        if self.signal_names is not None and self.signal_ids != slice(None):
            names = _as_list(self.signal_names)
            ids   = _as_list(self.signal_ids)
            exp_ids, _ = entity.find_signals(names, preserve_order=self.preserve_order)
            exp_names  = [entity.signal_names[i] for i in ids]
            if exp_ids != ids or exp_names != names:
                raise _inconsistent("joint", names, ids, exp_names, exp_ids)

        elif self.signal_names is not None:
            names = _as_list(self.signal_names)
            self.signal_ids, self.signal_names = entity.find_signals(
                names, preserve_order=self.preserve_order
            )
            if len(self.signal_ids) == entity.num_signals and self.signal_names == entity.signal_names:
                self.signal_ids = slice(None)

        elif self.signal_ids != slice(None):
            ids = _as_list(self.signal_ids)
            self.signal_names = [entity.signal_names[i] for i in ids]

    def _resolve_body_names(self, entity) -> None:
        if self.body_names is not None and self.body_ids != slice(None):
            names = _as_list(self.body_names)
            ids   = _as_list(self.body_ids)
            exp_ids, _ = entity.find_bodies(names, preserve_order=self.preserve_order)
            exp_names  = [entity.body_names[i] for i in ids]
            if exp_ids != ids or exp_names != names:
                raise _inconsistent("body", names, ids, exp_names, exp_ids)

        elif self.body_names is not None:
            names = _as_list(self.body_names)
            self.body_ids, self.body_names = entity.find_bodies(
                names, preserve_order=self.preserve_order
            )
            if len(self.body_ids) == entity.num_bodies and self.body_names == entity.body_names:
                self.body_ids = slice(None)

        elif self.body_ids != slice(None):
            ids = _as_list(self.body_ids)
            self.body_names = [entity.body_names[i] for i in ids]


# ---------------------------------------------------------------------- #
# Hilfsfunktionen (ohne Typen-Anmerkungen)
# ---------------------------------------------------------------------- #
def _as_list(x):
    return [x] if isinstance(x, (str, int)) else list(x)


def _inconsistent(kind, names_from_names, ids_from_names,
                  names_from_ids, ids_from_ids):
    return ValueError(
        f"Both '{kind}_names' and '{kind}_ids' specified but inconsistent."
        f"\n from names → ids : {names_from_names} {ids_from_names}"
        f"\n from ids   → names: {names_from_ids} {ids_from_ids}"
        "\nHint: specify only one of them."
    )
