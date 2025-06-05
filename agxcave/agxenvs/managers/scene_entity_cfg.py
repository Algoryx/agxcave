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

    joint_names: str | list[str] | None = None  # str | list[str] | None
    joint_ids: slice | list[int] = slice(None)  # slice | list[int]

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

        if self.name not in scene.assets:
            raise ValueError(
                f"Scene has no entity '{self.name}'. "
                f"Available: {list(scene.assets.keys())}"
            )

        entity = scene.assets[self.name]

        # ---------------- joints ----------------
        if self.joint_names is not None or self.joint_ids != slice(None):
            self._resolve_joint_names(entity)

        # ---------------- bodies ----------------
        if self.body_names is not None or self.body_ids != slice(None):
            self._resolve_body_names(entity)

        self._resolved = True

    # ------------------------------------------------------------------ #
    # Hilfsfunktionen
    # ------------------------------------------------------------------ #
    def _resolve_joint_names(self, entity) -> None:
        if self.joint_names is not None and self.joint_ids != slice(None):
            names = _as_list(self.joint_names)
            ids   = _as_list(self.joint_ids)
            exp_ids, _ = entity.find_joints(names, preserve_order=self.preserve_order)
            exp_names  = [entity.joint_names[i] for i in ids]
            if exp_ids != ids or exp_names != names:
                raise _inconsistent("joint", names, ids, exp_names, exp_ids)

        elif self.joint_names is not None:
            names = _as_list(self.joint_names)
            self.joint_ids, self.joint_names = entity.find_joints(
                names, preserve_order=self.preserve_order
            )
            if len(self.joint_ids) == entity.num_joints and self.joint_names == entity.joint_names:
                self.joint_ids = slice(None)

        elif self.joint_ids != slice(None):
            ids = _as_list(self.joint_ids)
            self.joint_names = [entity.joint_names[i] for i in ids]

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
