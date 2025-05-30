# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import dataclass, field, MISSING
from agxcave.agxenvs.utils.configclass import configclass

@configclass
class SceneEntityCfg:
    # ------------------------------------------------------------------ #
    # user-settable fields
    # ------------------------------------------------------------------ #
    name = MISSING          # top-level asset key in scene.assets

    joint_names = None      # str or list[str] or regex
    joint_ids   = slice(None)

    body_names  = None      # str or list[str] or regex
    body_ids    = slice(None)

    preserve_order: bool = False

    # internal flag – don’t touch
    _resolved: bool = field(default=False, init=False)

    def __init__(self, name=MISSING, **kw):
        if name is not MISSING:
            object.__setattr__(self, "name", name)
        for k, v in kw.items():
            object.__setattr__(self, k, v)

    # ================================================================= #
    # public API
    # ================================================================= #
    def resolve(self, scene):
        """Resolve regex → indices once per scene."""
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
    # helpers (ported – but without type hints)
    # ------------------------------------------------------------------ #
    def _resolve_joint_names(self, entity):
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

    def _resolve_body_names(self, entity):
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
# small utilities – no typing required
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