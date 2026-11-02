from types import SimpleNamespace

import numpy as np
import pytest
import torch
from typing import cast

pytest.importorskip("agx")

from agxcave.agxenvs.managers.action_manager import ActionManager, ActionTerm
from agxcave.agxenvs.managers.manager_term_cfg import ActionTermCfg
from agxcave.agxenvs.utils.configclass import configclass


class FakeActionTerm(ActionTerm):
    cfg: "FakeActionCfg"

    def __init__(self, cfg, env):
        self.cfg = cast(FakeActionCfg, cfg)
        self._env = env
        self._raw_actions = torch.zeros(self.cfg.dim, device=env.device)

    @property
    def action_dim(self) -> int:
        return self.cfg.dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def action_names(self) -> tuple[str, ...] | None:
        return self.cfg.names

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)

    def apply_actions(self):
        return None


@configclass
class FakeActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = FakeActionTerm
    dim: int = 1
    names: tuple[str, ...] | None = None


def _manager(**terms) -> ActionManager:
    return ActionManager(SimpleNamespace(**terms), SimpleNamespace(device="cpu"))


def test_default_action_bounds_expand_to_all_dimensions():
    manager = _manager(first=FakeActionCfg(asset_name="asset", dim=3))

    np.testing.assert_allclose(manager.space.low, [-2.0, -2.0, -2.0])
    np.testing.assert_allclose(manager.space.high, [2.0, 2.0, 2.0])
    assert manager.space.dtype == np.float32


def test_tuple_action_bounds_apply_to_all_term_dimensions():
    manager = _manager(first=FakeActionCfg(asset_name="asset", dim=2, action_bounds=(-1.0, 3.0)))

    np.testing.assert_allclose(manager.space.low, [-1.0, -1.0])
    np.testing.assert_allclose(manager.space.high, [3.0, 3.0])


def test_dict_action_bounds_apply_by_name_with_default_fallback():
    manager = _manager(
        first=FakeActionCfg(
            asset_name="asset",
            dim=3,
            names=("joint_a", "joint_b", "joint_c"),
            action_bounds={
                "joint_a": (-1.0, 1.0),
                "joint_c": (0.0, 5.0),
            },
        )
    )

    np.testing.assert_allclose(manager.space.low, [-1.0, -2.0, 0.0])
    np.testing.assert_allclose(manager.space.high, [1.0, 2.0, 5.0])


def test_action_bounds_concatenate_in_term_order():
    manager = _manager(
        first=FakeActionCfg(asset_name="asset", dim=2, action_bounds=(-1.0, 1.0)),
        second=FakeActionCfg(asset_name="asset", dim=1, action_bounds=(0.0, 4.0)),
    )

    np.testing.assert_allclose(manager.space.low, [-1.0, -1.0, 0.0])
    np.testing.assert_allclose(manager.space.high, [1.0, 1.0, 4.0])


@pytest.mark.parametrize(
    "bounds",
    [
        (1.0,),
        ("bad", 1.0),
    ],
)
def test_malformed_action_bound_pairs_raise(bounds):
    manager = _manager(first=FakeActionCfg(asset_name="asset", dim=1, action_bounds=bounds))

    with pytest.raises(ValueError):
        _ = manager.space


@pytest.mark.parametrize(
    "bounds",
    [
        (2.0, 1.0),
        (float("nan"), 1.0),
    ],
)
def test_gymnasium_invalid_action_bound_pairs_raise(bounds):
    manager = _manager(first=FakeActionCfg(asset_name="asset", dim=1, action_bounds=bounds))

    with pytest.raises(ValueError):
        _ = manager.space


def test_unknown_action_bound_name_raises():
    manager = _manager(
        first=FakeActionCfg(
            asset_name="asset",
            dim=1,
            names=("joint_a",),
            action_bounds={"missing_joint": (-1.0, 1.0)},
        )
    )

    with pytest.raises(ValueError, match="unknown names"):
        _ = manager.space


def test_dict_action_bounds_without_one_to_one_names_raise():
    manager = _manager(
        first=FakeActionCfg(
            asset_name="asset",
            dim=2,
            names=("shared_command",),
            action_bounds={"shared_command": (-1.0, 1.0)},
        )
    )

    with pytest.raises(ValueError, match="one-to-one"):
        _ = manager.space


def test_config_loader_allows_dict_override_for_tuple_action_bounds_default():
    cfg = FakeActionCfg(asset_name="asset", dim=1, names=("joint_a",))
    cfg.from_dict({"action_bounds": {"joint_a": [-1.0, 1.0]}})
    manager = _manager(first=cfg)

    np.testing.assert_allclose(manager.space.low, [-1.0])
    np.testing.assert_allclose(manager.space.high, [1.0])
