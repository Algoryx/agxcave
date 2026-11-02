from types import SimpleNamespace
from typing import cast

import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.mdp.commands.commands_cfg import UniformPositionCommandCfg
from agxcave.agxenvs.mdp.commands import pose_commands


class _MissingFrameSimulation:
    def getObserverFrame(self, name):
        assert name == "missing_frame"
        return None


def test_uniform_position_command_raises_clear_error_for_missing_observer_frame(monkeypatch):
    monkeypatch.setattr(pose_commands, "simulation", lambda: _MissingFrameSimulation())
    cfg = UniformPositionCommandCfg(frame_name="missing_frame", position_range={})
    env = cast(ManagerBasedEnv, SimpleNamespace())

    with pytest.raises(
        RuntimeError,
        match="ObserverFrame 'missing_frame' configured in UniformPositionCommandCfg was not found in simulation!",
    ):
        pose_commands.UniformPositionCommand(cfg, env)


class _FrameSimulation:
    def __init__(self, frame):
        self.frame = frame

    def getObserverFrame(self, name):
        return self.frame if name == "ee_frame" else None


def _make_command(monkeypatch, reached_threshold: float = 0.0) -> pose_commands.UniformPositionCommand:
    import agx

    frame = agx.ObserverFrame("ee_frame")
    frame.setPosition(agx.Vec3(1.0, 5.0, 2.0))
    monkeypatch.setattr(pose_commands, "simulation", lambda: _FrameSimulation(frame))
    cfg = UniformPositionCommandCfg(
        frame_name="ee_frame",
        position_range={"x": (1.0, 1.0), "y": (5.0, 5.0), "z": (2.0, 3.0)},
        resampling_time_range=(10.0, 10.0),
        reached_threshold=reached_threshold,
    )
    env = cast(ManagerBasedEnv, SimpleNamespace(device="cpu"))
    return pose_commands.UniformPositionCommand(cfg, env)


def test_uniform_position_command_samples_within_position_range(monkeypatch):
    command = _make_command(monkeypatch)

    x, y, z = command.command.tolist()
    assert (x, y) == (1.0, 5.0)
    assert 2.0 <= z <= 3.0


def test_uniform_position_command_override_sets_command_and_metric(monkeypatch):
    command = _make_command(monkeypatch)

    command.set_override(torch.tensor([1.0, 5.0, 4.0]))
    command.compute(dt=0.01)

    assert command.command.tolist() == [1.0, 5.0, 4.0]
    assert command.metrics["ee_dist_to_target"].item() == pytest.approx(2.0)


def test_uniform_position_command_counts_reaches_until_reset(monkeypatch):
    command = _make_command(monkeypatch, reached_threshold=0.5)
    command.set_override(torch.tensor([1.0, 5.0, 2.0]))

    command.compute(dt=0.01)
    command.compute(dt=0.01)

    assert command.reset()["num_reached"] == 2
    assert command.reset()["num_reached"] == 0
