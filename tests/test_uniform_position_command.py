from types import SimpleNamespace
from typing import cast

import pytest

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
