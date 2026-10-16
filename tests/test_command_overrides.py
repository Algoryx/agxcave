from types import SimpleNamespace
from typing import cast

import pytest
import torch

from agxcave.agxenvs.managers.command_manager import CommandManager, CommandTerm
from agxcave.agxenvs.managers.command_manager import CommandTermCfg
from agxcave.agxenvs import ManagerBasedEnv


class _TestCommandTerm(CommandTerm):
    def __init__(self):
        self.sample_count = 0
        self.changed_commands: list[torch.Tensor] = []
        super().__init__(
            cast(CommandTermCfg, SimpleNamespace(debug_vis=False)), cast(ManagerBasedEnv, SimpleNamespace())
        )

    def _resample(self) -> None:
        self.sample_count += 1
        self._apply_command(torch.tensor([float(self.sample_count)]))

    def _update_metrics(self) -> None:
        return

    def _on_command_changed(self) -> None:
        self.changed_commands.append(self.command.clone())


def test_command_term_override_survives_reset_until_cleared():
    term = _TestCommandTerm()

    term.set_override(torch.tensor([4.0]))
    term.reset()

    assert term.is_overridden
    assert term.command.tolist() == [4.0]
    assert term.sample_count == 1

    term.clear_override()

    assert not term.is_overridden
    assert term.command.tolist() == [2.0]
    assert term.sample_count == 2


def test_command_term_override_requires_a_vector():
    term = _TestCommandTerm()

    with pytest.raises(ValueError, match="must be 1-D"):
        term.set_override(torch.tensor(1.0))

    with pytest.raises(ValueError, match="expected 1"):
        term.set_override(torch.tensor([1.0, 2.0]))


def test_command_manager_delegates_to_public_override_api():
    term = _TestCommandTerm()
    manager = object.__new__(CommandManager)
    manager._terms = {"target": term}

    manager.set_override("target", torch.tensor([3.0]))

    assert term.is_overridden
    assert term.command.tolist() == [3.0]
