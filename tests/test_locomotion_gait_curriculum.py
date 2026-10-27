from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.command_manager import CommandManager
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import CurriculumTermCfg, RewardTermCfg
from agxcave.agxenvs.managers.reward_manager import RewardManager
from agxcave.agxtasks.locomotion.mdp.commands.velocity_command import UniformVelocityCommand
from agxcave.agxtasks.locomotion.mdp.commands.velocity_command_cfg import UniformVelocityCommandCfg
from agxcave.agxtasks.locomotion.mdp.curriculums import WalkingCurriculum


class RecordingCurriculum(ManagerTermBase):
    """Stateful term used to verify the curriculum-manager lifecycle."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.compute_count = 0
        self.reset_count = 0

    def __call__(self, env: ManagerBasedEnv) -> dict[str, float]:
        self.compute_count += 1
        return {"compute_count": float(self.compute_count)}

    def reset(self) -> None:
        self.reset_count += 1


def test_curriculum_manager_lookup_returns_the_lifecycle_term():
    manager = CurriculumManager(
        {"walking": CurriculumTermCfg(func=RecordingCurriculum)},
        cast(ManagerBasedEnv, object()),
    )

    term = manager.get_term("walking")
    assert isinstance(term, RecordingCurriculum)
    assert manager.get_active_iterable_terms() == []

    for count in (1, 2):
        manager.compute()
        assert term.compute_count == count
        assert manager.get_term("walking") is term
        assert manager.get_active_iterable_terms() == [("walking", [float(count)])]

        assert manager.reset() == {"Curriculum/walking/compute_count": float(count)}
        assert term.reset_count == count
        assert manager.get_term("walking") is term


def test_walking_curriculum_reset_preserves_cycle_time():
    curriculum = WalkingCurriculum(
        cast(CurriculumTermCfg, SimpleNamespace()),
        cast(ManagerBasedEnv, SimpleNamespace()),
    )
    curriculum.cycle_time = 0.6

    curriculum.reset()

    assert curriculum.cycle_time == 0.6
    assert 0.0 <= curriculum.gait_phase_offset < 1.0


@pytest.fixture
def walking_reset_env(reset_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch) -> ManagerBasedEnv:
    def sample_near_upper_bound(low: float, high: float) -> float:
        return low + 0.75 * (high - low)

    monkeypatch.setattr(np.random, "uniform", sample_near_upper_bound)
    # Resampling only retains the robot reference; heading control is disabled.
    reset_env.scene.assets = {"robot": cast(Articulation, object())}
    reset_env.step_count = 0
    reset_env.episode_length_buf = torch.zeros((), dtype=torch.long)
    reset_env.total_step_count = 0
    reset_env._sim_step_count = 0
    reset_env.command_manager = CommandManager(
        {
            "base_velocity": UniformVelocityCommandCfg(
                heading_command=False,
                ranges=UniformVelocityCommandCfg.Ranges(lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)),
            )
        },
        reset_env,
    )

    def perfect_tracking(env: ManagerBasedEnv) -> torch.Tensor:
        return torch.tensor(1.0)

    reset_env.reward_manager = RewardManager(
        SimpleNamespace(tracking_lin_vel_x=RewardTermCfg(func=perfect_tracking, weight=1.0)), reset_env
    )
    reset_env.curriculum_manager = CurriculumManager({"vel_prog": CurriculumTermCfg(func=WalkingCurriculum)}, reset_env)
    return reset_env


def test_walking_curriculum_changes_ranges_before_command_resampling(walking_reset_env: ManagerBasedEnv):
    env = walking_reset_env
    command = env.command_manager.get_term("base_velocity")
    assert isinstance(command, UniformVelocityCommand)
    assert env.curriculum_manager is not None
    curriculum = env.curriculum_manager.get_term("vel_prog")
    assert isinstance(curriculum, WalkingCurriculum)
    torch.testing.assert_close(command.command, torch.tensor([0.25, 0.0, 0.0, 0.0]))

    episode_steps = 2000
    episode_duration = episode_steps * env.step_dt
    env.step_count = episode_steps
    env.episode_length_buf = torch.tensor(episode_steps)
    env.total_step_count = episode_steps
    env.extras.update({"episode_length": episode_steps, "truncated": True, "terminated": False})
    # Accumulate a qualifying episode score without stepping physics or training.
    env.reward_manager.compute(dt=episode_duration)

    _, info = env.reset()

    assert command.cfg.ranges.lin_vel_x == (-0.75, 0.75)
    torch.testing.assert_close(command.command, torch.tensor([0.375, 0.0, 0.0, 0.0]))
    assert curriculum.cycle_time == pytest.approx(0.64 * 0.975)
    assert info["extras"]["log"]["Episode_Reward/tracking_lin_vel_x"] == episode_duration
    assert info["extras"]["log"]["Curriculum/vel_prog/expanded"] == 1.0
    assert info["extras"]["log"]["Curriculum/vel_prog/vel_fwd"] == 0.75
    assert env.step_count == env.episode_length_buf.item() == 0
    assert env.total_step_count == episode_steps


def test_walking_curriculum_initial_reset_has_no_completed_episode(walking_reset_env: ManagerBasedEnv):
    env = walking_reset_env
    command = env.command_manager.get_term("base_velocity")
    assert isinstance(command, UniformVelocityCommand)
    assert env.curriculum_manager is not None
    curriculum = env.curriculum_manager.get_term("vel_prog")
    assert isinstance(curriculum, WalkingCurriculum)
    assert env.extras == {}

    _, info = env.reset()

    # Report initial state without treating startup as a successful episode.
    assert command.cfg.ranges.lin_vel_x == (-0.5, 0.5)
    torch.testing.assert_close(command.command, torch.tensor([0.25, 0.0, 0.0, 0.0]))
    assert curriculum.cycle_time == 0.64
    assert info["extras"]["log"]["Episode_Reward/tracking_lin_vel_x"] == 0.0
    assert info["extras"]["log"]["Curriculum/vel_prog/expanded"] == 0.0
    assert info["extras"]["log"]["Curriculum/vel_prog/vel_fwd"] == 0.5
    assert env.step_count == env.episode_length_buf.item() == env.total_step_count == 0
