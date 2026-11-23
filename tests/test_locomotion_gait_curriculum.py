from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
import yaml

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg, TerminationsCfg
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from agxcave.agxenvs.managers.command_manager import CommandManager
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import CurriculumTermCfg, RewardTermCfg
from agxcave.agxenvs.managers.reward_manager import RewardManager
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxtasks.locomotion.config.unitree_h1.locomotion_cfg import LocomotionEnvCfg
from agxcave.agxtasks.locomotion.mdp.commands.velocity_command import UniformVelocityCommand
from agxcave.agxtasks.locomotion.mdp.commands.velocity_command_cfg import UniformVelocityCommandCfg
from agxcave.agxtasks.locomotion.mdp.curriculums import WalkingCurriculum
from agxcave.agxtasks.locomotion.mdp.observations import gait_phase, stance_mask
from agxcave.cli.play.play_sb3_impl import _apply_play_hydra_overrides, _load_play_env_cfg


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


def test_h1_gait_observations_initialize_with_zero_step_count():
    class GaitObservations(ObservationGroupCfg):
        phase = ObservationTermCfg(func=gait_phase)
        stance = ObservationTermCfg(func=stance_mask)

    cfg = ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=InteractiveSceneCfg(),
        actions=SimpleNamespace(),
        rewards=SimpleNamespace(),
        observations=SimpleNamespace(policy=GaitObservations()),
        curriculums={"vel_prog": CurriculumTermCfg(func=WalkingCurriculum)},
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda env: torch.tensor(False))),
    )
    env = ManagerBasedEnv(cfg)
    try:
        assert env.step_count == 0
        observations = env.observation_manager.compute()["policy"]
        assert isinstance(observations, torch.Tensor)
        torch.testing.assert_close(observations, torch.tensor([[0.0, 1.0, 1.0, 1.0]]))
    finally:
        env.close()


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
        CurriculumTermCfg(func=WalkingCurriculum),
        cast(ManagerBasedEnv, SimpleNamespace()),
    )
    curriculum.cycle_time = 0.6

    curriculum.reset()

    assert curriculum.cycle_time == 0.6
    assert 0.0 <= curriculum.gait_phase_offset < 1.0


@pytest.mark.parametrize("period", [1, 0.54872])
def test_walking_curriculum_accepts_numeric_initial_period(period):
    curriculum = WalkingCurriculum(
        CurriculumTermCfg(func=WalkingCurriculum, params={"initial_cycle_time": period}),
        cast(ManagerBasedEnv, SimpleNamespace()),
    )

    assert curriculum.cycle_time == period
    assert isinstance(curriculum.cycle_time, float)


@pytest.mark.parametrize("period", [True, False, "0.6", None, [0.6], 0.0, -0.1, float("nan"), float("inf")])
def test_walking_curriculum_rejects_invalid_initial_period(period):
    with pytest.raises(ValueError, match="initial_cycle_time must be a finite number greater than zero"):
        WalkingCurriculum(
            CurriculumTermCfg(func=WalkingCurriculum, params={"initial_cycle_time": period}),
            cast(ManagerBasedEnv, SimpleNamespace()),
        )


def test_h1_play_mode_preserves_saved_settings_and_explicit_overrides(tmp_path):
    # Older snapshots omit initial_cycle_time; their starting ranges must not
    # overwrite the profile, and unrelated saved fields must survive it.
    (tmp_path / "env.yaml").write_text(
        yaml.safe_dump(
            {
                "sim": {"dt": 0.003},
                "commands": {
                    "base_velocity": {
                        "curriculum": True,
                        "ranges": {"lin_vel_x": [-0.5, 0.5], "lin_vel_y": [-0.2, 0.2]},
                        "resampling_time_range": [8.0, 8.0],
                    }
                },
                "curriculums": {"vel_prog": {"params": {}}},
            }
        ),
        encoding="utf-8",
    )
    cfg = _load_play_env_cfg(str(tmp_path / "model.zip"), LocomotionEnvCfg(), "agxcave/UnitreeH1-Locomotion-v0")
    assert isinstance(cfg, LocomotionEnvCfg)
    cfg.play_mode()

    assert cfg.curriculums.vel_prog.params["initial_cycle_time"] == 0.54872
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (-1.0, 2.0)
    assert cfg.commands.base_velocity.curriculum is False
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.2, 0.2)
    assert cfg.commands.base_velocity.resampling_time_range == (8.0, 8.0)
    assert cfg.sim.dt == 0.003

    _apply_play_hydra_overrides(
        cfg,
        {},
        [
            "env.curriculums.vel_prog.params.initial_cycle_time=0.6",
            "env.commands.base_velocity.ranges.lin_vel_x=[-0.3,0.8]",
        ],
    )
    assert cfg.curriculums.vel_prog.params["initial_cycle_time"] == 0.6
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (-0.3, 0.8)

    training_cfg = LocomotionEnvCfg()
    assert training_cfg.curriculums.vel_prog.params["initial_cycle_time"] == 0.64
    assert training_cfg.commands.base_velocity.curriculum is True
    assert training_cfg.commands.base_velocity.ranges.lin_vel_x == (-0.5, 0.5)


@pytest.fixture
def walking_reset_env(reset_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch) -> ManagerBasedEnv:
    def sample_near_upper_bound(low: float, high: float) -> float:
        return low + 0.75 * (high - low)

    monkeypatch.setattr(np.random, "uniform", sample_near_upper_bound)
    # Resampling only retains the robot reference; heading control is disabled.
    monkeypatch.setattr(reset_env.scene, "articulations", {"robot": cast(Articulation, object())}, raising=False)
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

    env.reset()
    logs = env.extras["log"]

    assert command.cfg.ranges.lin_vel_x == (-0.75, 0.75)
    torch.testing.assert_close(command.command, torch.tensor([0.375, 0.0, 0.0, 0.0]))
    assert curriculum.cycle_time == pytest.approx(0.64 * 0.975)
    assert logs["Episode_Reward/tracking_lin_vel_x"] == episode_duration
    assert logs["Curriculum/vel_prog/expanded"] == 1.0
    assert logs["Curriculum/vel_prog/vel_fwd"] == 0.75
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

    env.reset()
    logs = env.extras["log"]

    # Report initial state without treating startup as a successful episode.
    assert command.cfg.ranges.lin_vel_x == (-0.5, 0.5)
    torch.testing.assert_close(command.command, torch.tensor([0.25, 0.0, 0.0, 0.0]))
    assert curriculum.cycle_time == 0.64
    assert logs["Episode_Reward/tracking_lin_vel_x"] == 0.0
    assert logs["Curriculum/vel_prog/expanded"] == 0.0
    assert logs["Curriculum/vel_prog/vel_fwd"] == 0.5
    assert env.step_count == env.episode_length_buf.item() == env.total_step_count == 0


@pytest.mark.parametrize("period_override", [None, 0.6])
def test_h1_playback_freezes_progression_but_keeps_phase_and_command_sampling(
    walking_reset_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch, period_override
):
    env = walking_reset_env
    cfg = LocomotionEnvCfg()
    cfg.play_mode()
    period = 0.54872 if period_override is None else period_override
    if period_override is not None:
        _apply_play_hydra_overrides(cfg, {}, [f"env.curriculums.vel_prog.params.initial_cycle_time={period}"])
    env.cfg = cfg
    env.command_manager = CommandManager(cfg.commands, env)
    env.curriculum_manager = CurriculumManager(cfg.curriculums, env)
    curriculum = env.curriculum_manager.get_term("vel_prog")
    assert isinstance(curriculum, WalkingCurriculum)
    command = env.command_manager.get_term("base_velocity")
    assert isinstance(command, UniformVelocityCommand)

    env.reset()
    assert curriculum.cycle_time == period
    assert curriculum.gait_phase_offset == 0.75
    torch.testing.assert_close(gait_phase(env), torch.tensor([[-1.0, 0.0]]), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(command.command, torch.tensor([1.25, 0.25, 0.5, 0.0]))

    env.step_count = 5
    phase = (0.75 + 5 * env.step_dt / period) % 1.0
    torch.testing.assert_close(
        gait_phase(env), torch.tensor([[np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]], dtype=torch.float32)
    )

    monkeypatch.setattr(np.random, "uniform", lambda low, high: low + 0.25 * (high - low))
    env.command_manager.compute(dt=10.0)
    env.command_manager.compute(dt=env.step_dt)
    torch.testing.assert_close(command.command, torch.tensor([-0.25, -0.25, -0.5, 0.0]))

    for _ in range(3):
        env.step_count = 2000
        env.episode_length_buf = torch.tensor(2000)
        env.extras.update({"episode_length": 2000, "truncated": True, "terminated": False})
        env.reward_manager.compute(dt=2000 * env.step_dt)
        env.reset()
        assert curriculum.cycle_time == period
        assert command.cfg.ranges.lin_vel_x == (-1.0, 2.0)
        assert env.extras["log"]["Curriculum/vel_prog/expanded"] == 0.0
        assert curriculum.gait_phase_offset == 0.25
        torch.testing.assert_close(gait_phase(env), torch.tensor([[1.0, 0.0]]), atol=1e-6, rtol=0.0)
