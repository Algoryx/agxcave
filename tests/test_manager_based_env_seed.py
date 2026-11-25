import random
from collections.abc import Iterator
from typing import cast

import gymnasium as gym
import numpy as np
import pytest
import torch

pytest.importorskip("agxSDK")

from agxcave.agxenvs import ManagerBasedEnv, ManagerBasedEnvCfg
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.manipulation.lift.config.franka import FrankaCubeLiftEnvCfg


SEED_TEST_TASK = "agxcave/Lift-Cube-Franka-v0"


def _random_observation(env: ManagerBasedEnv) -> torch.Tensor:
    return torch.tensor([[env.np_random.random(), random.random(), np.random.random(), torch.rand(()).item()]])


@configclass
class _RandomObservations(ObservationGroupCfg):
    samples: ObservationTermCfg = ObservationTermCfg(func=_random_observation)


def _random_observation_cfg() -> ManagerBasedEnvCfg:
    cfg = cast(ManagerBasedEnvCfg, FrankaCubeLiftEnvCfg())
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.observations = {"policy": _RandomObservations()}
    return cfg


@pytest.fixture
def random_observation_env() -> Iterator[ManagerBasedEnv]:
    cfg = _random_observation_cfg()
    cfg.seed = 7
    env = ManagerBasedEnv(cfg)
    try:
        yield env
    finally:
        env.close()


def test_explicit_reset_seed_restarts_local_and_global_streams(random_observation_env):
    env = random_observation_env
    first, _ = env.reset(seed=1234)
    continued, _ = env.reset()
    repeated, _ = env.reset(seed=1234)

    torch.testing.assert_close(first["policy"], repeated["policy"], rtol=0, atol=0)
    samples = [cast(torch.Tensor, obs["policy"])[0, 0].item() for obs in (first, continued)]
    np.testing.assert_allclose(samples, np.random.default_rng(1234).random(2))


def test_configured_seed_sets_first_reset_and_later_resets_continue_stream(random_observation_env):
    env = random_observation_env
    first, _ = env.reset()
    second, _ = env.reset()

    samples = [cast(torch.Tensor, obs["policy"])[0, 0].item() for obs in (first, second)]
    np.testing.assert_allclose(samples, np.random.default_rng(7).random(2))


def test_sb3_training_seeds_each_worker_on_first_reset(monkeypatch, tmp_path):
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from agxcave.cli.train_cli import configure_parser, run

    initial_draws: list[np.ndarray] = []
    reset = SubprocVecEnv.reset

    def record_initial_draws(vec_env: SubprocVecEnv):
        observations = cast(np.ndarray, reset(vec_env))
        initial_draws.append(observations[:, 0].copy())
        return observations

    monkeypatch.setattr(SubprocVecEnv, "reset", record_initial_draws)
    agent_seed = 1234
    monkeypatch.setitem(gym.spec(SEED_TEST_TASK).kwargs, "env_cfg_entry_point", f"{__name__}:_random_observation_cfg")
    cli_args = [
        SEED_TEST_TASK,
        "--headless",
        "--render-interval",
        "0",
        "--device",
        "cpu",
        "--num-envs",
        "2",
        "--total-timesteps",
        "4",
        "--hydra-override",
        "env.seed=7",
        "--hydra-override",
        f"agent.seed={agent_seed}",
        "--hydra-override",
        "agent.n_steps=2",
        "--hydra-override",
        "agent.batch_size=4",
        "--hydra-override",
        "agent.n_epochs=1",
        "--hydra-override",
        "agent.normalize_obs=false",
    ]
    for run_name in ("first", "second"):
        args = configure_parser().parse_args([*cli_args, "--hydra-override", f"hydra.run.dir={tmp_path / run_name}"])
        run(args)

    assert len(initial_draws) == 2
    np.testing.assert_array_equal(initial_draws[0], initial_draws[1])
    expected = [np.random.default_rng(agent_seed + rank).random() for rank in range(2)]
    np.testing.assert_allclose(initial_draws[0], expected)
