import runpy
import subprocess
import sys
from collections.abc import Generator
from pathlib import Path
from typing import cast

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecTransposeImage

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxrl.sb3.callbacks import VecNormalizeCheckpointCallback, VideoEvalCallback
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper
from agxcave.cli.train_impl import SimpleCheckpointCallback


class _ImagePolicyEnv(gym.Env):
    observation_space = gym.spaces.Dict(
        {
            "policy": gym.spaces.Dict(
                {
                    "image": gym.spaces.Box(0, 255, (40, 40, 3), dtype=np.uint8),
                    "state": gym.spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32),
                }
            )
        }
    )
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return {"policy": {"image": np.full((40, 40, 3), 32, dtype=np.uint8), "state": np.full(2, 14, np.float32)}}, {}

    def step(self, action):
        return self.reset()[0], 1.0, True, False, {}


def _image_vec_env():
    return DummyVecEnv([lambda: EpisodeStatsWrapper(Monitor(_ImagePolicyEnv()), policy="MultiInputPolicy")])


def _state_statistics(normalizer: VecNormalize) -> RunningMeanStd:
    # These environments always have dictionary observations, so statistics are keyed by observation name.
    return cast(dict[str, RunningMeanStd], normalizer.obs_rms)["policy__state"]


@pytest.fixture(params=[True, False], ids=["obs-and-reward", "reward-only"])
def image_model(request: pytest.FixtureRequest) -> Generator[tuple[PPO, VecNormalize], None, None]:
    vec_normalize = VecNormalize(
        _image_vec_env(), norm_obs=request.param, norm_obs_keys=["policy__state"], clip_obs=7.0, gamma=0.95
    )
    model = PPO("MultiInputPolicy", vec_normalize, n_steps=2, batch_size=2, n_epochs=1, device="cpu")
    # The policy sees (14 - 10) / sqrt(4) = 2 rather than the raw state 14.
    if vec_normalize.norm_obs:
        statistics = _state_statistics(vec_normalize)
        statistics.mean[:] = 10
        statistics.var[:] = 4
        statistics.count = 100
    assert isinstance(model.env, VecTransposeImage)
    try:
        yield model, vec_normalize
    finally:
        vec_normalize.close()


@pytest.mark.parametrize("entry_point", ["cli", "script", "library"])
def test_image_checkpoint_preserves_normalization_for_replay_and_resume(
    image_model: tuple[PPO, VecNormalize], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry_point: str
):
    callback_type: type[SimpleCheckpointCallback] | type[VecNormalizeCheckpointCallback] = SimpleCheckpointCallback
    if entry_point == "library":
        callback_type = VecNormalizeCheckpointCallback
    elif entry_point == "script":
        script = Path(__file__).resolve().parents[1] / "scripts/reinforcement_learning/sb3/train.py"
        monkeypatch.setattr(sys, "argv", [str(script), "--task", "test-task"])
        callback_type = runpy.run_path(str(script))["SimpleCheckpointCallback"]

    model, normalizer = image_model
    callback = callback_type(save_freq=2, save_path=str(tmp_path), verbose=0)
    model.learn(total_timesteps=2, callback=callback)

    restored = VecNormalize.load(str(tmp_path / "vec_normalize_2_steps.pkl"), _image_vec_env())
    try:
        restored.training = False
        restored.norm_reward = False
        restored_model = PPO.load(tmp_path / "model_checkpoint_2_steps.zip", env=restored, device="cpu")
        assert restored.norm_obs == normalizer.norm_obs
        if normalizer.norm_obs:
            np.testing.assert_array_equal(_state_statistics(restored).mean, _state_statistics(normalizer).mean)
            np.testing.assert_array_equal(_state_statistics(restored).var, _state_statistics(normalizer).var)
        assert restored.ret_rms.mean == normalizer.ret_rms.mean
        expected = cast(
            dict[str, np.ndarray],
            normalizer.normalize_obs(
                {"policy__state": np.full(2, 14, np.float32), "policy__image": np.full((40, 40, 3), 32, np.uint8)}
            ),
        )
        obs = cast(dict[str, np.ndarray], restored.reset())
        np.testing.assert_allclose(obs["policy__state"][0], expected["policy__state"])
        assert np.all(obs["policy__image"] == 32)
        restored_model.predict(obs)
        restored.training = True
        restored_model.learn(total_timesteps=2, reset_num_timesteps=False)
        assert restored_model.num_timesteps == 4
    finally:
        restored.close()


@pytest.mark.parametrize("record", [False, True])
def test_image_evaluation_uses_training_normalization(
    image_model: tuple[PPO, VecNormalize], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, record: bool
):
    model, normalizer = image_model
    cfg = ManagerBasedEnvCfg(sim=SimulationCfg(headless=True, render_interval=0))
    callback = VideoEvalCallback(
        "task", cfg, eval_freq=1, save_path=str(tmp_path), policy="MultiInputPolicy", verbose=0
    )
    callback.init_callback(model)
    monkeypatch.setattr("agxcave.agxrl.sb3.callbacks.gym.make", lambda *args, **kwargs: _ImagePolicyEnv())
    # Video evaluation normally cleans up external AGX processes; this test uses a Gym environment.
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 1))

    def check_observation(obs: dict[str, np.ndarray]):
        expected_state = 2 if normalizer.norm_obs else 14
        np.testing.assert_allclose(obs["policy__state"], [[expected_state, expected_state]])
        assert obs["policy__image"].dtype == np.uint8
        assert np.all(obs["policy__image"] == 32)

    reward_count_before = normalizer.ret_rms.count
    obs_count_before = _state_statistics(normalizer).count if normalizer.norm_obs else None
    try:
        if record:
            predictions = []
            predict = model.predict

            def checked_predict(obs, **kwargs):
                check_observation(obs)
                predictions.append(obs)
                return predict(obs, **kwargs)

            monkeypatch.setattr(model, "predict", checked_predict)
            callback._evaluate_and_record()
            assert len(predictions) == 1
        else:
            callback._create_eval_env()
            assert isinstance(callback.eval_env, VecNormalize)
            assert callback.eval_env.norm_obs_keys == normalizer.norm_obs_keys
            assert callback.eval_env.norm_obs == normalizer.norm_obs
            assert callback.eval_env.clip_obs == normalizer.clip_obs
            assert callback.eval_env.gamma == normalizer.gamma
            assert not callback.eval_env.training
            assert not callback.eval_env.norm_reward
            check_observation(cast(dict[str, np.ndarray], callback.eval_env.reset()))
        assert normalizer.ret_rms.count == reward_count_before
        if normalizer.norm_obs:
            assert _state_statistics(normalizer).count == obs_count_before
    finally:
        if callback.eval_env is not None:
            callback.eval_env.close()


@pytest.mark.parametrize("method", ["_create_eval_env", "_evaluate_and_record"])
@pytest.mark.parametrize("interval, expected", [(0, 1), (3, 3)])
def test_video_evaluation_enables_rendering_without_changing_training_cfg(
    monkeypatch, tmp_path, method, interval, expected
):
    class CapturedConfig(BaseException):
        pass

    cfg = ManagerBasedEnvCfg(sim=SimulationCfg(headless=True, render_interval=interval))
    callback = VideoEvalCallback("task", cfg, eval_freq=1, save_path=str(tmp_path), verbose=0)
    captured = []

    def capture_env(_task, *, cfg, **kwargs):
        captured.append(cfg)
        raise CapturedConfig

    monkeypatch.setattr("agxcave.agxrl.sb3.callbacks.gym.make", capture_env)
    with pytest.raises(CapturedConfig):
        getattr(callback, method)()

    assert captured[0].sim.headless is False
    assert captured[0].sim.render_interval == expected
    assert cfg.sim.headless is True
    assert cfg.sim.render_interval == interval
