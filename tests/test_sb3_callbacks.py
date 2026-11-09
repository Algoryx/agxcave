from types import SimpleNamespace

import pytest

from agxcave.agxrl.sb3.callbacks import VideoEvalCallback


@pytest.mark.parametrize("method", ["_create_eval_env", "_evaluate_and_record"])
@pytest.mark.parametrize("interval, expected", [(0, 1), (3, 3)])
def test_video_evaluation_enables_rendering_without_changing_training_cfg(
    monkeypatch, tmp_path, method, interval, expected
):
    class CapturedConfig(BaseException):
        pass

    cfg = SimpleNamespace(sim=SimpleNamespace(headless=True, render_interval=interval))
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
