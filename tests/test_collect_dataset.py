from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.imitation_learning import collect_dataset


def test_explicit_dataset_root_is_a_path(tmp_path):
    root = tmp_path / "custom datasets"
    args = collect_dataset.build_parser().parse_args(
        ["--task", "test", "--dataset-id", "test", "--dataset-root", str(root)]
    )
    assert args.dataset_root == root


@pytest.mark.parametrize(
    "step_dt, flags, expected_fps",
    [
        (0.01 * 2, [], 50),
        (10 / 60, [], 6),
        (0.01 * 2, ["--fps", "30"], 30),
        (0.08, ["--fps", "12"], 12),
    ],
)
def test_dataset_fps(monkeypatch, tmp_path, step_dt, flags, expected_fps):
    env = SimpleNamespace(unwrapped=SimpleNamespace(step_dt=step_dt))
    create_dataset = Mock(return_value=SimpleNamespace(fps=expected_fps))
    monkeypatch.setattr(collect_dataset, "create_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(collect_dataset, "get_features_from_env", lambda *args, **kwargs: {})
    monkeypatch.setattr(collect_dataset, "create_or_open_dataset", create_dataset)
    args = collect_dataset.build_parser().parse_args(["--task", "test", "--dataset-id", "test", *flags])

    collect_dataset.make_env_and_dataset(args, tmp_path, "test", headless=True)

    assert create_dataset.call_args.kwargs["fps"] == expected_fps


def test_fractional_task_frequency_requires_explicit_fps(monkeypatch, tmp_path):
    env = Mock()
    env.unwrapped.step_dt = 0.08
    monkeypatch.setattr(collect_dataset, "create_env", lambda *args, **kwargs: env)
    args = collect_dataset.build_parser().parse_args(["--task", "test", "--dataset-id", "test"])

    with pytest.raises(ValueError, match=r"12\.5 Hz.*--fps"):
        collect_dataset.make_env_and_dataset(args, tmp_path, "test", headless=True)
    env.close.assert_called_once()


@pytest.mark.parametrize("fps", ["0", "-1"])
def test_nonpositive_fps_is_rejected(monkeypatch, fps):
    monkeypatch.setattr("sys.argv", ["collect_dataset.py", "--task", "test", "--dataset-id", "test", "--fps", fps])
    with pytest.raises(ValueError, match="--fps must be a positive integer"):
        collect_dataset.main()


def test_realtime_option_wraps_collection_environment(monkeypatch, tmp_path):
    env = SimpleNamespace(unwrapped=SimpleNamespace(step_dt=0.02))
    dataset = SimpleNamespace(fps=50)
    features = {}
    wrapped = object()
    calls = []
    monkeypatch.setattr(collect_dataset, "create_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(collect_dataset, "get_features_from_env", lambda *args, **kwargs: features)
    create_dataset = Mock(return_value=dataset)
    monkeypatch.setattr(collect_dataset, "create_or_open_dataset", create_dataset)

    def wrap(environment, *, real_time, real_time_factor):
        calls.append((environment, real_time, real_time_factor))
        return wrapped if real_time else environment

    monkeypatch.setattr(collect_dataset, "optional_realtime_wrapper", wrap)
    parser = collect_dataset.build_parser()
    cases = [
        ([], False, wrapped, True, 1.0),
        ([], True, env, False, 1.0),
        (["--realtime", "0"], False, env, False, 1.0),
        (["--realtime", "0.5"], True, wrapped, True, 0.5),
    ]
    for flags, headless, expected, enabled, factor in cases:
        args = parser.parse_args(["--task", "agxcave/Wara-Challenge-Task-Space-v1", "--dataset-id", "test", *flags])
        result = collect_dataset.make_env_and_dataset(args, tmp_path, "test", headless=headless)
        assert result == (expected, dataset, features)
        assert create_dataset.call_args.kwargs["fps"] == 50
        assert calls[-1] == (env, enabled, factor)
