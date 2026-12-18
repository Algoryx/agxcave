from multiprocessing.pool import ThreadPool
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
    "step_dt, flags, expected_fps, expected_warning",
    [
        (0.01 * 2, [], 50, None),
        (10 / 60, [], 6, None),
        (0.01 * 2, ["--fps", "30"], 30, None),
        (0.08, ["--fps", "20"], 20, None),
        (0.08, [], 12, "12.5 Hz"),
        (1 / 12.8, [], 13, "12.8 Hz"),
        (2.5, [], 1, "0.4 Hz"),
    ],
)
def test_dataset_fps(monkeypatch, tmp_path, caplog, step_dt, flags, expected_fps, expected_warning):
    env = SimpleNamespace(unwrapped=SimpleNamespace(step_dt=step_dt))
    create_dataset = Mock(return_value=SimpleNamespace(fps=expected_fps))
    monkeypatch.setattr(collect_dataset, "create_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(collect_dataset, "get_features_from_env", lambda *args, **kwargs: {})
    monkeypatch.setattr(collect_dataset, "create_or_open_dataset", create_dataset)
    args = collect_dataset.build_parser().parse_args(["--task", "test", "--dataset-id", "test", *flags])

    collect_dataset.make_env_and_dataset(args, tmp_path, "test", headless=True)

    assert create_dataset.call_args.kwargs["fps"] == expected_fps
    if expected_warning is None:
        assert "command frequency" not in caplog.text
    else:
        assert expected_warning in caplog.text
        assert f"rounded to {expected_fps} FPS" in caplog.text
        assert "drift" in caplog.text
        assert "timestep or decimation" in caplog.text


@pytest.mark.parametrize("existing, command_hz, fps", [(False, 12.5, 12), (True, 12.5, 30), (True, 50, 60)])
def test_frequency_warning_when_appending(monkeypatch, tmp_path, caplog, existing, command_hz, fps):
    output_root = tmp_path / "test"
    if existing:
        output_root.mkdir()
    env = SimpleNamespace(unwrapped=SimpleNamespace(step_dt=1 / command_hz))
    monkeypatch.setattr(collect_dataset, "create_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(collect_dataset, "get_features_from_env", lambda *args, **kwargs: {})
    dataset = SimpleNamespace(fps=fps)
    monkeypatch.setattr(collect_dataset, "create_or_open_dataset", lambda **kwargs: dataset)
    args = collect_dataset.build_parser().parse_args(["--task", "test", "--dataset-id", "test"])

    collect_dataset.make_env_and_dataset(args, output_root, "test", on_exist="append", headless=True)

    assert f"{command_hz} Hz" in caplog.text
    if existing:
        assert f"existing dataset uses {fps} FPS" in caplog.text
        assert "Appended episodes will retain this rate" in caplog.text
        assert "collecting a new dataset" in caplog.text
        assert "timestep or decimation" not in caplog.text
        assert "rounded" not in caplog.text
    else:
        assert f"rounded to {fps} FPS" in caplog.text
        assert "timestep or decimation" in caplog.text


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


def test_parallel_collection_reports_worker_validation_error(monkeypatch, tmp_path):
    def reject_depth(*args):
        raise ValueError("LeRobot collection requires a finite 'invalid_value'")

    monkeypatch.setattr(collect_dataset, "collect_worker_dataset", reject_depth)
    monkeypatch.setattr(collect_dataset.mp, "get_context", lambda method: SimpleNamespace(Pool=ThreadPool))
    args = collect_dataset.build_parser().parse_args(["--task", "test-task", "--dataset-id", "test"])

    with pytest.raises(ValueError, match="requires a finite 'invalid_value'"):
        collect_dataset.collect_worker_datasets(args, [1, 1], tmp_path)
