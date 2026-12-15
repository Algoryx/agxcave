from multiprocessing.pool import ThreadPool
from types import SimpleNamespace

import pytest

from scripts.imitation_learning import collect_dataset


def test_realtime_option_wraps_collection_environment(monkeypatch, tmp_path):
    env = object()
    dataset = object()
    features = {}
    wrapped = object()
    calls = []
    monkeypatch.setattr(collect_dataset, "create_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(collect_dataset, "get_features_from_env", lambda *args, **kwargs: features)
    monkeypatch.setattr(collect_dataset, "create_or_open_dataset", lambda *args, **kwargs: dataset)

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
        assert calls[-1] == (env, enabled, factor)


def test_parallel_collection_reports_worker_validation_error(monkeypatch, tmp_path):
    def reject_depth(*args):
        raise ValueError("LeRobot collection requires a finite 'invalid_value'")

    monkeypatch.setattr(collect_dataset, "collect_worker_dataset", reject_depth)
    monkeypatch.setattr(collect_dataset.mp, "get_context", lambda method: SimpleNamespace(Pool=ThreadPool))
    args = collect_dataset.build_parser().parse_args(["--task", "test-task", "--dataset-id", "test"])

    with pytest.raises(ValueError, match="requires a finite 'invalid_value'"):
        collect_dataset.collect_worker_datasets(args, [1, 1], tmp_path)
