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
