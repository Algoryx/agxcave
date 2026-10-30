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
    for flag, expected in (([], env), (["--realtime", "0.5"], wrapped)):
        args = parser.parse_args(["--dataset-id", "test", *flag])
        result = collect_dataset.make_env_and_dataset(args, tmp_path, "test")
        assert result == (expected, dataset, features)

    assert calls == [(env, False, 1.0), (env, True, 0.5)]
