import argparse
import sys

from agxcave.agxrl.lerobot.cli_args import parse_lerobot_args


def test_parse_lerobot_args_removes_sync_options_and_preserves_hydra_overrides(monkeypatch):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir")
    parser.add_argument("--task-prompt")
    parser.add_argument("--num-episodes", type=int)
    parser.add_argument("--video", action="store_true")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "play_lerobot.py",
            "--run-dir",
            "outputs/groot/run",
            "--task-prompt",
            "lift cube",
            "--num-episodes",
            "1",
            "--video",
            "hydra.run.dir=.",
            "hydra.output_subdir=null",
        ],
    )

    args = parse_lerobot_args(parser)

    assert args.run_dir == "outputs/groot/run"
    assert args.task_prompt == "lift cube"
    assert args.num_episodes == 1
    assert args.video is True
    assert sys.argv == ["play_lerobot.py", "hydra.run.dir=.", "hydra.output_subdir=null"]


def test_parse_lerobot_args_removes_async_options_and_preserves_hydra_options(monkeypatch):
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-address")
    parser.add_argument("--run-dir")
    parser.add_argument("--policy-device")
    parser.add_argument("--client-device")
    parser.add_argument("--actions-per-chunk", type=int)
    parser.add_argument("--aggregate-fn-name")
    parser.add_argument("--chunk-size-threshold", type=float)
    parser.add_argument("--debug-visualize-queue-size", action="store_true")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "play_lerobot_async.py",
            "--server-address",
            "127.0.0.1:8080",
            "--run-dir",
            "outputs/groot/run",
            "--policy-device",
            "cuda",
            "--client-device",
            "cpu",
            "--actions-per-chunk",
            "16",
            "--aggregate-fn-name",
            "weighted_average",
            "--chunk-size-threshold",
            "0.5",
            "--debug-visualize-queue-size",
            "--config-name",
            "config",
            "hydra.run.dir=.",
        ],
    )

    args = parse_lerobot_args(parser)

    assert args.server_address == "127.0.0.1:8080"
    assert args.run_dir == "outputs/groot/run"
    assert args.policy_device == "cuda"
    assert args.client_device == "cpu"
    assert args.actions_per_chunk == 16
    assert args.aggregate_fn_name == "weighted_average"
    assert args.chunk_size_threshold == 0.5
    assert args.debug_visualize_queue_size is True
    assert sys.argv == ["play_lerobot_async.py", "--config-name", "config", "hydra.run.dir=."]
