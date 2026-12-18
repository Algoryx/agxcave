"""Regression for long curriculum metric names aborting SB3 console output."""

import csv
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.logger import (
    CSVOutputFormat,
    HumanOutputFormat,
    JSONOutputFormat,
    Logger,
    TensorBoardOutputFormat,
)
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxrl.sb3.callbacks import RewardBreakdownCallback


@pytest.mark.parametrize("human_readable", [False, True])
def test_long_metrics_remain_distinct_in_console_and_structured_output(tmp_path: Path, human_readable: bool):
    console = StringIO()
    filename = tmp_path / "metrics.json"
    csv_path = tmp_path / "metrics.csv"
    text_path = tmp_path / "progress.txt"
    tensorboard_path = tmp_path / "tensorboard"
    human = HumanOutputFormat(console)
    human_log = HumanOutputFormat(str(text_path), max_length=200)
    formats = [
        JSONOutputFormat(str(filename)),
        CSVOutputFormat(str(csv_path)),
        TensorBoardOutputFormat(str(tensorboard_path)),
    ]
    with CleanupStack() as cleanup:
        if not human_readable:
            cleanup.callback(human.close)
            cleanup.callback(human_log.close)
        log = Logger(str(tmp_path), [human, human_log, *formats] if human_readable else formats)
        cleanup.callback(log.close)
        callback = RewardBreakdownCallback()
        # This callback's only model dependency is its real SB3 Logger.
        callback.model = cast(BaseAlgorithm, SimpleNamespace(logger=log))
        first = "Curriculum/terrain_prog/tracking_fraction/tracking_lin_vel_x"
        second = "Curriculum/terrain_prog/tracking_fraction/tracking_ang_vel_z"
        reward_term = "long_reward_term_" + "x" * 80
        expected = {
            first: 0.5,
            second: 0.7,
            f"episode_reward/{reward_term}_a": 10.0,
            f"episode_reward_per_step/{reward_term}_a": 0.625,
            f"episode_reward/{reward_term}_b": 20.0,
            f"episode_reward_per_step/{reward_term}_b": 1.25,
        }
        for value, reward, length in ((0.2, 5.0, 10), (0.8, 15.0, 20)):
            callback.locals = {
                "infos": [
                    {
                        "episode": {
                            "l": length,
                            f"reward_{reward_term}_a": reward,
                            f"reward_{reward_term}_b": 2 * reward,
                        },
                        "extras": {first: value, second: 0.7},
                    },
                    {"episode": None, "extras": {first: 100.0}},
                ],
                "dones": [True, False],
            }
            assert callback._on_step()
        assert dict(log.name_to_value) == expected
        log.dump(12)
        if human_readable:
            for text in (console.getvalue(), text_path.read_text()):
                assert "tracking_fraction/tracking_lin_vel_x" in text
                assert "tracking_fraction/tracking_ang_vel_z" in text
                assert f"{reward_term}_a" in text
                assert f"{reward_term}_b" in text
            assert human_log.max_length == 200
        assert json.loads(filename.read_text()) == expected
        with csv_path.open() as stream:
            row = next(csv.DictReader(stream))
        assert {name: float(value) for name, value in row.items()} == expected
        events = EventAccumulator(str(tensorboard_path)).Reload()
        assert set(events.Tags()["scalars"]) == set(expected)
        for name, value in expected.items():
            event = events.Scalars(name)[0]
            assert event.step == 12
            assert event.value == pytest.approx(value)


def test_short_displayed_names_keep_existing_console_widths(tmp_path: Path):
    console = StringIO()
    human = HumanOutputFormat(console)
    wide = HumanOutputFormat(StringIO(), max_length=120)
    with CleanupStack() as cleanup:
        log = Logger(str(tmp_path), [human, wide])
        cleanup.callback(log.close)
        callback = RewardBreakdownCallback()
        callback.model = cast(BaseAlgorithm, SimpleNamespace(logger=log))
        callback.locals = {
            "infos": [
                {
                    "episode": {"l": 10, "reward_joint_position_tracking": 5.0},
                    "extras": {"Curriculum/terrain_prog/difficulty": 2.5},
                }
            ],
            "dones": [True],
        }
        assert callback._on_step()
        assert human.max_length == 36
        assert wide.max_length == 120
        log.dump(12)
        assert "joint_position_tracking" in console.getvalue()
        assert "terrain_prog/difficulty" in console.getvalue()
