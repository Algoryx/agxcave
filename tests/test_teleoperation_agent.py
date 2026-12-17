"""Episode reporting without starting an interactive viewer."""

from copy import deepcopy
import logging
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import gymnasium as gym
import pytest

from scripts.teleoperation_agent import log_episode_summary


@pytest.mark.parametrize("retained_outcome", [None, "success", "failure"])
def test_idle_teleoperation_summary_ignores_retained_task_outcomes(caplog, retained_outcome):
    extras: dict[str, object] = {"terminated": True, "truncated": False, "Episode_Termination/teleoperation": 1}
    if retained_outcome is not None:
        extras.update(
            termination_reason=retained_outcome,
            **{f"Episode_Termination/{retained_outcome}": 1},
        )
    info = {"extras": extras, "action_source": "none", "teleop_terminate_episode": True}
    original = deepcopy(info)

    with caplog.at_level(logging.INFO, logger="scripts.teleoperation_agent"):
        log_episode_summary(7, 2.5, info)

    assert caplog.messages == [
        "Episode complete: 7 steps, reward: 2.50, termination: manual due to: ['Episode_Termination/teleoperation']",
        "Episode terminated by teleoperation",
    ]
    assert info == original


@pytest.mark.parametrize("action_source", ["agent", "teleop"])
@pytest.mark.parametrize("teleop_terminated", [False, True])
@pytest.mark.parametrize(
    ("task_reason", "task_outcome"),
    [(None, None), ("success", "success"), ("failure", "failure"), ("timeout", "timeout"), ("timeout", None)],
)
def test_action_summary_preserves_task_and_teleoperation_causes(
    caplog, action_source, teleop_terminated, task_reason, task_outcome
):
    extras = {
        "terminated": teleop_terminated or task_reason in ("success", "failure"),
        "truncated": task_reason == "timeout",
        "Episode_Termination/success": int(task_reason == "success"),
        "Episode_Termination/failure": int(task_reason == "failure"),
        "Episode_Termination/timeout": int(task_reason == "timeout"),
        "Episode_Termination/teleoperation": int(teleop_terminated),
    }
    if task_outcome is not None:
        extras["termination_reason"] = task_outcome
    info = {"extras": extras, "action_source": action_source}
    if teleop_terminated:
        info["teleop_terminate_episode"] = True
    original = deepcopy(info)

    with caplog.at_level(logging.INFO, logger="scripts.teleoperation_agent"):
        log_episode_summary(4, -1.25, info)

    reasons = [f"Episode_Termination/{task_reason}"] if task_reason else []
    if teleop_terminated:
        reasons.append("Episode_Termination/teleoperation")
    outcome = task_outcome or ("manual" if teleop_terminated else "unknown")
    expected = [f"Episode complete: 4 steps, reward: -1.25, termination: {outcome} due to: {reasons}"]
    if teleop_terminated:
        expected.append("Episode terminated by teleoperation")
    assert caplog.messages == expected
    assert info == original


def test_teleoperation_agent_reports_manual_and_task_outcomes(monkeypatch, caplog):
    script = Path(__file__).resolve().parents[1] / "scripts" / "teleoperation_agent.py"
    outcomes = iter(
        [
            {
                "extras": {
                    "Episode_Termination/success": 1,
                    "Episode_Termination/teleoperation": 0,
                    "termination_reason": "success",
                },
                "action_source": "teleop",
                "teleop_terminate_episode": False,
            },
            {
                "extras": {"Episode_Termination/success": 0, "Episode_Termination/teleoperation": 1},
                "action_source": "none",
                "teleop_paused": True,
                "teleop_terminate_episode": True,
            },
            {
                "extras": {
                    "Episode_Termination/fail": 1,
                    "Episode_Termination/teleoperation": 1,
                    "termination_reason": "fail",
                },
                "action_source": "teleop",
                "teleop_terminate_episode": True,
            },
        ]
    )
    env = SimpleNamespace(
        reset=lambda: (None, {}),
        step=lambda _: (None, 0.0, True, False, next(outcomes)),
        close=lambda: None,
    )
    monkeypatch.setattr(gym, "make", lambda *_args, **_kwargs: env)
    monkeypatch.setattr(logging, "basicConfig", lambda **_kwargs: None)
    monkeypatch.setattr(
        sys, "argv", [str(script), "--task", "agxcave/Rock-Capturing-v0", "--num-episodes", "3", "--realtime", "0"]
    )

    with caplog.at_level(logging.INFO):
        runpy.run_path(str(script), run_name="__main__")

    summaries = [message for message in caplog.messages if message.startswith("Episode complete:")]
    assert len(summaries) == 3
    assert "termination: success due to: ['Episode_Termination/success']" in summaries[0]
    assert summaries[1] == (
        "Episode complete: 0 steps, reward: 0.00, termination: manual due to: ['Episode_Termination/teleoperation']"
    )
    assert "termination: fail due to: ['Episode_Termination/fail', 'Episode_Termination/teleoperation']" in summaries[2]
