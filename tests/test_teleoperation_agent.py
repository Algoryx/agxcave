"""Episode reporting without starting an interactive viewer."""

from copy import deepcopy
import logging

import pytest

from scripts.teleoperation_agent import log_episode_summary


@pytest.mark.parametrize("retained_outcome", [None, "success", "failure"])
def test_idle_teleoperation_summary_ignores_retained_task_outcomes(caplog, retained_outcome):
    extras: dict[str, object] = {"terminated": True, "truncated": False}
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
        "Episode complete: 7 steps, reward: 2.50, termination : teleoperation due to : []",
        "Episode terminated by teleoperation",
    ]
    assert info == original


@pytest.mark.parametrize("action_source", ["agent", "teleop"])
@pytest.mark.parametrize("teleop_terminated", [False, True])
@pytest.mark.parametrize("task_reason", [None, "success", "failure", "timeout"])
def test_action_summary_preserves_task_and_teleoperation_causes(caplog, action_source, teleop_terminated, task_reason):
    extras = {
        "terminated": teleop_terminated or task_reason in ("success", "failure"),
        "truncated": task_reason == "timeout",
        "Episode_Termination/success": int(task_reason == "success"),
        "Episode_Termination/failure": int(task_reason == "failure"),
        "Episode_Termination/timeout": int(task_reason == "timeout"),
    }
    if task_reason is not None:
        extras["termination_reason"] = task_reason
    info = {"extras": extras, "action_source": action_source}
    if teleop_terminated:
        info["teleop_terminate_episode"] = True
    original = deepcopy(info)

    with caplog.at_level(logging.INFO, logger="scripts.teleoperation_agent"):
        log_episode_summary(4, -1.25, info)

    reasons = [f"Episode_Termination/{task_reason}"] if task_reason else []
    expected = [
        f"Episode complete: 4 steps, reward: -1.25, termination : {task_reason or 'unknown'} due to : {reasons}"
    ]
    if teleop_terminated:
        expected.append("Episode terminated by teleoperation")
    assert caplog.messages == expected
    assert info == original
