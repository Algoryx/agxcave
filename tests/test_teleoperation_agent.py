import logging
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import gymnasium as gym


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
                "teleop_terminate_episode": False,
            },
            {
                "extras": {"Episode_Termination/success": 0, "Episode_Termination/teleoperation": 1},
                "teleop_terminate_episode": True,
            },
            {
                "extras": {
                    "Episode_Termination/fail": 1,
                    "Episode_Termination/teleoperation": 1,
                    "termination_reason": "fail",
                },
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
    assert "termination: manual due to: ['manual termination']" in summaries[1]
    assert "termination: fail due to: ['Episode_Termination/fail', 'Episode_Termination/teleoperation']" in summaries[2]
