"""Verify LeRobot environment creation registers tasks in a fresh process."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def test_lerobot_environment_creation_registers_tasks():
    script = dedent(
        """
        from unittest.mock import patch

        import gymnasium as gym

        from agxcave.agxrl.lerobot.environment import create_env

        task = "agxcave/Wara-Challenge-Task-Space-v1"

        class ConfigReached(Exception):
            pass

        def check_registration(task_name, **kwargs):
            assert task_name == task
            assert gym.spec(task_name).id == task
            raise ConfigReached

        # Exercise the shared sync/async factory up to config resolution without
        # creating a simulation. Import order in other tests cannot register tasks.
        with patch("agxcave.agxrl.lerobot.environment.parse_env_cfg", side_effect=check_registration):
            try:
                create_env(task, "policy", headless=True)
            except ConfigReached:
                pass
            else:
                raise AssertionError("Environment creation did not resolve the task config")
        """
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
