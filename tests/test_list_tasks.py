import subprocess
import sys
from pathlib import Path


EXPECTED_TASK_IDS = {
    "agxcave/Lift-Cube-GoFa-v0",
    "agxcave/Lift-Cube-GoFa-Position-v0",
    "agxcave/Lift-Cube-GoFa-Velocity-v0",
    "agxcave/Lift-Cube-GoFa-Torque-v0",
    "agxcave/Rock-Capturing-v0",
    "agxcave/Rock-Capturing-Easy-v0",
    "agxcave/Rock-Capturing-Easy-v1",
    "agxcave/Rock-Capturing-Vision-v0",
    "agxcave/Trenching-v0",
    "agxcave/Trenching-Easy-v0",
    "agxcave/Trenching-Test-v0",
    "agxcave/Trenching-Basic-Flat-v0",
    "agxcave/Trenching-Vision-v0",
    "agxcave/Trenching-Vision-Easy-v0",
    "agxcave/Excavator-Reach-v0",
    "agxcave/Excavator-Reach-Easy-v0",
    "agxcave/Excavator-Reach-3d-v0",
    "agxcave/Forwarder-Navigation-v0",
    "agxcave/Forwarder-Grasping-v0",
}


def _assert_lists_expected_tasks(output: str):
    printed_task_ids = {line.removeprefix("  - ").strip() for line in output.splitlines() if line.startswith("  - ")}
    present_task_ids = EXPECTED_TASK_IDS & printed_task_ids

    assert len(present_task_ids) >= 5, (
        "Expected task listing to print at least five known AGXCave tasks, "
        f"but found {len(present_task_ids)}: {sorted(present_task_ids)}\n\n"
        f"Output:\n{output}"
    )


def test_list_tasks_script_prints_registered_agxcave_tasks():
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/list_tasks.py"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )

    _assert_lists_expected_tasks(result.stdout)


def test_list_tasks_cli_prints_registered_agxcave_tasks():
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "agxcave.cli.cli", "list-tasks"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )

    _assert_lists_expected_tasks(result.stdout)
