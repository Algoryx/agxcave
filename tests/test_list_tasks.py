import subprocess
import sys
from pathlib import Path


EXPECTED_TASK_IDS = {
    "AgxCave-Rock-Capturing-v0",
    "AgxCave-Rock-Capturing-Easy-v0",
    "AgxCave-Rock-Capturing-Easy-v1",
    "AgxCave-Rock-Capturing-Vision-v0",
    "AgxCave-Trenching-v0",
    "AgxCave-Trenching-Easy-v0",
    "AgxCave-Trenching-Test-v0",
    "AgxCave-Trenching-Basic-Flat-v0",
    "AgxCave-Trenching-Vision-v0",
    "AgxCave-Trenching-Vision-Easy-v0",
    "AgxCave-Excavator-Reach-v0",
    "AgxCave-Excavator-Reach-Easy-v0",
    "AgxCave-Excavator-Reach-3d-v0",
    "AgxCave-Forwarder-Navigation-v0",
    "AgxCave-Forwarder-Grasping-v0",
}


def test_list_tasks_prints_registered_agxcave_tasks():
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/list_tasks.py"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )

    printed_task_ids = {
        line.removeprefix("  - ").strip() for line in result.stdout.splitlines() if line.startswith("  - ")
    }
    present_task_ids = EXPECTED_TASK_IDS & printed_task_ids

    assert len(present_task_ids) >= 5, (
        "Expected scripts/list_tasks.py to print at least five known AGXCave tasks, "
        f"but found {len(present_task_ids)}: {sorted(present_task_ids)}\n\n"
        f"Script output:\n{result.stdout}"
    )
