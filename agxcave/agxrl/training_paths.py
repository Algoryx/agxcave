"""Task identity in training output paths, without simulation imports."""

import re


def task_output_path(task_name: str) -> str:
    """Return a validated relative folder path for a task."""
    task_id = task_name.rsplit(":", 1)[-1]
    if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", task_id) or any(
        component in {".", ".."} or component.endswith(".") for component in task_id.split("/")
    ):
        raise ValueError(f"Invalid task ID for a training output path: {task_name!r}")
    return task_id.removeprefix("agxcave/")
