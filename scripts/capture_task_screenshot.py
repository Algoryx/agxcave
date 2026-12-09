"""Capture a bundled task's initial scene using its configured viewer camera."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast


def capture_task(task_id: str, output: Path) -> None:
    """Render a seeded reset state without running a policy or advancing actions."""
    import gymnasium as gym
    import numpy as np
    from PIL import Image

    import agxcave.agxtasks  # noqa: F401 - register bundled tasks
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg(task_id, device="cpu", headless=True, render_interval=1)
    cfg.seed = 0
    if cfg.scene.scene_decorator is not None:
        cfg.scene.scene_decorator.actions_to_screen = False
        cfg.scene.scene_decorator.observations_to_screen = False
        cfg.scene.scene_decorator.rewards_to_screen = False

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep an existing screenshot until the replacement has been rendered.
    with TemporaryDirectory(prefix=".capture-", dir=output.parent) as directory:
        env = gym.make(
            task_id,
            cfg=cfg,
            agx_args=[
                "--width",
                "960",
                "--height",
                "540",
                # The native viewer consumes capture options at session startup.
                "--captureImage",
                "1",
                "--captureDirectory",
                directory,
                "--captureImageName",
                "screenshot",
                "--captureFiletype",
                "png",
                # Capture every rendered frame while simulation time stays fixed.
                "--synchronize",
                "0",
            ],
        )
        base = cast(ManagerBasedEnv, env.unwrapped)
        try:
            env.reset(seed=0)
            # Allow the renderer to initialize and capture the settled reset state.
            for _ in range(9):
                base.render()
        finally:
            # Session teardown flushes pending GPU readbacks and the PNG writer.
            env.close()

        screenshots = sorted(Path(directory).glob("screenshot_*.png"))
        if not screenshots:
            raise RuntimeError(
                f"AGX did not write a screenshot for {task_id}; native image capture produced no PNG files."
            )
        screenshot = screenshots[-1]
        with Image.open(screenshot) as image:
            pixels = np.asarray(image.convert("RGB"))
        if not np.any(pixels != pixels[0, 0]):
            raise RuntimeError(f"Screenshot for {task_id} is blank; check the graphics device.")
        screenshot.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Registered task ID.")
    parser.add_argument("output", type=Path, help="Destination PNG file.")
    args = parser.parse_args()
    capture_task(args.task, args.output)


if __name__ == "__main__":
    main()
