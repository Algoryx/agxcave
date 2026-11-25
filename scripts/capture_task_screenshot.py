"""Capture a bundled task's initial scene using its configured viewer camera."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast


def capture_task(task_id: str, output: Path) -> None:
    """Render a seeded reset state without running a policy or advancing actions."""
    import agx
    import agxOSG
    from agxPythonModules.utils.numpy_utils import create_numpy_array
    import gymnasium as gym
    import numpy as np

    import agxcave.agxtasks  # noqa: F401 - register bundled tasks
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg(task_id, device="cpu", headless=True, render_interval=1)
    cfg.seed = 0
    if cfg.scene.scene_decorator is not None:
        cfg.scene.scene_decorator.actions_to_screen = False
        cfg.scene.scene_decorator.observations_to_screen = False
        cfg.scene.scene_decorator.rewards_to_screen = False

    env = gym.make(task_id, cfg=cfg, agx_args=["--window", "960", "540"])
    base = cast(ManagerBasedEnv, env.unwrapped)
    target = None
    try:
        env.reset(seed=0)
        timer = agx.HighAccuracyTimer(True)
        for _ in range(3):
            base.app.executeOneStepWithGraphics(timer)

        target = agxOSG.RenderToImage(960, 540)
        base.app.addRenderTarget(target)
        target.setViewMatrixFromOtherCamera(base.app.getCamera())
        camera = base.app.getCameraData()
        target.setProjectionMatrixAsPerspective(
            camera.fieldOfView, 960 / 540, camera.nearClippingPlane, camera.farClippingPlane
        )
        for _ in range(3):
            base.app.executeOneStepWithGraphics(timer)

        pixels = create_numpy_array(target.getImageData(), (540, 960, 4), np.uint8)
        if not np.any(pixels[:, :, :3] != pixels[0, 0, :3]):
            raise RuntimeError(f"Screenshot for {task_id} is blank; check OpenGL and display access.")

        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        # Keep an existing screenshot until the replacement has been rendered.
        with TemporaryDirectory(prefix=".capture-", dir=output.parent) as directory:
            screenshot = Path(directory) / "screenshot.png"
            if not target.saveImage(str(screenshot)) or not screenshot.is_file():
                raise RuntimeError(f"AGX did not write a screenshot for {task_id}; check the OpenGL display.")
            screenshot.replace(output)
    finally:
        if target is not None:
            base.app.removeRenderTarget(target)
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Registered task ID.")
    parser.add_argument("output", type=Path, help="Destination PNG file.")
    args = parser.parse_args()
    capture_task(args.task, args.output)


if __name__ == "__main__":
    main()
