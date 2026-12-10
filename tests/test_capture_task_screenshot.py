"""Check screenshot capture orchestration without opening a graphics session."""

from pathlib import Path
from types import SimpleNamespace

import agxRender
import gymnasium as gym
from PIL import Image
import pytest

from agxcave.agxenvs.utils import parse_cfg
from scripts.capture_task_screenshot import capture_task


class CaptureEnvironment:
    def __init__(self, app: agxRender.Application, directory: Path, *, result: str = "success") -> None:
        self.app = app
        # beginSession consumes these options; setters after startup do not
        # change image capture in the active native viewer session.
        self.capture_enabled = app.options().captureImage
        self.unwrapped = self
        self.directory = directory
        self.result = result
        self.closed = False
        self.frames = 0
        self.seed: int | None = None

    def reset(self, *, seed: int) -> None:
        self.seed = seed

    def render(self) -> None:
        if self.result == "render_error":
            raise RuntimeError("Viewer session ended")
        if self.capture_enabled:
            self.frames += 1

    def close(self) -> None:
        self.closed = True
        if not self.frames or self.result == "missing":
            return
        # Native GPU readbacks and the image writer are flushed on session close.
        for index in range(1, 3):
            image = Image.new("RGB", (960, 540), "black")
            if self.result != "blank":
                image.putpixel((0, 0), (index, 0, 0))
            image.save(self.directory / f"screenshot_{index:06d}.png")


@pytest.fixture
def capture_setup(monkeypatch: pytest.MonkeyPatch):
    config = SimpleNamespace(
        seed=None,
        scene=SimpleNamespace(
            scene_decorator=SimpleNamespace(actions_to_screen=True, observations_to_screen=True, rewards_to_screen=True)
        ),
    )
    monkeypatch.setattr(parse_cfg, "parse_env_cfg", lambda *args, **kwargs: config)
    environments = []

    def install(result: str = "success") -> list[CaptureEnvironment]:
        def make(task_id, *, cfg, agx_args):
            assert task_id == "agxcave/Lift-Cube-Franka-v0"
            assert cfg.seed == 0
            assert not any(vars(cfg.scene.scene_decorator).values())
            # Use the real native parser, without starting a graphics session.
            app = agxRender.Application()
            assert app.parseArgumentList(agx_args)
            options = app.options()
            assert not options.captureSync
            assert options.captureImageFiletype == "png"
            assert (options.width, options.height) == (960, 540)
            directory = Path(options.captureImageDirectory)
            environment = CaptureEnvironment(app, directory, result=result)
            environments.append(environment)
            return environment

        monkeypatch.setattr(gym, "make", make)
        return environments

    return install


def test_capture_waits_for_close_and_uses_latest_image(tmp_path: Path, capture_setup) -> None:
    environments = capture_setup()
    output = tmp_path / "nested" / "task.png"

    capture_task("agxcave/Lift-Cube-Franka-v0", output)

    assert environments[0].closed
    assert environments[0].seed == 0
    with Image.open(output) as image:
        assert image.size == (960, 540)
        assert image.getpixel((0, 0)) == (2, 0, 0)
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize("result, message", [("missing", "did not write"), ("blank", "is blank")])
def test_capture_failure_preserves_existing_screenshot(
    tmp_path: Path, capture_setup, result: str, message: str
) -> None:
    environments = capture_setup(result)
    output = tmp_path / "task.png"
    output.write_bytes(b"existing screenshot")

    with pytest.raises(RuntimeError, match=message):
        capture_task("agxcave/Lift-Cube-Franka-v0", output)

    assert environments[0].closed
    assert output.read_bytes() == b"existing screenshot"
    assert list(tmp_path.iterdir()) == [output]


def test_render_failure_closes_environment(tmp_path: Path, capture_setup) -> None:
    environments = capture_setup("render_error")

    with pytest.raises(RuntimeError, match="Viewer session ended"):
        capture_task("agxcave/Lift-Cube-Franka-v0", tmp_path / "task.png")

    assert environments[0].closed
    assert not list(tmp_path.iterdir())
