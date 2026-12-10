"""Native capture regression: episode resets must not suppress subsequent frames."""

import shutil
import subprocess
import time
from pathlib import Path

import pytest

from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, ResetRelaxationCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxrl.playback import playback_capture_args


@configclass
class _CaptureSceneCfg(InteractiveSceneCfg):
    scene_decorator: SceneDecoratorCfg = SceneDecoratorCfg()
    box: BoxRigidBodyCfg = BoxRigidBodyCfg(motion_control="static")


def test_playback_capture_args_preserve_explicit_options():
    original = ["--videoName", "custom.webm", "--synchronize", "0"]
    assert playback_capture_args(original, capture_video=True, video_path=None, render_interval=1) == [
        *original,
        "--captureVideo",
        "1",
    ]
    assert original == ["--videoName", "custom.webm", "--synchronize", "0"]
    assert playback_capture_args(None, capture_video=True, video_path=None, render_interval=1) == [
        "--captureVideo",
        "1",
        "--videoName",
        "agxcave_eval.webm",
    ]
    with pytest.raises(ValueError, match="positive render interval"):
        playback_capture_args(None, capture_video=True, video_path=None, render_interval=0)


@pytest.mark.requires_gpu
@pytest.mark.parametrize("render_relaxation", [False, True])
def test_video_capture_collects_frames_after_episode_reset(tmp_path: Path, render_relaxation: bool):
    """Exercise real scene resets with a single encoder and unequal episode lengths."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("Native video capture requires ffmpeg on PATH.")

    video_path = tmp_path / "episode_resets.webm"

    def captured_image_count():
        return len(list(tmp_path.glob("frame_*.jpg")))

    measurements = []
    # Closing the context flushes the native writers while the scene is still alive.
    with CleanupStack() as scene_cleanup, CleanupStack() as context_cleanup:
        context = SimulationContext(
            SimulationCfg(headless=True, render_interval=1, dt=1.0 / 60.0),
            agx_args=[
                "--captureVideo",
                "1",
                "--videoName",
                str(video_path),
                "--synchronize",
                "1",
                "--width",
                "320",
                "--height",
                "240",
                "--captureFPS",
                "30",
                "--captureImage",
                "1",
                "--captureDirectory",
                str(tmp_path),
                "--captureImageName",
                "frame",
            ],
        )
        context_cleanup.callback(context.close)
        app = context.app
        assert app is not None, "AGX application did not initialize."

        def settled_image_count(minimum: int = 0):
            # GPU readbacks need later render frames, and JPEGs are written by a
            # background thread. Render at the current simulation timestamp to
            # drain both queues without advancing simulation time.
            deadline = time.monotonic() + 5.0
            count = captured_image_count()
            last_change = time.monotonic()
            while time.monotonic() < deadline:
                assert app.stepFrame(), "Viewer ended while waiting for captured images."
                current = captured_image_count()
                if current != count:
                    count = current
                    last_change = time.monotonic()
                if count >= minimum and time.monotonic() - last_change >= 0.1:
                    return count
                time.sleep(0.01)
            pytest.fail(f"Capture did not settle: expected at least {minimum} images, found {count}.")

        scene_cfg = _CaptureSceneCfg()
        if render_relaxation:
            # Capture during settling, then rewind again before the episode.
            # Twelve settling steps exceed the six-step early-frame window.
            scene_cfg.box.relaxation = RelaxationCfg()
            scene_cfg.reset_relaxation = ResetRelaxationCfg(max_steps=12, stable_steps=12, render_relaxation=True)
        scene = InteractiveScene(scene_cfg, sim_ctx=context)
        scene_cleanup.callback(scene.close)
        assert app.options().captureSync, "This regression requires simulation-time capture."
        assert app.options().captureFPS == pytest.approx(30.0)

        # The first render frames initialize the capture target. Establish that
        # capture works before testing rewinds, keeping the same encoder alive.
        for _ in range(120):
            context.step(render=True)
            if captured_image_count() >= 3:
                break
        settled_image_count(minimum=3)

        for steps in (60, 30, 90):
            frames_before_reset = settled_image_count()
            scene.reset()
            relaxation = scene.post_reset_relaxation()
            assert relaxation.steps == (12 if render_relaxation else 0)
            assert context.sim.getTimeStamp() == pytest.approx(0.0)
            # A rewind must retain prior frames, including when settling draws.
            expected_settling_frames = 6 if render_relaxation else 0
            frames_before = settled_image_count(minimum=frames_before_reset + max(expected_settling_frames - 1, 0))
            assert frames_before - frames_before_reset == pytest.approx(expected_settling_frames, abs=1)
            early_frames = 0
            for step in range(1, steps + 1):
                context.step(render=True)
                if step == 6:
                    early_frames = settled_image_count(minimum=frames_before + 2) - frames_before
            total_frames = settled_image_count(minimum=frames_before + steps // 2 - 1) - frames_before
            measurements.append((early_frames, total_frames))

        assert measurements[0][1] > 0, "Capture did not initialize; this is not an episode reset regression."
        assert all(early > 0 for early, _total in measurements), (
            f"Capture skipped the beginning of an episode after reset: {measurements}"
        )
        assert [total for _early, total in measurements] == pytest.approx([30, 15, 45], abs=1)

    # Both native writers have flushed on endSession, including the last GPU
    # readbacks. Count files now so they match the finalized recording.
    captured_frames = captured_image_count()
    decoded = subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(video_path), "-an", "-f", "framecrc", "-"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    encoded_frames = sum(line.startswith("0,") for line in decoded.stdout.splitlines())
    assert encoded_frames == captured_frames, "The recording lost or overwrote captured episode frames."
