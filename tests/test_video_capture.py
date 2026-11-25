"""Native capture regression: episode resets must not suppress subsequent frames."""

import shutil
import subprocess
from pathlib import Path

import pytest

from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, ResetRelaxationCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class _CaptureSceneCfg(InteractiveSceneCfg):
    scene_decorator: SceneDecoratorCfg = SceneDecoratorCfg(enable_shaders=False)
    box: BoxRigidBodyCfg = BoxRigidBodyCfg(motion_control="static")


@pytest.mark.parametrize("render_relaxation", [False, True])
def test_video_capture_collects_frames_after_episode_reset(tmp_path: Path, render_relaxation: bool):
    """Exercise real scene resets with a single encoder and unequal episode lengths."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("Native video capture requires ffmpeg on PATH.")

    video_path = tmp_path / "episode_resets.mp4"
    measurements = []
    # Flush encoding before the scene and simulation close, including when scene setup fails.
    # Context managers in a with-statement exit from right-to-left, therefore
    # capture_cleanup runs its callbacks before cleanup.
    with CleanupStack() as cleanup, CleanupStack() as capture_cleanup:
        context = SimulationContext(
            SimulationCfg(headless=True, render_interval=1, dt=1.0 / 60.0),
            agx_args=[
                "--captureVideo",
                "1",
                "--videoName",
                str(video_path),
                "--synchronize",
                "1",
                "--window",
                "320",
                "240",
            ],
        )
        cleanup.callback(context.close)
        app = context.app
        assert app is not None, "AGX application did not initialize."
        capture = app.getVideoServerCapture()
        assert capture is not None, "Video capture did not initialize."

        def stop_capture():
            assert capture.stopProcess(), "FFmpeg exited unsuccessfully."

        capture_cleanup.callback(stop_capture)
        scene_cfg = _CaptureSceneCfg()
        if render_relaxation:
            # Capture during settling, then rewind again before the episode.
            # Twelve settling steps exceed the six-step early-frame window.
            scene_cfg.box.relaxation = RelaxationCfg()
            scene_cfg.reset_relaxation = ResetRelaxationCfg(max_steps=12, stable_steps=12, render_relaxation=True)
        scene = InteractiveScene(scene_cfg, sim_ctx=context)
        cleanup.callback(scene.close)
        assert capture.getEnableSyncWithSimulation(), "This regression requires simulation-time capture."
        assert capture.getFps() == pytest.approx(30.0)

        for steps in (60, 30, 90):
            frames_before_reset = capture.getImageNum()
            scene.reset()
            relaxation = scene.post_reset_relaxation()
            assert relaxation.steps == (12 if render_relaxation else 0)
            assert context.sim.getTimeStamp() == pytest.approx(0.0)
            frames_before = capture.getImageNum()
            # A rewind must retain prior frames, including when settling draws.
            expected_settling_frames = 6 if render_relaxation else 0
            assert frames_before - frames_before_reset == pytest.approx(expected_settling_frames, abs=1)
            early_frames = 0
            for step in range(1, steps + 1):
                context.step(render=True)
                if step == 6:
                    early_frames = capture.getImageNum() - frames_before
            total_frames = capture.getImageNum() - frames_before
            measurements.append((early_frames, total_frames))

        captured_frames = capture.getImageNum()
        assert measurements[0][1] > 0, "Capture did not initialize; this is not an episode reset regression."
        assert all(early > 0 for early, _total in measurements), (
            f"Capture skipped the beginning of an episode after reset: {measurements}"
        )
        assert [total for _early, total in measurements] == pytest.approx([30, 15, 45], abs=1)

    # Check the finalized recording, not just frames queued for the encoder.
    decoded = subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(video_path), "-an", "-f", "framecrc", "-"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    encoded_frames = sum(line.startswith("0,") for line in decoded.stdout.splitlines())
    assert encoded_frames == captured_frames, "The recording lost or overwrote captured episode frames."
