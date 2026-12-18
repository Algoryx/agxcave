"""Shared helpers for policy playback."""

from pathlib import Path


def playback_capture_args(
    agx_args: list[str] | None, *, capture_video: bool, video_path: str | None, render_interval: int
) -> list[str]:
    """Configure session capture before the agxRender application starts."""
    args = list(agx_args or [])
    if not capture_video:
        return args
    if render_interval <= 0:
        raise ValueError("Video capture requires a positive render interval.")
    if "--captureVideo" not in args:
        args.extend(["--captureVideo", "1"])
    if "--videoName" not in args:
        path = Path(video_path or "agxcave_eval.webm")
        args.extend(["--videoName", str(path.with_suffix(".webm"))])
    return args
