import argparse


def _nonnegative_int(value: str) -> int:
    interval = int(value)
    if interval < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return interval


def add_common_options(parser: argparse.ArgumentParser, *, include_device: bool = True) -> None:
    """Add arguments shared by all playback sources."""
    parser.add_argument("task", help="AGX Cave task identifier.")
    parser.add_argument("--num-episodes", type=int, default=10, help="Number of evaluation episodes.")
    parser.add_argument("--video", action="store_true", help="Capture evaluation video.")
    if include_device:
        parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on.")
    parser.add_argument("--headless", action="store_true", help="Play without a visible window.")
    parser.add_argument(
        "--render-interval",
        type=_nonnegative_int,
        default=None,
        help="Simulation steps between rendered frames. 0 disables rendering (requires --headless, without "
        "--video). Defaults to the saved/configured interval, with at least 1 for visible playback or video.",
    )
