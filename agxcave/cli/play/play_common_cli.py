import argparse


def add_common_options(parser: argparse.ArgumentParser) -> None:
    """Add arguments shared by all playback sources."""
    parser.add_argument("task", help="AGXCave task identifier.")
    parser.add_argument("--num-episodes", type=int, default=10, help="Number of evaluation episodes.")
    parser.add_argument("--video", action="store_true", help="Capture evaluation video.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on.")
