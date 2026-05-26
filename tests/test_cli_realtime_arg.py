import argparse

import pytest

from agxcave.cli.argparse_helper import add_realtime_arg, resolve_realtime_arg


def parse_realtime_args(args: list[str]):
    parser = argparse.ArgumentParser()
    add_realtime_arg(parser)
    return parser.parse_args(args)


def test_realtime_arg_is_none_when_omitted():
    args = parse_realtime_args([])

    assert args.realtime is None


def test_realtime_arg_accepts_enabled_and_disabled_values():
    assert parse_realtime_args(["--realtime", "1"]).realtime == 1
    assert parse_realtime_args(["--realtime", "0"]).realtime == 0


def test_realtime_arg_rejects_other_values():
    with pytest.raises(SystemExit):
        parse_realtime_args(["--realtime", "2"])


def test_resolve_realtime_arg_defaults_to_not_headless():
    assert resolve_realtime_arg(None, headless=False) is True
    assert resolve_realtime_arg(None, headless=True) is False


def test_resolve_realtime_arg_respects_explicit_values():
    assert resolve_realtime_arg(1, headless=True) is True
    assert resolve_realtime_arg(0, headless=False) is False
