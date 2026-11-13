import argparse

import pytest

from agxcave.cli.argparse_helper import add_rcs_arg, add_realtime_arg, build_agx_args, realtime_from_args


def parse_realtime_args(args: list[str]):
    parser = argparse.ArgumentParser()
    add_realtime_arg(parser)
    return parser.parse_args(args)


def parse_rcs_args(args: list[str]):
    parser = argparse.ArgumentParser()
    add_rcs_arg(parser)
    return parser.parse_args(args)


def test_realtime_arg_is_none_when_omitted():
    args = parse_realtime_args([])

    assert args.realtime is None


def test_realtime_arg_accepts_enabled_and_disabled_values():
    assert parse_realtime_args(["--realtime", "1"]).realtime == 1
    assert parse_realtime_args(["--realtime", "0"]).realtime == 0


def test_realtime_arg_rejects_other_values():
    with pytest.raises(SystemExit):
        parse_realtime_args(["--realtime", "-1"])


def test_realtime_factor_arg():
    assert parse_realtime_args(["--realtime", "0.5"]).realtime == 0.5
    assert parse_realtime_args(["--realtime", "2"]).realtime == 2.0


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "invalid"])
def test_realtime_factor_arg_rejects_invalid_values(value):
    with pytest.raises(SystemExit):
        parse_realtime_args(["--realtime", value])


def test_realtime_from_args_defaults_to_not_headless():
    args = argparse.Namespace(realtime=None, headless=False)

    assert realtime_from_args(args) == 1.0


def test_realtime_from_args_defaults_to_not_realtime_when_headless():
    args = argparse.Namespace(realtime=None, headless=True)

    assert realtime_from_args(args) == 0.0


def test_realtime_from_args_defaults_to_not_headless_when_args_are_missing():
    args = argparse.Namespace()

    assert realtime_from_args(args) == 1.0


def test_realtime_from_args_respects_explicit_values():
    assert realtime_from_args(argparse.Namespace(realtime=1, headless=True)) == 1.0
    assert realtime_from_args(argparse.Namespace(realtime=0, headless=False)) == 0.0
    assert realtime_from_args(argparse.Namespace(realtime=0.5, headless=True)) == 0.5


def test_rcs_arg_is_false_when_omitted():
    args = parse_rcs_args([])

    assert args.rcs is False


def test_rcs_arg_is_true_when_present():
    args = parse_rcs_args(["--rcs"])

    assert args.rcs is True


def test_build_agx_args_does_not_add_rcs_by_default():
    assert build_agx_args(["--useShadows"]) == ["--useShadows"]


def test_build_agx_args_adds_rcs_and_port_range_for_rcs_arg():
    assert build_agx_args(["--useShadows"], rcs=True) == [
        "--useShadows",
        "--rcs",
        "--portRange",
        "5656",
        "5658",
    ]


def test_build_agx_args_adds_port_range_for_passthrough_rcs():
    assert build_agx_args(["--", "--rcs"]) == ["--rcs", "--portRange", "5656", "5658"]


def test_build_agx_args_does_not_duplicate_existing_port_range():
    assert build_agx_args(["--rcs", "--portRange", "6000", "6002"], rcs=True) == [
        "--rcs",
        "--portRange",
        "6000",
        "6002",
    ]
