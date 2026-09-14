import pytest

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for OpenPLX asset tests.")

from agxcave.agxenvs.assets.GoFa.gofa import (
    GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG,
)


def test_openplx_bundle_reference_without_bundle_path_fails(application):
    cfg = GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG.copy()
    cfg.plx_cfg.additional_bundle_paths = ()

    with pytest.raises(Exception):
        cfg.class_type(cfg)


def test_openplx_bundle_reference_with_bundle_path_succeeds(application):
    cfg = GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG.copy()
    asset = None

    try:
        asset = cfg.class_type(cfg)

        assert asset is not None
    finally:
        if asset is not None:
            asset.close()
