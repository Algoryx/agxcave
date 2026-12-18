import pytest

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for OpenPLX asset tests.")

from agxcave.agxenvs.assets.GoFa.gofa import (
    GOFA_5_SCHUNK_EGPC_FINGER2_CFG,
)
from agxcave.agxenvs.utils.cleanup import CleanupStack


def test_openplx_bundle_reference_without_bundle_path_fails(application):
    cfg = GOFA_5_SCHUNK_EGPC_FINGER2_CFG.copy()
    cfg.plx_cfg.additional_bundle_paths = ()

    with pytest.raises(Exception):
        cfg.class_type(cfg)


def test_openplx_bundle_reference_with_bundle_path_succeeds(application):
    cfg = GOFA_5_SCHUNK_EGPC_FINGER2_CFG.copy()
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)

        assert asset is not None
