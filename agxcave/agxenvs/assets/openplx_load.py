from __future__ import annotations

from typing import TYPE_CHECKING

import agxOpenPLX
import agxSDK
import agxOSG
from agxPythonModules.utils.environment import application, root

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg


class OpenPLXLoad:
    def __init__(self, cfg: OpenPLXLoadCfg) -> None:
        self.cfg = cfg

    def _build_options(self) -> agxOpenPLX.OptParams:
        return (
            agxOpenPLX.OptParams()
            .withModelName(self.cfg.model_name)
            .withBundlePaths(tuple(str(path) for path in self.cfg.additional_bundle_paths))
        )

    def _load(self, options: agxOpenPLX.OptParams) -> tuple[agxOpenPLX.LoadResult, agxSDK.Assembly]:
        # A detached root also prevents application-level mapping from attaching
        # imported visuals to the scene when visibility is disabled.
        visual_root = root() if self.cfg.visible else agxOSG.osg.Group()
        if not self.cfg.visible:
            options = options.withMapVisuals(False)
        result = application().loadOpenPlxFile(str(self.cfg.model_path), visual_root, options)
        assembly = result.assembly().get()

        model_name: str = assembly.getName()
        if model_name == "":
            raise RuntimeError(f"No model {self.cfg.model_name!r} found in {self.cfg.model_path}")

        # Remove the last ".<string>".
        namespace = ".".join(model_name.split(".")[:-1])
        configured_namespace = self.cfg.namespace or ""
        if namespace != configured_namespace:
            raise ValueError(
                f"Configured namespace {self.cfg.namespace!r} does not match loaded namespace {namespace!r}"
            )

        return result, assembly

    def load(self) -> tuple[agxOpenPLX.LoadResult, agxSDK.Assembly]:
        return self._load(self._build_options())


class OpenPLXArticulation(OpenPLXLoad):
    """OpenPLX loader for articulated assets."""
