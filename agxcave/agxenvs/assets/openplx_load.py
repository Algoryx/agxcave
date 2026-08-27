from __future__ import annotations

from typing import TYPE_CHECKING

import agxOpenPLX
import agxSDK
from agxPythonModules.utils.environment import application, root

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg, OpenPLXLoadCfg


class OpenPLXLoad:
    def __init__(self, cfg: OpenPLXLoadCfg) -> None:
        self.cfg = cfg
        self._openplx_result, self._assembly = self._load_assembly()

    @property
    def openplx_result(self) -> agxOpenPLX.LoadResult:
        return self._openplx_result

    @property
    def assembly(self) -> agxSDK.Assembly:
        return self._assembly

    def _build_options(self) -> agxOpenPLX.OptParams:
        return (
            agxOpenPLX.OptParams()
            .withModelName(self.cfg.model_name)
            .withBundlePaths(tuple(str(path) for path in self.cfg.additional_bundle_paths))
        )

    def _load_assembly(self) -> tuple[agxOpenPLX.LoadResult, agxSDK.Assembly]:
        options = self._build_options()
        result = application().loadOpenPlxFile(str(self.cfg.model_path), root(), options)
        return result, result.assembly().get()


class OpenPLXArticulation(OpenPLXLoad):
    def __init__(self, cfg: OpenPLXArticulationCfg) -> None:
        super().__init__(cfg)

    def _build_options(self) -> agxOpenPLX.OptParams:
        return super()._build_options().withSignalQueues()
