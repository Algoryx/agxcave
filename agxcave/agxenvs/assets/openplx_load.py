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

    def _build_options(self) -> agxOpenPLX.OptParams:
        return (
            agxOpenPLX.OptParams()
            .withModelName(self.cfg.model_name)
            .withBundlePaths(tuple(str(path) for path in self.cfg.additional_bundle_paths))
        )

    def _load(self, options: agxOpenPLX.OptParams) -> tuple[agxOpenPLX.LoadResult, agxSDK.Assembly]:
        result = application().loadOpenPlxFile(str(self.cfg.model_path), root(), options)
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
    def __init__(self, cfg: OpenPLXArticulationCfg) -> None:
        super().__init__(cfg)

    def load(self, *, with_signal_queues: bool = True) -> tuple[agxOpenPLX.LoadResult, agxSDK.Assembly]:
        options = self._build_options()
        if with_signal_queues:
            options = options.withSignalQueues()
        return self._load(options)
