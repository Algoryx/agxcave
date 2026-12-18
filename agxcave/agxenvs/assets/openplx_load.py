from __future__ import annotations

from typing import TYPE_CHECKING

import agxOpenPLX
import agxRender
import agxRenderOpenPLX
import agxSDK
from agxPythonModules.agxRender.environment import simulation

if TYPE_CHECKING:
    from .openplx_load_cfg import OpenPLXArticulationCfg, OpenPLXLoadCfg, OpenPLXWithSignalInterfaceCfg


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
        # Cameras capture their rendering backend at construction time. Register
        # before loading so cameras defined in the OpenPLX model use agxRender.
        agxRender.registerCameraSensorBackend()

        # The AGX helper agxPythonModules.agxRender.openplx.load_openplx() retains
        # every LoadResult in its module-global _load_results_keepalive dictionary
        # without removing entries when simulations closed, causing memory growth
        # across repeated simulation lifetimes (for example during pytest).
        # Call the native loader directly to bypass that dictionary and let assets
        # control result lifetime: articulations retain it for signal dispatch and
        # release it on close; rigid bodies release it after extracting the body.
        result = agxRenderOpenPLX.loadOpenPlxFile(simulation(), str(self.cfg.model_path), options)
        errors = list(agxOpenPLX.get_error_strings(result.errors()))
        if errors:
            raise RuntimeError(f"Failed to load OpenPLX file: {self.cfg.model_path}\n" + "\n".join(errors))
        assembly = result.assembly().get()
        if assembly is None:
            raise RuntimeError(f"No assembly loaded from {self.cfg.model_path}")
        self._validate_and_configure(result, assembly)
        return result, assembly

    def _validate_and_configure(self, result: agxOpenPLX.LoadResult, assembly: agxSDK.Assembly) -> None:
        # NOTE: Temporary workaround: native mapping imports OpenPLX opacity but leaves
        # the agxRender blend mode opaque. Request native support for authored
        # transparency by default (including alpha maps with alpha=1), then remove
        # this loop. A loader opt-in flag should not be required for that behavior.
        for geometry in result.toAgxVisualsMapper().getAddedVisualGeometries():
            for shape in geometry.getShapes():
                render_data = shape.getRenderData()
                if render_data is None:
                    continue
                material = render_data.getRenderMaterial()
                if material is not None and material.getTransparency() > 0.0:
                    agxRender.setBlendMode(agxRender.findVisual(geometry), agxRender.BlendMode.ALPHA)
                    break
        if not self.cfg.visible:
            # agxRender has no per-load visual root. Hide the resulting collision visuals
            # instead of creating a legacy OSG scene graph.
            for body in assembly.getRigidBodies():
                for geometry in body.getGeometries():
                    agxRender.setVisualVisible(agxRender.findVisual(geometry), False)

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

    def load(self) -> tuple[agxOpenPLX.LoadResult, agxSDK.Assembly]:
        return self._load(self._build_options())


class OpenPLXWithSignalInterface(OpenPLXLoad):
    def __init__(self, cfg: OpenPLXWithSignalInterfaceCfg) -> None:
        super().__init__(cfg)


class OpenPLXArticulation(OpenPLXWithSignalInterface):
    """OpenPLX loader for articulated assets."""

    def __init__(self, cfg: OpenPLXArticulationCfg) -> None:
        super().__init__(cfg)
