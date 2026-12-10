"""Shared visual defaults for excavator tasks; task physics stays in each task."""

from pathlib import Path

from agxcave.agxenvs.scene import InteractiveSceneCfg, SceneDecoratorCfg, SkyBoxCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class ExcavatorSceneCfg(InteractiveSceneCfg):
    scene_decorator = SceneDecoratorCfg(
        sky_box=SkyBoxCfg(
            image_name=str(Path(__file__).parent / "environment_maps/minedump_flats_2k.hdr"),
            file_type=".hdr",
        ),
        sun_color=(1.0, 0.99, 0.97, 1.0),
        sun_intensity=1.8,
        # Match the HDR sun using agxRender's static-sky projection (about 0.84 degrees elevation).
        sun_direction=(0.8083135, -0.5885701, 0.0146484),
        environment_map_intensity=0.85,
        enable_fog=False,
        enable_bloom=False,
        enable_ssgi=True,
        enable_ssr=True,
        shadow_map_resolution=2048,
    )
