# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.common import ViewerCfg, VIEWER_CFG, SceneDecoratorCfg, SCENE_DECORATOR_CFG


@configclass
class InteractiveSceneCfg:
    viewer: ViewerCfg = VIEWER_CFG
    scene_decorator: SceneDecoratorCfg = SCENE_DECORATOR_CFG
