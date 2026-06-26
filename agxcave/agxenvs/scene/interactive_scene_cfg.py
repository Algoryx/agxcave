from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.common import ViewerCfg, VIEWER_CFG
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg, SCENE_DECORATOR_CFG
from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg, GravityFieldCfg
from agxcave.agxenvs.reset_relaxation import ResetRelaxationCfg


@configclass
class InteractiveSceneCfg:
    viewer: ViewerCfg = VIEWER_CFG
    scene_decorator: SceneDecoratorCfg = SCENE_DECORATOR_CFG
    gravity: GravityFieldCfg = UniformGravityFieldCfg()
    reset_relaxation: ResetRelaxationCfg = ResetRelaxationCfg()
