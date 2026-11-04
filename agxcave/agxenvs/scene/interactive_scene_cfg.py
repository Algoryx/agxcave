from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.common import ViewerCfg, VIEWER_CFG
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg, SCENE_DECORATOR_CFG
from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg, GravityFieldCfg
from agxcave.agxenvs.relaxation_cfg import ResetRelaxationCfg


@configclass
class InteractiveSceneCfg(ConfigBase):
    viewer: ViewerCfg | None = VIEWER_CFG
    scene_decorator: SceneDecoratorCfg = SCENE_DECORATOR_CFG
    gravity: GravityFieldCfg = UniformGravityFieldCfg()
    reset_relaxation: ResetRelaxationCfg = ResetRelaxationCfg()
    target_position: tuple[float, float, float] | None = None
    """Optional world-space position of the scene target frame."""
