import agx
import agxCollide
import agxOSG
import agxSDK

from agxcave.agxenvs.ui.command_control_cfg import KeyboardCommandControlCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class CommandPlayCfg:
    """Keyboard bindings for policy play with manual command steering."""

    keyboard_command_control = KeyboardCommandControlCfg(
        command_term_name="base_velocity",
        command_mappings={
            "lin_vel_x": KeyboardCommandControlCfg.CommandKeyMappingCfg(
                index=0,
                key_positive=agxSDK.GuiEventListener.KEY_Up,
                key_negative=agxSDK.GuiEventListener.KEY_Down,
                doc="Up/Down: increase/decrease forward velocity",
                increment=0.1,
                min_value=-1.0,
                max_value=2.0,
            ),
            "lin_vel_y": KeyboardCommandControlCfg.CommandKeyMappingCfg(
                index=1,
                key_positive="a",
                key_negative="d",
                doc="a/d: increase/decrease lateral velocity",
                increment=0.1,
                min_value=-0.5,
                max_value=0.5,
            ),
            "ang_vel_z": KeyboardCommandControlCfg.CommandKeyMappingCfg(
                index=2,
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="Left/Right: increase/decrease yaw velocity",
                increment=0.1,
                min_value=-1.0,
                max_value=1.0,
            ),
        },
        reset_key="z",
    )

    def setup_viewer(self, env) -> None:
        """Use AGXViewer's orbit camera around a tiny marker attached to the pelvis."""
        base_env = env.unwrapped
        robot = base_env.scene.assets["robot"]
        pelvis = robot.ref_body

        marker = agxCollide.Geometry(agxCollide.Sphere(0.001))
        marker.setEnableCollisions(False)
        pelvis.add(marker)
        base_env.sim.add(marker)

        marker_node = agxOSG.createVisual(marker, base_env.root)
        agxOSG.setOrbitCamera(
            base_env.app.getViewer(),
            marker_node,
            agx.Vec3(-3.0, 0.0, 1.0),
            agx.Vec3(0.0, 0.0, 0.0),
            agx.Vec3(0.0, 0.0, 1.0),
        )

        # Keep references alive for the duration of interactive command control.
        base_env._command_control_camera_marker = marker
        base_env._command_control_camera_marker_node = marker_node
