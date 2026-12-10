# Teleoperation

Teleoperation is used to override actions with the help of a physical device. Currently keyboard and joystick (gamepad) teleoperation is supported. **NOTE:** If multiple joysticks are connected, only one will be used and it is not possible to specify which one.

**NOTE:** Teleoperation was updated with breaking changes in version 0.1.20 and 0.1.22. See [Migration](#migration) if you have old teleoperation configs.

Teleoperation is exposed primarily in the form of two types of config classes: _control_ configs and _mapping_ configs. A control config contains multiple mapping configs, with at least one mapping for each action defined in the task.

There are two types of mappings, each stored in a separate dict: action mappings and modifier mappings. An action mapping directly controls an action, and the mapping must be assigned to a dict key that matches the name of the action to be recognized. **NOTE:** "Action name" can refer to either the name of the action term or to a name in the action term's `action_names` property. See notes in [Action Mapping Names](#action-mapping-names). A modifier mapping does not directly control an action but instead affects something else. Several action mapping types and one modifier mapping type are supported.

Each config is further specialized for the intended device, currently either keyboard or joystick. A device specific control config can only contain mappings for the same device, i.e. a joystick control config can only contain joystick mappings, etc.

## Mapping Types

The following mappings are supported and have both keyboard and joystick variants and are explained further in subsections.

- action mappings
    - scalar action mapping
    - binary action mapping
    - position action mapping
    - pose action mapping
- modifier mappings
    - scale modifier mapping

### Scalar Action Mappings

A scalar action mapping controls a single action dimension, such as a joint or vehicle action. Keyboard mappings use a pair of keys; joystick mappings support thumbsticks, triggers, hats, and buttons.

- **Keyboard**  
    Two keys must be specified. Each key press either increments or decrements the scalar by an amount optionally set. Clamping can also optionally be set or disabled.
    ```python
    from agxcave.agxenvs.ui.teleoperation import Key, KeyboardControlCfg

    KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_I,
        key_decrease=Key.KEY_K,
        increment=0.1,
        min_value=-1.0,
        max_value=None,
    )
    ```

    Set `hold=True` to output `+increment` or `-increment` while a key is held,
    returning to zero when released. Holding both keys also outputs zero. In this
    mode, `min_value` and `max_value` do not apply. This is useful for relative
    task-space commands, where holding a key should keep the robot moving.

- **Joystick**
    Joystick scalar mappings share a `magnitude` setting that scales their output. Thumbsticks and hats provide values in [-1.0, 1.0]; each trigger contributes a value in [0.0, 1.0] before its sign is applied.

    - **Thumbstick**  
        A thumbstick outputs a continuous value depending on the position of the stick. The input axis must be specified, but you can also specify if the output should be inverted and a deadzone to mitigate stick drift.

        **NOTE:** The number of available axes and their ordering can differ depending on the device. For an unsupported gamepad, configure a [Fallback Input Map](#fallback-input-map).

        ```python
        from agxcave.agxenvs.ui.teleoperation import JoystickControlCfg, ThumbstickAxis

        JoystickControlCfg.ScalarActionThumbstickMappingCfg(
            axis=ThumbstickAxis.L3_X,
            is_inverted=True,
            deadzone=0.1,
            magnitude=0.5,
        )
        ```
    - **Trigger**  
        We assume a gamepad only has two triggers, therefore you can only have one of these mappings. One trigger applies a positive contribution [0.0, +1.0] to the output and the other applies a negative contribution [-1.0, 0.0]. `is_right_positive` selects which trigger is positive; the output is the sum of both contributions.

        ```python
        from agxcave.agxenvs.ui.teleoperation import JoystickControlCfg, Trigger

        JoystickControlCfg.ScalarActionTriggerMappingCfg(
            is_right_positive=False,
            magnitude=0.5,
        )
        ```
    - **Hat**  
        A hat, also called D-pad has two axes. Which of the two axes to use must be specified as either "x" or "y". It is assumed a joystick only has a single hat.
        ```python
        from agxcave.agxenvs.ui.teleoperation import JoystickControlCfg

        JoystickControlCfg.ScalarActionHatMappingCfg(
            axis="x",
            magnitude=1.0,
        )
        ```
    - **Button** 
        Similar to the keyboard mapping, you specify two buttons. The difference is that a button press outputs the full magnitude directly instead of incrementing the output, and pressing both buttons has the same effect of pressing neither. This describes the mapping in "hold" mode. If set to "toggle", the output is instead kept in its last set state after a button is released.

        **NOTE:** The number of available buttons and their numbering can differ depending on the device. For an unsupported gamepad, configure a [Fallback Input Map](#fallback-input-map).
        ```python
        from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg

        JoystickControlCfg.ScalarActionButtonMappingCfg(
            button_positive=Button.A,
            button_negative=Button.CIRCLE,
            magnitude=1.5,
        )
        ```

### Binary Action Mappings

A binary mapping outputs exactly **-1** or **+1**, starting at +1. For a binary joint action, these mean close and open respectively. Each press of a single key or button toggles the command. Holding the input or repeated key-down events do not toggle again until the input is released and pressed again. Release retains the command; reset restores the configured initial value.

```python
KeyboardControlCfg.BinaryActionMappingCfg(key=Key.KEY_Y)
JoystickControlCfg.BinaryActionMappingCfg(button=Button.SQUARE)
```

Set `initial_value` to choose initial value.

```python
KeyboardControlCfg.BinaryActionMappingCfg(key=Key.KEY_Y, initial_value=-1)
```

Scale modifiers do not affect binary mappings, so recordings retain -1/+1 even in slow mode. Scalar mappings keep their existing behavior regardless of the action they control.


### Position/Pose Action mappings
Position and pose action mappings differ in the number of degrees of freedom they control. Each degree of freedom is controlled by a scalar action mapping and one must be specified for each. Device-specific variants are available for both position and pose action mappings, and you can mix types of scalar action mappings as long as the device types match.

A position action mapping should only be used with a `TaskSpacePositionAction` and a pose action mapping with a `TaskSpacePoseAction`, to match the three and six action dimensions respectively.

A position or pose action use either relative or absolute positions and rotations based on the value of its `use_relative_targets` property. However, the mapping automatically converts to either relative or absolute values depending on how the action is configured.

- **Position**  
    Three positional degrees of freedom must be specified.
    ```python
    from agxcave.agxenvs.ui.teleoperation import Key, KeyboardControlCfg

    KeyboardControlCfg.PositionActionMappingCfg(
        x=KeyboardControlCfg.ScalarActionMappingCfg(...),
        y=KeyboardControlCfg.ScalarActionMappingCfg(...),
        z=KeyboardControlCfg.ScalarActionMappingCfg(...),
    )
    ```
- **Pose**  
    Three positional and three rotational degrees of freedom must be specified, where the rotation is defined as an axis-angle (axis * angle).

    **NOTE:** Although the rotations refer to x, y and z, these may not match the frame that is rotated around. Transferring a pose action mapping from one robot to another may require tweaking the mappings.

    ```python
    from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg

    JoystickControlCfg.PoseActionMappingCfg(
        x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(...),
        y=JoystickControlCfg.ScalarActionThumbstickMappingCfg(...),
        z=JoystickControlCfg.ScalarActionTriggerMappingCfg(...),
        rot_x=JoystickControlCfg.ScalarActionHatMappingCfg(...),
        rot_y=JoystickControlCfg.ScalarActionButtonMappingCfg(...),
        rot_z=JoystickControlCfg.ScalarActionButtonMappingCfg(...),
    )
    ```

### Modifier Mappings

Modifier mappings adjust how device input produces actions. Their inputs are configured
per task; there is no globally reserved slow-motion key or button. Once assigned,
a modifier's input cannot be reused by another mapping in the same control config.

- **Scale**  
    A scale modifier adjusts control sensitivity, for example for a boost or precision mode.
    Some task configs call this `slow_motion`, but it does not change the physics
    timestep, simulation speed, or episode timers. With `scaling=0.2`, affected
    commands are 20% of their normal size.

    Use `mode="hold"` to apply the scale while an input is held, or `mode="toggle"`
    to switch it on and off with successive presses. Resetting the episode clears
    the modifier. Multiple active scale modifiers multiply together.

    Keyboard mappings with `hold=False` scale future increments without changing
    the stored value. Keyboard mappings with `hold=True` and joystick mappings
    scale their current output. Binary mappings ignore scale modifiers.

    ```python
    from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, Key, KeyboardControlCfg

    # Keyboard
    KeyboardControlCfg.ScaleModifierMappingCfg(
        mode="toggle",
        scaling=0.5,
        key=Key.KEY_0,
    )

    # Joystick
    JoystickControlCfg.ScaleModifierMappingCfg(
        mode="hold",
        scaling=2.0,
        button=Button.B,
    )
    ```

## Action Mapping names
Each action mapping should be assigned to a key in the control config's `action_mappings` dict that correspond to the name of an action. For each action term in the task, do:
- if `action_names` is non-empty, provide one mapping for every action name.
- else, provide one mapping keyed by the action-term name.

Example:
```python
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    TaskSpacePoseActionCfg,
)
from agxcave.agxenvs.ui.teleoperation import JoystickControlCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

@configclass
class LiftActionCfg(ConfigBase):
    # No action_names. Use key "arm_action".
    arm_action = TaskSpacePoseActionCfg(
        asset_name="robot",
        chain_name="arm",
        scale=0.5,
        action_bounds=(-0.1, 0.1),
        use_relative_targets=True,
    )

    # joint_names == action_names. Use key "tool.joint_left_finger".
    gripper_action = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=("tool.joint_left_finger",),
        open_command={"tool.joint_left_finger": 0.02},
        close_command={"tool.joint_left_finger": 0.0},
    )


@configclass
class JoystickTeleoperationCfg(ConfigBase):
    joystick_control = JoystickControlCfg(
        action_mappings={
            "arm_action": ...,  # Name of action term.
            "tool.joint_left_finger": ...,  # Name in action term's action_names property.
        },
    )
```

## Teleoperation Config Example
Here is part of a joystick teleoperation config for a robot arm with a pose action for the articulation and a joint action for the gripper, together with a slow-motion modifier. The pose mapping is composed of multiple scalar action mappings, in this case two different types: one using a thumbstick with inverted output and a small deadzone and one using a pair of buttons. The buttons are defined using PlayStation terms like _square_ and _circle_, while the selected naming convention is "Xbox Series X". This simply means that error and help messages will show _X_ instead of _Square_, _B_ instead of _Circle_, etc. This example is not complete due to the placeholder `...`.

```python
from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, ThumbstickAxis
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

@configclass
class JoystickTeleoperationCfg(ConfigBase):
    joystick_control = JoystickControlCfg(
        joystick_naming_convention="Xbox Series X",
        action_mappings={
            "arm_action": JoystickControlCfg.PoseActionMappingCfg(
                x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_Y,
                    magnitude=0.2,
                    is_inverted=True,
                    deadzone=0.05,
                ),
                ...
            ),
            "tool.joint_left_finger": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.SQUARE,
                button_negative=Button.CIRCLE,
                mode="toggle",
            ),
        },
        modifier_mappings={
            "slow_motion": JoystickControlCfg.ScaleModifierMappingCfg(
                button=Button.CROSS,
                mode="toggle",
                scaling=0.2,
            )
        },
    )
```

## Reserved Inputs

Reserved inputs cannot be used in action or modifier mappings. Each mapped input
can also be used only once within a control config.

| Operation | Keyboard control | Joystick control |
| --- | --- | --- |
| Close application | **Q** | **Start/Menu/Options** (`Button.START`) |
| Terminate episode | **T** | **Back/View/Share/Create** (`Button.BACK`) |
| Toggle action override | **A** | Always enabled |
| Pause/resume simulation | **End** by default (`pause_key`) | Keyboard `pause_key`, plus optional `pause_button` |

Keyboard action override starts disabled; press **A** to enable it. Configured
keyboard pause works even when action override is disabled. See
[Pause Simulation](#pause-simulation) to remap or disable pause inputs.

**NOTE:** If you are using an unsupported gamepad and these actions are on the wrong physical buttons, configure `button_start` and `button_back` in the [Fallback Input Map](#fallback-input-map).

With agxRender, use the task's control hints and press **H** for the viewer's
shortcuts. For custom task mappings, avoid the viewer's function keys, number
keys and letter shortcuts, including modified letters and right-mouse fly
controls. The viewer forwards the base letter to simulation listeners even
when a modifier triggers a viewer shortcut. Up and Down reach task listeners
first. They scale debug glyphs when no listener handles them. A task that
binds Up or Down keeps that binding while its action override is toggled
off. The renderer's settings window still offers debug glyph scaling.

In agxRender, release the right mouse button to use A or Q for task
teleoperation. With the right button held, these keys control the fly camera.
Shift+Q toggles real-time pacing and can also close the task. Use plain Q to quit.

In WARA joint-space control, press O to toggle the gripper.

In WARA task-space control, hold I/K, J/L and O/U for translation, the arrows
for tilt and Page Up/Page Down for tool-axis rotation. Release a motion key
to return its input to zero. Press Y to toggle the gripper and 0 to toggle slow mode.
Toggle teleoperation off before using the viewer's Shift+L, Shift+O, Alt+0
or Ctrl+L with left drag to keep those shortcuts from also driving the robot.

For Excavator joint-space control, use 1/2 for the boom, 3/4 for the arm,
5/6 for bucket curl, 7/8 for bucket tilt, 9/0 for slew, and Left/Right for
bucket rotation. The legend shows the controls available in the selected task.
Use plain digits for joint control. Alt+digit also changes the AGX thread count.

In Forwarder joint-space control, Up/Down adjusts speed and Left/Right
steers. Use 1/2 for crane slew, 3/4 for the boom, 5/6 for the stick, 7/8
for extension, U/I for grapple grip, and J/K for grapple rotation. The
legend shows the driving or crane controls available in the selected task.

In Forwarder boom-tip control, use 1/2 for radial reach, 3/4 to sweep
around the crane base, and 5/6 for tip height. In each number pair, the
higher number increases the command. Grapple grip uses U/I and rotation
uses J/K, with the same directions as in Forwarder joint-space control.
The Cartesian config for custom setups uses the same pairs for X, Y, Z
and the grapple.

In Franka and GoFa joint-space control, use 1/2 through 7/8 for joints 1
through 4, U/I for joint 5, J/K for joint 6, and O/P for grip. Franka also
uses V/B for joint 7.
Use plain keys in agxRender. Alt+digit changes thread count and Shift+O/P
can trigger scene export actions.

In GoFa task-space control, use 1/2, 3/4, and 5/6 for X, Y, and Z. The
higher number increases the command. Use O/P for the gripper. Pose control
adds U/I, J/K, and V/B for X, Y, and Z rotation, with I, K, and B increasing
their respective commands. Press 0 to toggle slow mode.
## Pause Simulation

Press **End** on the keyboard to pause or resume, including when using joystick
control. Both control configs default to `pause_key=Key.KEY_END`. Set `pause_key`
to another `Key` to remap it, or to `None` to disable keyboard pause.

For gamepad pause, set `JoystickControlCfg.pause_button` to an unused `Button`.

While paused, the viewer and camera controls remain responsive. Physics, episode counters,
and observation history do not advance. LeRobot collection omits paused frames. Resetting the episode resumes simulation.

## Fallback Input Map
pygame provides a standardized controller interface for supported gamepads. If pygame does not recognize a device as a controller, AGX Cave instead uses pygame's lower-level joystick interface, where button and axes can depend on the device, driver, and operating system.

Use `FallbackInputMapCfg` to map AGX Cave's logical joystick inputs to the indices reported by pygame. Pass it to `JoystickControlCfg.fallback_input_map`.

```python
from agxcave.agxenvs.ui.teleoperation import FallbackInputMapCfg, JoystickControlCfg

joystick_control = JoystickControlCfg(
    fallback_input_map=FallbackInputMapCfg(
        # Swap button indices.
        button_a=1,
        button_b=0,
        # Swap the left-stick vertical and left-trigger axis indices.
        thumbstick_left_y=2,
        trigger_left=1,
    ),
    ...,
)
```

Button indices must be unique among buttons. Thumbstick and trigger indices must also be unique because they are both joystick axes. The D-pad is not configurable; AGX Cave uses the first hat reported by pygame.

## Running Teleoperation
Teleoperation can be run using a teleoperation agent. We will use the example teleoperation config above for the below example.

To add the joystick teleoperation to a registered task, first create a file with the following content and add the required imports, preferably in the same directory as your task environment:
```python
from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg

def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str,
    show_transitions: bool = False,
):
    return add_teleoperation_to_env_cfg(
        cfg,
        {
            "joystick": JoystickTeleoperationCfg,
        },
        device_type,
        show_transitions,
    )
```

Given that the file created is created in the same directory as your task environment and the file is named `teleoperation_cfg.py`, add the following to the gym registration, with valid code instead of the placeholders `...`:
```python
import gymnasium as gym

gym.register(
    ...
    kwargs={
        ...
        "teleoperation_cfg_entry_point": f"{...}.teleoperation_cfg",
    },
)
```

Now you can run a teleoperation agent on the registered task, replacing the placeholder `<task>`:
```sh
uv run python scripts/teleoperation_agent.py --task <task> --device joystick
```

## Migration
Here is a summary of the most important changes and below are short examples highlighting the differences.
  - 0.1.22
    - Split analog mapping into thumbstick and trigger mappings.
    - Buttons and axes must now be specified using an enum instead of an integer
  - 0.1.20
    - use of `teleop_cfg` replaced with use of new `teleoperation` module.
    - `joint_mappings` renamed to `action_mappings` in `KeyboardControl` and `JoystickControl`.
    - all mappings have been renamed and modified, including but not limited to:
        - `doc` field removed from all mappings.
        - joystick mappings' `min_value` and `max_value` replaced with `magnitude`.
        - Keyboard mappings' `min_value` and `max_value` can be disabled using `None` in addition to +/- infinity.
        - keys and buttons specified using `Key` and `Button` instead of integers and strings.
    - The utility function `create_env_cfg_with_teleoperation` replaced with a modified version called `add_teleoperation_to_env_cfg`.


### Keyboard
**<0.1.20**
```python
from agxcave.agxenvs.ui.teleop_cfg import KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass

NO_LIMIT = float("inf")


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "joint1": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="1",
                key_negative="2",
                doc="'1'/'2' for joint1",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            ...
        }
    )
```

**\>=0.1.22**
```python
from agxcave.agxenvs.ui.teleoperation import KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            ...
        },
    )
```

### Joystick
**<0.1.20**
```python
from agxcave.agxenvs.ui.teleop_cfg import JoystickControlCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        joint_mappings={
            "boom_left_hinge_joint": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=4,
                doc="Boom - right stick up/down (ISO)",
                max_value=1.0,
                min_value=-1.0,
                deadzone=0.1,
            ),
            "bucket_rot_hinge_joint": JoystickControlCfg.JointAxisMappingCfg(
                button_positive=5,  # R1
                button_negative=4,  # L1
                doc="Bucket rotation - R1/L1",
                max_value=1.0,
                min_value=-1.0,
            ),
            ...
        },
    )
```

**\>=0.1.22**
```python
from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, ThumbstickAxis
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        action_mappings={
            "boom_left_hinge_joint": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.RS_Y,
                magnitude=1.0,
                deadzone=0.1,
                is_inverted=True,
            ),
            "bucket_rot_hinge_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.R1,
                button_negative=Button.L1,
                magnitude=1.0,
            ),
            ...
        },
    )
```

### Utility function
The new utility function no longer forces both a keyboard and joystick config to be defined.

**<0.1.20**
```python
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)


@configclass
class KeyboardTeleoperationCfg: ...


@configclass
class JoystickTeleoperationCfg: ...


def create_env_cfg_with_teleoperation(
    cfg,
    device_type: str,
    cfg: ManagerBasedEnvCfg,
    device_type: str,
    show_transitions: bool = False,
):
    return _create_env_cfg_with_teleoperation(
        cfg,
        KeyboardTeleoperationCfg,
        JoystickTeleoperationCfg,
        device_type,
        show_transitions,
    )
```

**\>=0.1.22 (keyboard and joystick)**
```python
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg


@configclass
class KeyboardTeleoperationCfg: ...


@configclass
class JoystickTeleoperationCfg: ...


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str,
    show_transitions: bool = False,
):
    return add_teleoperation_to_env_cfg(
        env_cfg=cfg,
        available_teleoperation_cfgs={
            "keyboard": KeyboardTeleoperationCfg,
            "joystick": JoystickTeleoperationCfg,
        },
        device_type=device_type,
        show_transitions=show_transitions,
    )
```

**\>=0.1.22 (keyboard only)**
```python
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg


@configclass
class KeyboardTeleoperationCfg: ...


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str,
    show_transitions: bool = False,
):
    return add_teleoperation_to_env_cfg(
        env_cfg=cfg,
        available_teleoperation_cfgs={
            "keyboard": KeyboardTeleoperationCfg,
        },
        device_type=device_type,
        show_transitions=show_transitions,
    )
```
