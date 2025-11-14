import re
import logging
from typing import Literal, Callable, cast

import agx
import agxOpenPLX

from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg
from agxcave.agxenvs.control.signals import Signals

logger = logging.getLogger(__name__)

ControlType = Literal["velocity", "effort", "position", "motor_enable"]
ActuatorType = Literal["hinge", "prismatic"]
SideType = Literal["left", "right"]


PATTERN = re.compile(
    r"^(?P<joint>[a-z0-9]+(?:_[a-z0-9]+)*?)"  # joint (lazy so it doesn't swallow side/actuator)
    r"(?:_(?P<side>left|right))?"  # optional side
    r"(?:_(?P<actuator>hinge|prismatic))?"  # optional actuator
    r"_(?P<control>velocity|effort|position|motor_enable)_input$",  # control
    re.IGNORECASE,
)


def parse(name: str) -> tuple[str, ControlType, SideType | None, ActuatorType]:
    """
    Extract (joint, control, side, actuator) from a signal name.
    Raises ValueError on mismatch.
    """
    m = PATTERN.match(name)
    if not m:
        raise ValueError(f"Unrecognized signal: {name}")
    joint = m.group("joint").lower()
    control_s = m.group("control").lower()
    side_s = (m.group("side") or "").lower() or None
    act_s = (m.group("actuator") or "").lower()

    # Narrow the strings to the Literal types:
    control: ControlType = cast(ControlType, control_s)
    side: SideType | None = cast(SideType | None, side_s)
    actuator: ActuatorType = cast(ActuatorType, act_s)

    return joint, control, side, actuator


class ActuatedJoint:
    def __init__(self, name: str):
        self.name: str = name
        self._control_types: list[ControlType] = []
        self._actuator_signals: list[str] = []
        self._actuators: list[ActuatorType] = []
        self._sides: list[SideType | None] = []
        self._enable_signals: list[str] = []
        self._sign: list[int] = []

    def add_actuator(
        self,
        *,
        control_type: ControlType,
        actuator_type: ActuatorType,
        actuator_signal: str,
        side: SideType | None,
        sign: int = 1,
    ) -> None:
        if actuator_signal in self.actuator_signals:
            return

        self._control_types.append(control_type)
        self._actuator_signals.append(actuator_signal)
        self._actuators.append(actuator_type)
        self._sides.append(side)
        self._sign.append(sign)

    @property
    def enable_signals(self):
        return self._enable_signals

    @property
    def actuator_signals(self) -> list[str]:
        return self._actuator_signals

    @property
    def actuators(self) -> list[ActuatorType]:
        return self._actuators

    def encoder(self, control_type: ControlType) -> Callable[[float, int], float | agx.Vec2]:
        """
        f(value, gain) -> message, effort uses Vec2(v, v), other use scalar
        """

        def vec2(v: float, sign: int = 1) -> agx.Vec2:
            return agx.Vec2(sign * v, sign * v)

        def scalar(v: float, sign: int = 1) -> float:
            return sign * v

        return vec2 if control_type == "effort" else scalar

    def encode(self, value: float) -> dict[str, float | agx.Vec2]:
        """
        Map each actuator_signal -> encoded message usign the stored gain
        """
        out = {}
        for sig, ctrl, sign in zip(self._actuator_signals, self._control_types, self._sign):
            enc = self.encoder(ctrl)
            out[sig] = enc(value, sign)

        return out


class ControlInterface:
    def __init__(
        self,
        cfg: ArticulationCfg,
        load_result: agxOpenPLX.LoadResult,
    ):
        self.cfg = cfg
        self.signals = Signals(load_result, cfg.plx_signal_interface_name)

        self._signal_signs = getattr(cfg, "plx_signal_signs")

        self.actuated_joints = self._initialize()
        self.enable_joints(True)

    def _check_signal_sign(self, joint: str, side: SideType | None, actuator: ActuatorType) -> int:
        """
        Handle special case when have two actuators that should move in different directions,
        e.g. push-pull cylinders.
        """

        if side is None:
            return 1
        key = f"{joint}_{side}_{actuator}"
        return self._signal_signs.get(key, 1)

    def _initialize(self) -> dict[str, ActuatedJoint]:
        actuated_joints = {jname: ActuatedJoint(jname) for jname in self.cfg.joint_names}

        for sig in self.signals.inputs:
            joint, control, side, actuator = parse(sig)

            # validate joint against config
            if joint not in actuated_joints:
                logger.warning(
                    f"joint '{joint}' not in cfg.joint_names: {self.cfg.joint_names}"
                )
                continue

            sign = self._check_signal_sign(joint, side, actuator) if self._signal_signs else 1

            aj = actuated_joints[joint]
            if control == "motor_enable":
                aj.enable_signals.append(sig)
                continue

            aj.add_actuator(
                control_type=control,
                actuator_type=actuator,
                actuator_signal=sig,
                side=side,
                sign=sign,
            )

        return actuated_joints

    def enable_joints(self, enable: bool | list[bool], *joint_names: str) -> None:
        """
        Enable/disable motors for the given joints.
        """
        selected = list(joint_names) if joint_names else list(self.actuated_joints.keys())

        if isinstance(enable, list):
            if len(enable) != len(selected):
                raise ValueError(
                    f"'enable' length ({len(enable)}) must match number of selected joints "
                    f"({len(selected)}): {selected}"
                )
            enables = enable
        else:
            enables = [enable] * len(selected)

        for jname, en in zip(selected, enables):
            aj = self.actuated_joints.get(jname)
            if aj is None:
                raise KeyError(
                    f"Unknown joint '{jname}' among joints: {list(self.actuated_joints.keys())}"
                )

            for sig in aj.enable_signals:
                self.signals.send(sig, bool(en))

    def send_actuation(self, joint_action: dict[str, float]):
        for jname, value in joint_action.items():
            aj = self.actuated_joints.get(jname)
            if aj is None:
                raise KeyError(f"Joint with name {jname} not in Control Interface")
            for signal_name, message in aj.encode(value).items():
                self.signals.send(signal_name, message)
