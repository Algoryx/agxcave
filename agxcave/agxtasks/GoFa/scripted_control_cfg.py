from __future__ import annotations

from pathlib import Path

import agx
import agxModel
import yaml

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME, READY_JOINT_POS
from agxcave.agxenvs.scripted_control import ScriptedControllerBase, ScriptedControllerCfg
from agxcave.agxenvs.utils.configclass import configclass


def _joint_positions(robot, joint_names: tuple[str, ...]):
    return [robot.joint_interface.position(name) for name in joint_names]


class GoFaJointSequenceController(ScriptedControllerBase):
    """Position-mode scripted controller for GoFa joint-space action sequences."""

    def _initialize_impl(self) -> None:
        self._robot = self._env.scene.assets["robot"]
        self._chain: agxModel.SerialKinematicChain = self._robot.kinematic_chain
        self._arm_action_cfg = self._env.cfg.actions.arm_action
        self._gripper_action_cfg = self._env.cfg.actions.gripper_action
        self._sequence = self._load_sequence()
        self._arm_joint_names = tuple(self._arm_action_cfg.joint_names)
        self._gripper_state = self.cfg.initial_gripper_state
        self._arm_scale = self._arm_action_cfg.scale
        self._arm_offset = self._arm_action_cfg.offset
        self._step_index = 0
        self._step_started_at = 0.0
        self._last_target_positions = {joint_name: READY_JOINT_POS[joint_name] for joint_name in self._arm_joint_names}
        self._validate_action_cfg()

    def reset(self) -> None:
        super().reset()
        self._step_index = 0
        self._step_started_at = self._env.sim.getTimeStamp()
        self._gripper_state = self.cfg.initial_gripper_state
        self._last_target_positions = {joint_name: READY_JOINT_POS[joint_name] for joint_name in self._arm_joint_names}

    def get_action(self):
        if self._completed:
            return None

        step = self._sequence[self._step_index]
        step_type = step["type"]
        now = self._env.sim.getTimeStamp()

        if step_type == "move_joints":
            target_positions = self._resolve_joint_targets(step)
            self._last_target_positions = target_positions
            if self._joints_reached(target_positions, float(step.get("tolerance", self.cfg.default_tolerance))):
                self._advance(now)
            elif self._timed_out(step, now):
                self._advance(now)
            return self._build_action(target_positions, self._gripper_state)

        if step_type == "move_to":
            target_positions = self._resolve_move_to_targets(step)
            self._last_target_positions = target_positions
            if self._joints_reached(target_positions, float(step.get("tolerance", self.cfg.default_tolerance))):
                self._advance(now)
            elif self._timed_out(step, now):
                self._advance(now)
            return self._build_action(target_positions, self._gripper_state)

        if step_type == "gripper":
            self._gripper_state = str(step["command"]).lower()
            if self._step_elapsed(now) >= float(step.get("duration_s", self.cfg.default_gripper_duration)):
                self._advance(now)
            return self._build_action(self._last_target_positions, self._gripper_state)

        if step_type == "sleep":
            if self._step_elapsed(now) >= float(step.get("duration_s", 0.0)):
                self._advance(now)
            return self._build_action(self._last_target_positions, self._gripper_state)

        raise ValueError(f"Unsupported GoFa scripted step type: {step_type!r}")

    def get_info(self):
        if self._completed:
            return ["GoFa scripted control", "sequence complete"]
        step = self._sequence[self._step_index]
        return [
            "GoFa scripted control",
            f"sequence: {self.cfg.sequence_path or 'inline'}",
            f"step {self._step_index + 1}/{len(self._sequence)}: {step['type']}",
        ]

    def _advance(self, now: float) -> None:
        self._step_index += 1
        self._step_started_at = now
        if self._step_index >= len(self._sequence):
            self._completed = True

    def _step_elapsed(self, now: float) -> float:
        return now - self._step_started_at

    def _timed_out(self, step: dict, now: float) -> bool:
        timeout_s = step.get("timeout_s")
        return timeout_s is not None and self._step_elapsed(now) >= float(timeout_s)

    def _resolve_joint_targets(self, step: dict) -> dict[str, float]:
        if "positions" not in step:
            raise ValueError("move_joints step requires a 'positions' mapping")
        target_positions = dict(self._last_target_positions)
        target_positions.update({name: float(value) for name, value in step["positions"].items()})
        return target_positions

    def _resolve_move_to_targets(self, step: dict) -> dict[str, float]:
        target_name = step.get("target")
        if not target_name:
            raise ValueError("move_to step requires a 'target'")

        target_asset = self._env.scene.assets[target_name]
        if not hasattr(target_asset, "body"):
            raise ValueError(f"Target asset {target_name!r} does not expose a rigid body")

        world_position = target_asset.body.getPosition()
        local_position = self._robot.ref_body.getFrame().transformPointToLocal(world_position)

        offset = step.get("offset", (0.0, 0.0, 0.0))
        target_translation = agx.Vec3(
            local_position.x() + float(offset[0]),
            local_position.y() + float(offset[1]),
            local_position.z() + float(offset[2]),
        )

        current_q = _joint_positions(self._robot, self._arm_joint_names)
        _, target_pose = self._chain.computeForwardKinematics(list(current_q))
        target_pose.setTranslate(target_translation)
        target_pose.setRotate(self._resolve_orientation(step.get("orientation")))

        status, output_q = self._chain.computeInverseKinematics(target_pose, list(current_q))
        if status != agxModel.KinematicChain.SUCCESS:
            return dict(self._last_target_positions)

        return {name: float(value) for name, value in zip(self._arm_joint_names, output_q, strict=True)}

    def _joints_reached(self, target_positions: dict[str, float], tolerance: float) -> bool:
        current_positions = _joint_positions(self._robot, self._arm_joint_names)
        current_positions_by_name = dict(zip(self._arm_joint_names, current_positions, strict=True))
        return all(
            abs(current_positions_by_name[name] - target_positions[name]) <= tolerance for name in self._arm_joint_names
        )

    def _build_action(self, target_positions: dict[str, float], gripper_state: str) -> list[float]:
        action = []
        for joint_name in self._arm_joint_names:
            scale = float(self._arm_scale[joint_name] if isinstance(self._arm_scale, dict) else self._arm_scale)
            offset = float(self._arm_offset[joint_name] if isinstance(self._arm_offset, dict) else self._arm_offset)
            if scale == 0.0:
                raise ValueError(f"GoFa arm action scale for {joint_name!r} must be non-zero")
            action.append((target_positions[joint_name] - offset) / scale)

        action.append(1.0 if gripper_state == "open" else -1.0)
        return action

    def _load_sequence(self) -> list[dict]:
        if self.cfg.sequence:
            return self._expand_sequence(self.cfg.sequence)
        if self.cfg.sequence_path is None:
            raise ValueError("GoFa scripted control requires either 'sequence' or 'sequence_path'")

        with open(self.cfg.sequence_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if isinstance(data, dict):
            sequence = data.get("sequence")
        else:
            sequence = data
        if not isinstance(sequence, list) or not sequence:
            raise ValueError("GoFa scripted control sequence must be a non-empty list")
        return self._expand_sequence(sequence)

    def _expand_sequence(self, sequence: list) -> list[dict]:
        expanded: list[dict] = []
        for item in sequence:
            expanded.extend(self._expand_step(item))
        return expanded

    def _expand_step(self, item) -> list[dict]:
        if isinstance(item, str):
            if item in {"open", "close"}:
                return [{"type": "gripper", "command": item}]
            raise ValueError(f"Unsupported scripted action string: {item!r}")

        if not isinstance(item, dict):
            raise ValueError(f"Unsupported scripted action format: {item!r}")

        if "type" in item:
            step = dict(item)
            if step["type"] == "grasp":
                return self._expand_grasp_step(step)
            return [step]

        if len(item) != 1:
            raise ValueError(f"Scripted action dict must contain exactly one key: {item!r}")

        action_name, action_value = next(iter(item.items()))
        if action_name in {"open", "close"}:
            step = {"type": "gripper", "command": action_name}
            if isinstance(action_value, dict):
                if "duration" in action_value:
                    step["duration_s"] = float(action_value["duration"])
                if "duration_s" in action_value:
                    step["duration_s"] = float(action_value["duration_s"])
            return [step]
        if action_name == "sleep":
            duration = action_value["duration"] if isinstance(action_value, dict) else action_value
            return [{"type": "sleep", "duration_s": float(duration)}]
        if action_name == "move_to":
            step = {"type": "move_to"}
            if not isinstance(action_value, dict):
                raise ValueError("move_to action requires a mapping")
            step.update(action_value)
            return [step]
        if action_name == "grasp":
            if not isinstance(action_value, dict):
                raise ValueError("grasp action requires a mapping")
            return self._expand_grasp_step({"type": "grasp", **action_value})
        if action_name == "move_joints":
            step = {"type": "move_joints"}
            if not isinstance(action_value, dict):
                raise ValueError("move_joints action requires a mapping")
            step.update(action_value)
            return [step]

        raise ValueError(f"Unsupported scripted action: {action_name!r}")

    def _expand_grasp_step(self, step: dict) -> list[dict]:
        target = step.get("target")
        if not target:
            raise ValueError("grasp step requires a 'target'")
        approach_offset = tuple(step.get("approach_offset", (0.0, 0.0, 0.12)))
        grasp_offset = tuple(step.get("grasp_offset", (0.0, 0.0, 0.02)))
        orientation = step.get("orientation", "down")
        tolerance = float(step.get("tolerance", self.cfg.default_tolerance))
        timeout_s = float(step.get("timeout_s", 3.0))
        return [
            {"type": "gripper", "command": "open", "duration_s": float(step.get("open_duration_s", 0.5))},
            {
                "type": "move_to",
                "target": target,
                "offset": approach_offset,
                "orientation": orientation,
                "tolerance": tolerance,
                "timeout_s": timeout_s,
            },
            {
                "type": "move_to",
                "target": target,
                "offset": grasp_offset,
                "orientation": orientation,
                "tolerance": tolerance,
                "timeout_s": timeout_s,
            },
            {"type": "gripper", "command": "close", "duration_s": float(step.get("close_duration_s", 0.8))},
        ]

    def _resolve_orientation(self, orientation):
        if orientation in (None, "current"):
            current_q = _joint_positions(self._robot, self._arm_joint_names)
            _, target_pose = self._chain.computeForwardKinematics(list(current_q))
            return agx.Quat(target_pose.getRotate())
        if orientation == "down":
            return agx.Quat(
                0,
                agx.Vec3(0, 0, 1),
                agx.PI,
                agx.Vec3(0, 1, 0),
                0,
                agx.Vec3(1, 0, 0),
            )
        if orientation == "up":
            return agx.Quat()
        raise ValueError(f"Unsupported move_to orientation: {orientation!r}")

    def _validate_action_cfg(self) -> None:
        if tuple(self._arm_action_cfg.joint_names) != ARM_JOINT_NAMES:
            raise ValueError("GoFa scripted controller expects the standard GoFa arm joint ordering")
        if tuple(self._gripper_action_cfg.joint_names) != (GRIPPER_JOINT_NAME,):
            raise ValueError("GoFa scripted controller expects the GoFa gripper binary action")


@configclass
class GoFaJointSequenceControllerCfg(ScriptedControllerCfg):
    class_type: type[ScriptedControllerBase] = GoFaJointSequenceController
    sequence: list[dict] = []
    sequence_path: str | None = None
    initial_gripper_state: str = "open"
    default_tolerance: float = 0.05
    default_gripper_duration: float = 0.5


@configclass
class GoFaScriptedControlCfg:
    joint_sequence = GoFaJointSequenceControllerCfg(
        sequence_path=str(Path(__file__).resolve().parent / "lift" / "scripted" / "default_sequence.yaml"),
    )


def create_env_cfg_with_scripted_control(
    cfg: ManagerBasedEnvCfg,
    sequence_path: str | None = None,
):
    scripted_cfg = GoFaScriptedControlCfg()
    if sequence_path is not None:
        scripted_cfg.joint_sequence.sequence_path = sequence_path
        scripted_cfg.joint_sequence.sequence = []
    cfg.scripted_control = scripted_cfg
    cfg.terminations.max_steps.params["limit"] = 4000
    return cfg
