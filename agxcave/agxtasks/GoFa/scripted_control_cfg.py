from __future__ import annotations

from pathlib import Path

import yaml

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa import ARM_JOINT_NAMES, GOFA_CFG, GRIPPER_JOINT_NAME
from agxcave.agxenvs.scripted_control import ScriptedControllerBase, ScriptedControllerCfg
from agxcave.agxenvs.utils.configclass import configclass


class GoFaJointSequenceController(ScriptedControllerBase):
    """Position-mode scripted controller for GoFa joint-space action sequences."""

    def _initialize_impl(self) -> None:
        self._robot = self._env.scene.assets["robot"]
        self._arm_action_cfg = self._env.cfg.actions.arm_action
        self._gripper_action_cfg = self._env.cfg.actions.gripper_action
        self._sequence = self._load_sequence()
        self._arm_joint_names = tuple(self._arm_action_cfg.joint_names)
        self._gripper_state = self.cfg.initial_gripper_state
        self._arm_scale = self._arm_action_cfg.scale
        self._arm_offset = self._arm_action_cfg.offset
        self._step_index = 0
        self._step_started_at = 0.0
        self._last_target_positions = {
            joint_name: GOFA_CFG.init_state.joint_pos[joint_name] for joint_name in self._arm_joint_names
        }
        self._validate_action_cfg()

    def reset(self) -> None:
        super().reset()
        self._step_index = 0
        self._step_started_at = self._env.sim.getTimeStamp()
        self._gripper_state = self.cfg.initial_gripper_state
        self._last_target_positions = {
            joint_name: GOFA_CFG.init_state.joint_pos[joint_name] for joint_name in self._arm_joint_names
        }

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

    def _joints_reached(self, target_positions: dict[str, float], tolerance: float) -> bool:
        current_positions = self._robot.get_joint_positions(self._arm_joint_names)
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
            return [dict(item) for item in self.cfg.sequence]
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
        return [dict(item) for item in sequence]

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
