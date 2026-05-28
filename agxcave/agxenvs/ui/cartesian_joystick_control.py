from __future__ import annotations

import math
from typing import TYPE_CHECKING

import agx
import agxModel
import numpy as np
import torch

from .teleop_base import TeleopDeviceBase

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.GoFa import GoFa
    from agxcave.agxenvs.mdp.actions.actions_cfg import JointPositionActionCfg, BinaryJointPositionActionCfg


_pygame = None


def _load_pygame():
    global _pygame
    if _pygame is None:
        import pygame

        _pygame = pygame
    return _pygame


class CartesianJoystickControl(TeleopDeviceBase):
    """Joystick teleoperation that moves the GoFa end-effector in Cartesian space."""

    def _initialize_impl(self) -> None:
        pygame = _load_pygame()
        pygame.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected - please connect a controller.")
        self._joy = pygame.joystick.Joystick(0)
        self._joy.init()
        self._human_on = True
        self._should_close = False
        self._terminate_episode = False

        self._robot: GoFa = self._env.scene.assets["robot"]  # type: ignore[assignment]
        self._chain: agxModel.SerialKinematicChain = self._robot.kinematic_chain
        self._arm_joint_names = tuple(self._robot.cfg.joint_names[:6])

        arm_action_cfg: JointPositionActionCfg = getattr(self._env.cfg.actions, self.cfg.arm_action_name)
        gripper_action_cfg: BinaryJointPositionActionCfg = getattr(self._env.cfg.actions, self.cfg.gripper_action_name)
        self._arm_action_scale = arm_action_cfg.scale
        self._arm_action_offset = arm_action_cfg.offset
        self._gripper_joint_name = gripper_action_cfg.joint_names[0]

        q = self._robot.get_joint_positions(self._arm_joint_names)
        _, self._target_pose = self._chain.computeForwardKinematics(list(q))
        self._target_joint_positions = self._robot.joint_interface.positions(self._arm_joint_names)
        self._gripper_raw = 1.0

    def reset(self) -> None:
        q = self._robot.get_joint_positions(self._arm_joint_names)
        _, self._target_pose = self._chain.computeForwardKinematics(list(q))
        self._target_joint_positions = self._robot.joint_interface.positions(self._arm_joint_names)
        self._gripper_raw = 1.0
        self._terminate_episode = False

    def get_action(self) -> np.ndarray:
        pygame = _load_pygame()
        for evt in pygame.event.get():
            if evt.type == pygame.QUIT:
                self._should_close = True
            elif evt.type == pygame.JOYBUTTONDOWN:
                if evt.button == 2:  # triangle
                    self._should_close = True
                elif evt.button == 3:  # square
                    self._terminate_episode = True

        delta_pos = self._read_translation_delta()
        delta_rot = self._read_rotation_delta()

        if np.any(delta_pos):
            pos = self._target_pose.getTranslate()
            pos = agx.Vec3(pos.x() + delta_pos[0], pos.y() + delta_pos[1], pos.z() + delta_pos[2])
            self._target_pose.setTranslate(self._clamp_position(pos))

        if np.any(delta_rot):
            self._apply_local_rotation(delta_rot)

        current_q = self._robot.get_joint_positions(self._arm_joint_names)
        status, output_q = self._chain.computeInverseKinematics(self._target_pose, list(current_q))
        if status == agxModel.KinematicChain.SUCCESS:
            self._target_joint_positions = {name: float(value) for name, value in zip(self._arm_joint_names, output_q)}

        self._gripper_raw = self._read_gripper_raw()
        return self._build_action_vector()

    def should_terminate_episode(self) -> bool:
        return self._terminate_episode

    def get_info(self):
        return [
            "GoFa Cartesian Joystick",
            "-" * 50,
            "Left stick: X/Y translation",
            "Right stick vertical: Z translation",
            "Right stick horizontal: pitch",
            "L1/R1: roll",
            "D-pad left/right: yaw",
            "Cross/Circle: open/close gripper",
            "Square: terminate episode",
            "Triangle: close application",
        ]

    def _read_translation_delta(self) -> np.ndarray:
        left_x = self._apply_deadzone(-self._joy.get_axis(0))
        left_y = self._apply_deadzone(-self._joy.get_axis(1))
        right_y = self._apply_deadzone(-self._joy.get_axis(4))
        return self.cfg.position_step * np.array([left_y, left_x, right_y], dtype=float)

    def _read_rotation_delta(self) -> np.ndarray:
        pitch = self._apply_deadzone(-self._joy.get_axis(3))
        roll = float(self._joy.get_button(5) - self._joy.get_button(4))
        hat_x = 0
        if self._joy.get_numhats():
            hat_x, _ = self._joy.get_hat(0)
        yaw = float(hat_x)
        return np.deg2rad(self.cfg.rotation_step) * np.array([roll, pitch, yaw], dtype=float)

    def _read_gripper_raw(self) -> float:
        open_pressed = self._joy.get_button(0)  # cross
        close_pressed = self._joy.get_button(1)  # circle
        return float(open_pressed) - float(close_pressed)

    def _apply_local_rotation(self, delta_rot: np.ndarray) -> None:
        current_rot = agx.Quat(self._target_pose.getRotate())
        local_axes = (
            agx.Vec3(1, 0, 0),
            agx.Vec3(0, 1, 0),
            agx.Vec3(0, 0, 1),
        )
        updated_rot = current_rot
        for angle, axis in zip(delta_rot, local_axes):
            if math.isclose(angle, 0.0, abs_tol=1e-9):
                continue
            updated_rot = agx.Quat(float(angle), axis) * updated_rot
        self._target_pose.setRotate(updated_rot)

    def _clamp_position(self, pos: agx.Vec3) -> agx.Vec3:
        min_v = self.cfg.workspace_min
        max_v = self.cfg.workspace_max
        return agx.Vec3(
            max(min_v[0], min(max_v[0], pos.x())),
            max(min_v[1], min(max_v[1], pos.y())),
            max(min_v[2], min(max_v[2], pos.z())),
        )

    def _build_action_vector(self) -> np.ndarray:
        raw_arm = []
        for joint_name in self._arm_joint_names:
            target = self._target_joint_positions[joint_name]
            scale = self._resolve_scale(joint_name)
            offset = self._resolve_offset(joint_name)
            raw_arm.append((target - offset) / scale)

        raw = np.array([*raw_arm, self._gripper_raw], dtype=np.float32)
        return raw

    def _resolve_scale(self, joint_name: str) -> float:
        scale = self._arm_action_scale
        if isinstance(scale, dict):
            return float(scale.get(joint_name, 1.0))
        if torch.is_tensor(scale):
            idx = self._arm_joint_names.index(joint_name)
            return float(scale[idx].item())
        return float(scale)

    def _resolve_offset(self, joint_name: str) -> float:
        offset = self._arm_action_offset
        if isinstance(offset, dict):
            return float(offset.get(joint_name, 0.0))
        if torch.is_tensor(offset):
            idx = self._arm_joint_names.index(joint_name)
            return float(offset[idx].item())
        return float(offset)

    def _apply_deadzone(self, value: float) -> float:
        return 0.0 if abs(value) < self.cfg.deadzone else value
