"""Score AGXCave humanoid checkpoints on fixed velocity-command scenarios.

This is the AGXCave counterpart of Omar's debug_score_checkpoints.py. It runs
headless by default, applies fixed high-level velocity commands, and prints how
closely the robot's measured pelvis velocity follows those commands.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp import contact_utils
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper
from agxcave.cli.hydra_cli_utils import add_hydra_args, build_hydra_argv
from agxcave.cli.play_cli import _agent_cfg_value


@dataclass(frozen=True)
class Scenario:
    name: str
    command: tuple[float, float, float]
    steps: int


DEFAULT_SCENARIOS = [
    Scenario("zero", (0.0, 0.0, 0.0), 250),
    Scenario("fwd_03", (0.3, 0.0, 0.0), 250),
    Scenario("fwd_06", (0.6, 0.0, 0.0), 250),
    Scenario("bwd_03", (-0.3, 0.0, 0.0), 250),
    Scenario("lat_p02", (0.0, 0.2, 0.0), 250),
    Scenario("lat_n02", (0.0, -0.2, 0.0), 250),
    Scenario("yaw_p02", (0.0, 0.0, 0.2), 250),
    Scenario("yaw_n02", (0.0, 0.0, -0.2), 250),
    Scenario("yaw_p05", (0.0, 0.0, 0.5), 250),
    Scenario("yaw_n05", (0.0, 0.0, -0.5), 250),
]


OMAR_SCENARIOS = [
    Scenario("zero", (0.0, 0.0, 0.0), 150),
    Scenario("fwd_03", (0.3, 0.0, 0.0), 150),
    Scenario("fwd_08", (0.8, 0.0, 0.0), 150),
    Scenario("lat_p01", (0.0, 0.1, 0.0), 150),
    Scenario("lat_n01", (0.0, -0.1, 0.0), 150),
    Scenario("yaw_p02", (0.0, 0.0, 0.2), 150),
    Scenario("yaw_n02", (0.0, 0.0, -0.2), 150),
    Scenario("yaw_p08", (0.0, 0.0, 0.8), 150),
    Scenario("yaw_n08", (0.0, 0.0, -0.8), 150),
]


YAW_BIAS_SCENARIOS = [
    Scenario("zero", (0.0, 0.0, 0.0), 200),
    Scenario("fwd03_yaw_n03", (0.3, 0.0, -0.3), 200),
    Scenario("fwd03_yaw_n02", (0.3, 0.0, -0.2), 200),
    Scenario("fwd03_yaw_n01", (0.3, 0.0, -0.1), 200),
    Scenario("fwd03_yaw_00", (0.3, 0.0, 0.0), 200),
    Scenario("fwd03_yaw_p01", (0.3, 0.0, 0.1), 200),
    Scenario("fwd03_yaw_p02", (0.3, 0.0, 0.2), 200),
    Scenario("fwd03_yaw_p03", (0.3, 0.0, 0.3), 200),
    Scenario("fwd06_yaw_n03", (0.6, 0.0, -0.3), 200),
    Scenario("fwd06_yaw_n02", (0.6, 0.0, -0.2), 200),
    Scenario("fwd06_yaw_n01", (0.6, 0.0, -0.1), 200),
    Scenario("fwd06_yaw_00", (0.6, 0.0, 0.0), 200),
    Scenario("fwd06_yaw_p01", (0.6, 0.0, 0.1), 200),
    Scenario("fwd06_yaw_p02", (0.6, 0.0, 0.2), 200),
    Scenario("fwd06_yaw_p03", (0.6, 0.0, 0.3), 200),
]


SPEED_SCENARIOS = [
    Scenario("zero", (0.0, 0.0, 0.0), 160),
    Scenario("fwd_03", (0.3, 0.0, 0.0), 180),
    Scenario("fwd_06", (0.6, 0.0, 0.0), 180),
    Scenario("fwd_10", (1.0, 0.0, 0.0), 180),
    Scenario("fwd_14", (1.4, 0.0, 0.0), 180),
    Scenario("fwd_18", (1.8, 0.0, 0.0), 180),
    Scenario("fwd_20", (2.0, 0.0, 0.0), 180),
    Scenario("yaw_p05", (0.0, 0.0, 0.5), 180),
    Scenario("yaw_n05", (0.0, 0.0, -0.5), 180),
    Scenario("fwd10_yaw_p03", (1.0, 0.0, 0.3), 180),
    Scenario("fwd10_yaw_n03", (1.0, 0.0, -0.3), 180),
    Scenario("fwd16_yaw_p03", (1.6, 0.0, 0.3), 180),
    Scenario("fwd16_yaw_n03", (1.6, 0.0, -0.3), 180),
]


YAW_BIAS_SPEED_SCENARIOS = [
    Scenario("zero", (0.0, 0.0, 0.0), 160),
    Scenario("fwd06_yaw_n10", (0.6, 0.0, -1.0), 180),
    Scenario("fwd06_yaw_n06", (0.6, 0.0, -0.6), 180),
    Scenario("fwd06_yaw_n03", (0.6, 0.0, -0.3), 180),
    Scenario("fwd06_yaw_00", (0.6, 0.0, 0.0), 180),
    Scenario("fwd06_yaw_p03", (0.6, 0.0, 0.3), 180),
    Scenario("fwd06_yaw_p06", (0.6, 0.0, 0.6), 180),
    Scenario("fwd06_yaw_p10", (0.6, 0.0, 1.0), 180),
    Scenario("fwd10_yaw_n10", (1.0, 0.0, -1.0), 180),
    Scenario("fwd10_yaw_n06", (1.0, 0.0, -0.6), 180),
    Scenario("fwd10_yaw_n03", (1.0, 0.0, -0.3), 180),
    Scenario("fwd10_yaw_00", (1.0, 0.0, 0.0), 180),
    Scenario("fwd10_yaw_p03", (1.0, 0.0, 0.3), 180),
    Scenario("fwd10_yaw_p06", (1.0, 0.0, 0.6), 180),
    Scenario("fwd10_yaw_p10", (1.0, 0.0, 1.0), 180),
    Scenario("fwd14_yaw_n10", (1.4, 0.0, -1.0), 180),
    Scenario("fwd14_yaw_n06", (1.4, 0.0, -0.6), 180),
    Scenario("fwd14_yaw_n03", (1.4, 0.0, -0.3), 180),
    Scenario("fwd14_yaw_00", (1.4, 0.0, 0.0), 180),
    Scenario("fwd14_yaw_p03", (1.4, 0.0, 0.3), 180),
    Scenario("fwd14_yaw_p06", (1.4, 0.0, 0.6), 180),
    Scenario("fwd14_yaw_p10", (1.4, 0.0, 1.0), 180),
    Scenario("fwd18_yaw_n10", (1.8, 0.0, -1.0), 180),
    Scenario("fwd18_yaw_n06", (1.8, 0.0, -0.6), 180),
    Scenario("fwd18_yaw_n03", (1.8, 0.0, -0.3), 180),
    Scenario("fwd18_yaw_00", (1.8, 0.0, 0.0), 180),
    Scenario("fwd18_yaw_p03", (1.8, 0.0, 0.3), 180),
    Scenario("fwd18_yaw_p06", (1.8, 0.0, 0.6), 180),
    Scenario("fwd18_yaw_p10", (1.8, 0.0, 1.0), 180),
]


LATERAL_SPEED_SCENARIOS = [
    Scenario("zero", (0.0, 0.0, 0.0), 160),
    Scenario("lat_n05", (0.0, -0.5, 0.0), 180),
    Scenario("lat_n03", (0.0, -0.3, 0.0), 180),
    Scenario("lat_p03", (0.0, 0.3, 0.0), 180),
    Scenario("lat_p05", (0.0, 0.5, 0.0), 180),
    Scenario("fwd06_lat_n03", (0.6, -0.3, 0.0), 180),
    Scenario("fwd06_lat_p03", (0.6, 0.3, 0.0), 180),
    Scenario("fwd10_lat_n03", (1.0, -0.3, 0.0), 180),
    Scenario("fwd10_lat_p03", (1.0, 0.3, 0.0), 180),
    Scenario("lat_n03_yaw_p03", (0.0, -0.3, 0.3), 180),
    Scenario("lat_p03_yaw_n03", (0.0, 0.3, -0.3), 180),
]


SCENARIO_SETS = {
    "agxcave": DEFAULT_SCENARIOS,
    "lateral_speed": LATERAL_SPEED_SCENARIOS,
    "omar": OMAR_SCENARIOS,
    "speed": SPEED_SCENARIOS,
    "yaw_bias": YAW_BIAS_SCENARIOS,
    "yaw_bias_speed": YAW_BIAS_SPEED_SCENARIOS,
}


def configure_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score AGXCave humanoid velocity-command tracking for trained SB3 checkpoints."
    )
    parser.add_argument("--task", type=str, required=True, help="Name of the AGXCave task.")
    parser.add_argument("--load_run", type=str, required=True, help="Run timestamp folder to load.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        nargs="+",
        default=["final"],
        help="One or more checkpoints, e.g. final 1000000 5000000.",
    )
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--command_term", type=str, default="base_velocity")
    parser.add_argument(
        "--scenario_set",
        type=str,
        choices=sorted(SCENARIO_SETS.keys()),
        default="agxcave",
        help="Command scenario set to run. Use 'omar' for direct comparison with Omar's scorer.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="Ignore this many initial samples in each command window when averaging velocities.",
    )
    parser.add_argument(
        "--reset_per_scenario",
        action="store_true",
        help="Reset the environment before each command scenario instead of chaining all scenarios in one episode.",
    )
    parser.add_argument("--render", action="store_true", help="Enable graphics while scoring.")
    parser.add_argument(
        "--pipeline_check",
        action="store_true",
        help="Run a short verbose command/observation/action/reward pipeline check.",
    )
    parser.add_argument(
        "--pipeline_steps",
        type=int,
        default=5,
        help="Number of steps to print when --pipeline_check is enabled.",
    )
    parser.add_argument(
        "--pipeline_command",
        type=float,
        nargs=3,
        default=(0.8, 0.0, 0.0),
        metavar=("VX", "VY", "WZ"),
        help="Fixed command used by --pipeline_check.",
    )
    add_hydra_args(parser)
    parser.add_argument(
        "agx_args",
        nargs=argparse.REMAINDER,
        help="Additional AGX arguments (use '--' to separate).",
    )
    return parser


def _checkpoint_path(agent_cfg, load_run: str, checkpoint: str) -> tuple[str, str]:
    experiment_name = _agent_cfg_value(agent_cfg, "experiment_name", None)
    run_dir = os.path.join("logs", "sb3", experiment_name, load_run)

    if checkpoint == "final":
        return os.path.join(run_dir, "final_model.zip"), "final"
    return os.path.join(run_dir, f"model_checkpoint_{checkpoint}_steps.zip"), f"{checkpoint}_steps"


def _set_command(env, command_term: str, command_xyz: tuple[float, float, float]) -> None:
    env = env.unwrapped
    command = torch.tensor([*command_xyz, 0.0], device=env.device, dtype=torch.float32)
    env.set_command_now(command_term, command, recompute_observation=True)


def _flat_obs(wrapped_env: EpisodeStatsWrapper, base_env):
    return wrapped_env.observation(base_env.unwrapped.obs_buf)


def _pelvis_position(env) -> np.ndarray:
    pelvis = env.unwrapped.scene.assets["robot"].ref_body
    pos = pelvis.getPosition()
    return np.array([pos.x(), pos.y(), pos.z()], dtype=np.float64)


def _local_pelvis_velocity(env) -> tuple[np.ndarray, np.ndarray]:
    pelvis = env.unwrapped.scene.assets["robot"].ref_body
    lin = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    ang = pelvis.getFrame().transformVectorToLocal(pelvis.getAngularVelocity())
    return (
        np.array([lin.x(), lin.y(), lin.z()], dtype=np.float64),
        np.array([ang.x(), ang.y(), ang.z()], dtype=np.float64),
    )


def _foot_diagnostics(env) -> dict[str, np.ndarray]:
    robot = env.unwrapped.scene.assets["robot"]

    left_z = 0.0
    right_z = 0.0
    left_vel_xy = np.zeros(2, dtype=np.float64)
    right_vel_xy = np.zeros(2, dtype=np.float64)
    if robot.left_foot_body is not None:
        left_z = robot.left_foot_body.getPosition().z()
        left_vel = robot.left_foot_body.getVelocity()
        left_vel_xy = np.array([left_vel.x(), left_vel.y()], dtype=np.float64)
    if robot.right_foot_body is not None:
        right_z = robot.right_foot_body.getPosition().z()
        right_vel = robot.right_foot_body.getVelocity()
        right_vel_xy = np.array([right_vel.x(), right_vel.y()], dtype=np.float64)

    foot_forces = contact_utils.foot_contact_forces(env.unwrapped)
    contact = foot_forces[:, 2] > 1.0

    return {
        "foot_z": np.array([left_z, right_z], dtype=np.float64),
        "foot_vel_xy": np.vstack([left_vel_xy, right_vel_xy]),
        "foot_vel_xy_norm": np.array(
            [np.linalg.norm(left_vel_xy), np.linalg.norm(right_vel_xy)],
            dtype=np.float64,
        ),
        "foot_contact": contact.astype(np.float64),
        "foot_force_z": foot_forces[:, 2].astype(np.float64),
    }


def _joint_names(env) -> tuple[str, ...]:
    return tuple(env.unwrapped.scene.assets["robot"].cfg.joint_names)


def _side_indices(joint_names: tuple[str, ...], *, legs_only: bool) -> tuple[list[int], list[int]]:
    left = []
    right = []
    leg_tokens = ("hip", "knee", "ankle")

    for idx, name in enumerate(joint_names):
        if legs_only and not any(token in name for token in leg_tokens):
            continue
        if ".left_" in name:
            left.append(idx)
        elif ".right_" in name:
            right.append(idx)

    return left, right


def _predict_raw_action(model: PPO, obs) -> np.ndarray:
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        raw_action = model.policy._predict(obs_tensor, deterministic=True)
    return raw_action.cpu().numpy().reshape(-1)


def _flat_obs_array(obs) -> np.ndarray:
    if isinstance(obs, dict):
        obs = obs["policy"]
    return np.asarray(obs, dtype=np.float64).reshape(-1)


def _tracking_rewards_from_state(command: np.ndarray, lin_vel: np.ndarray, ang_vel: np.ndarray) -> tuple[float, float]:
    lin_error = float(np.sum(np.square(command[:2] - lin_vel[:2])))
    ang_error = float(np.square(command[2] - ang_vel[2]))
    return float(np.exp(-lin_error / 0.25)), float(np.exp(-ang_error / 0.25))


def _pipeline_check(
    base_env,
    wrapped_env,
    model: PPO,
    seed: int,
    command_term: str,
    command_xyz: tuple[float, float, float],
    steps: int,
) -> None:
    """Print the key AGXCave humanoid policy pipeline boundaries for a few steps."""

    obs, _ = wrapped_env.reset(seed=seed)
    command_np = np.asarray(command_xyz, dtype=np.float64)
    low = np.asarray(base_env.action_space.low, dtype=np.float64).reshape(-1)
    high = np.asarray(base_env.action_space.high, dtype=np.float64).reshape(-1)
    joint_term = base_env.unwrapped.action_manager.get_term("joint_pos")

    print("\nPIPELINE CHECK")
    print(f"seed={seed} command=({command_np[0]:+.3f},{command_np[1]:+.3f},{command_np[2]:+.3f}) steps={steps}")
    print("Expected humanoid observation scales:")
    print("  base_lin_vel * [2,2,2], base_ang_vel * [0.25,0.25,0.25], command * [2,2,0.25]")
    print("Expected action processing:")
    print("  clipped_raw_action -> processed_action = clipped_raw_action * action_scale -> target = ref_p + processed_action")

    for step_idx in range(steps):
        _set_command(base_env, command_term, command_xyz)
        obs = _flat_obs(wrapped_env, base_env)
        obs_flat = _flat_obs_array(obs)

        stored_command = base_env.unwrapped.command_manager.get_command(command_term).detach().cpu().numpy()
        lin_pre, ang_pre = _local_pelvis_velocity(base_env)
        reward_lin_pre, reward_ang_pre = _tracking_rewards_from_state(command_np, lin_pre, ang_pre)

        raw_action = _predict_raw_action(model, obs)
        action, _ = model.predict(obs, deterministic=True)
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        clipped_raw = np.clip(raw_action, low, high)
        expected_processed = clipped_raw * 0.25

        obs_base_lin = obs_flat[0:3]
        obs_base_ang = obs_flat[3:6]
        obs_command = obs_flat[6:9]
        obs_last_action = obs_flat[50:69]

        obs, _, terminated, truncated, info = wrapped_env.step(action)
        lin_post, ang_post = _local_pelvis_velocity(base_env)
        processed = joint_term.processed_actions.detach().cpu().numpy().reshape(-1)
        current_action = base_env.unwrapped.action_manager.action.detach().cpu().numpy().reshape(-1)
        previous_action = base_env.unwrapped.action_manager.prev_action.detach().cpu().numpy().reshape(-1)
        reward_lin_post, reward_ang_post = _tracking_rewards_from_state(command_np, lin_post, ang_post)

        print(f"\nstep={step_idx}")
        print(
            "  command stored/raw      "
            f"= ({stored_command[0]:+.3f},{stored_command[1]:+.3f},{stored_command[2]:+.3f})"
        )
        print(
            "  obs command slice       "
            f"= ({obs_command[0]:+.3f},{obs_command[1]:+.3f},{obs_command[2]:+.3f}) "
            f"expected=({2.0 * command_np[0]:+.3f},{2.0 * command_np[1]:+.3f},{0.25 * command_np[2]:+.3f})"
        )
        print(
            "  pre vel raw             "
            f"lin=({lin_pre[0]:+.3f},{lin_pre[1]:+.3f},{lin_pre[2]:+.3f}) "
            f"ang_z={ang_pre[2]:+.3f}"
        )
        print(
            "  obs velocity slices     "
            f"lin=({obs_base_lin[0]:+.3f},{obs_base_lin[1]:+.3f},{obs_base_lin[2]:+.3f}) "
            f"ang=({obs_base_ang[0]:+.3f},{obs_base_ang[1]:+.3f},{obs_base_ang[2]:+.3f})"
        )
        print(
            "  tracking reward manual  "
            f"pre=(lin {reward_lin_pre:.3f}, yaw {reward_ang_pre:.3f}) "
            f"post=(lin {reward_lin_post:.3f}, yaw {reward_ang_post:.3f})"
        )
        print(
            "  action stats            "
            f"raw_abs_mean={np.mean(np.abs(raw_action)):.3f} "
            f"clipped_abs_mean={np.mean(np.abs(action)):.3f} "
            f"raw_outside={100.0 * np.mean((raw_action < low) | (raw_action > high)):.1f}%"
        )
        print(
            "  processed action check  "
            f"max_abs_diff={np.max(np.abs(processed - expected_processed)):.6f} "
            f"processed_abs_mean={np.mean(np.abs(processed)):.3f}"
        )
        print(
            "  action timing check     "
            f"obs_last_abs_mean={np.mean(np.abs(obs_last_action)):.3f} "
            f"prev_abs_mean={np.mean(np.abs(previous_action)):.3f} "
            f"current_abs_mean={np.mean(np.abs(current_action)):.3f}"
        )
        print(
            "  post vel raw            "
            f"lin=({lin_post[0]:+.3f},{lin_post[1]:+.3f},{lin_post[2]:+.3f}) "
            f"ang_z={ang_post[2]:+.3f}"
        )

        if terminated or truncated:
            print(f"  stopped early terminated={terminated} truncated={truncated} extras={info.get('extras', {})}")
            break


def _action_limit_stats(actions: list[np.ndarray], raw_actions: list[np.ndarray], low: np.ndarray, high: np.ndarray):
    if not actions:
        return {
            "act_abs_mean": 0.0,
            "act_abs_max": 0.0,
            "raw_outside_frac": 0.0,
            "clip_delta_max": 0.0,
            "near_limit_frac": 0.0,
        }

    stacked = np.vstack(actions)
    raw_stacked = np.vstack(raw_actions) if raw_actions else stacked
    span = high - low
    tol = np.maximum(0.05 * span, 1e-6)
    near_limit = (stacked <= low + tol) | (stacked >= high - tol)
    raw_outside = (raw_stacked < low) | (raw_stacked > high)
    return {
        "act_abs_mean": float(np.mean(np.abs(stacked))),
        "act_abs_max": float(np.max(np.abs(stacked))),
        "raw_outside_frac": float(np.mean(raw_outside)),
        "clip_delta_max": float(np.max(np.abs(raw_stacked - stacked))),
        "near_limit_frac": float(np.mean(near_limit)),
    }


def _side_action_stats(
    actions: list[np.ndarray],
    raw_actions: list[np.ndarray],
    joint_names: tuple[str, ...],
    warmup: int,
) -> dict[str, float]:
    if not actions:
        return {
            "left_leg_action_abs": 0.0,
            "right_leg_action_abs": 0.0,
            "leg_action_abs_delta": 0.0,
            "left_leg_raw_abs": 0.0,
            "right_leg_raw_abs": 0.0,
            "leg_raw_abs_delta": 0.0,
        }

    stacked = np.vstack(actions)
    raw_stacked = np.vstack(raw_actions) if raw_actions else stacked
    usable_start = min(warmup, len(stacked))
    stacked = stacked[usable_start:]
    raw_stacked = raw_stacked[usable_start:]

    left_leg, right_leg = _side_indices(joint_names, legs_only=True)
    if not left_leg or not right_leg or len(stacked) == 0:
        return {
            "left_leg_action_abs": 0.0,
            "right_leg_action_abs": 0.0,
            "leg_action_abs_delta": 0.0,
            "left_leg_raw_abs": 0.0,
            "right_leg_raw_abs": 0.0,
            "leg_raw_abs_delta": 0.0,
        }

    left_action_abs = float(np.mean(np.abs(stacked[:, left_leg])))
    right_action_abs = float(np.mean(np.abs(stacked[:, right_leg])))
    left_raw_abs = float(np.mean(np.abs(raw_stacked[:, left_leg])))
    right_raw_abs = float(np.mean(np.abs(raw_stacked[:, right_leg])))

    return {
        "left_leg_action_abs": left_action_abs,
        "right_leg_action_abs": right_action_abs,
        "leg_action_abs_delta": left_action_abs - right_action_abs,
        "left_leg_raw_abs": left_raw_abs,
        "right_leg_raw_abs": right_raw_abs,
        "leg_raw_abs_delta": left_raw_abs - right_raw_abs,
    }


def _foot_stats(samples: dict, warmup: int) -> dict[str, float]:
    foot_z = np.vstack(samples["foot_z"]) if samples["foot_z"] else np.zeros((0, 2), dtype=np.float64)
    foot_vel_xy_norm = (
        np.vstack(samples["foot_vel_xy_norm"]) if samples["foot_vel_xy_norm"] else np.zeros((0, 2), dtype=np.float64)
    )
    foot_contact = (
        np.vstack(samples["foot_contact"]) if samples["foot_contact"] else np.zeros((0, 2), dtype=np.float64)
    )
    foot_force_z = (
        np.vstack(samples["foot_force_z"]) if samples["foot_force_z"] else np.zeros((0, 2), dtype=np.float64)
    )

    usable_start = min(warmup, len(foot_z))
    foot_z_eval = foot_z[usable_start:]
    foot_vel_xy_norm_eval = foot_vel_xy_norm[usable_start:]
    contact_eval = foot_contact[usable_start:]
    force_eval = foot_force_z[usable_start:]

    if len(foot_z_eval) == 0:
        return {
            "left_contact_duty": 0.0,
            "right_contact_duty": 0.0,
            "contact_duty_delta": 0.0,
            "left_foot_z_mean": 0.0,
            "right_foot_z_mean": 0.0,
            "foot_z_mean_delta": 0.0,
            "left_foot_z_max": 0.0,
            "right_foot_z_max": 0.0,
            "foot_z_max_delta": 0.0,
            "left_force_z_mean": 0.0,
            "right_force_z_mean": 0.0,
            "force_z_mean_delta": 0.0,
            "left_force_z_max": 0.0,
            "right_force_z_max": 0.0,
            "force_z_max_delta": 0.0,
            "left_stance_slip_mean": 0.0,
            "right_stance_slip_mean": 0.0,
            "stance_slip_mean": 0.0,
            "stance_slip_max": 0.0,
            "stance_slip_delta": 0.0,
        }

    left_contact_duty = float(np.mean(contact_eval[:, 0]))
    right_contact_duty = float(np.mean(contact_eval[:, 1]))
    left_z_mean = float(np.mean(foot_z_eval[:, 0]))
    right_z_mean = float(np.mean(foot_z_eval[:, 1]))
    left_z_max = float(np.max(foot_z_eval[:, 0]))
    right_z_max = float(np.max(foot_z_eval[:, 1]))
    left_force_z = float(np.mean(force_eval[:, 0]))
    right_force_z = float(np.mean(force_eval[:, 1]))
    left_force_z_max = float(np.max(force_eval[:, 0]))
    right_force_z_max = float(np.max(force_eval[:, 1]))

    left_contact = contact_eval[:, 0] > 0.5
    right_contact = contact_eval[:, 1] > 0.5
    left_slip_samples = foot_vel_xy_norm_eval[left_contact, 0]
    right_slip_samples = foot_vel_xy_norm_eval[right_contact, 1]
    all_slip_samples = np.concatenate([left_slip_samples, right_slip_samples])

    left_stance_slip = float(np.mean(left_slip_samples)) if len(left_slip_samples) else 0.0
    right_stance_slip = float(np.mean(right_slip_samples)) if len(right_slip_samples) else 0.0
    stance_slip = float(np.mean(all_slip_samples)) if len(all_slip_samples) else 0.0
    stance_slip_max = float(np.max(all_slip_samples)) if len(all_slip_samples) else 0.0

    return {
        "left_contact_duty": left_contact_duty,
        "right_contact_duty": right_contact_duty,
        "contact_duty_delta": left_contact_duty - right_contact_duty,
        "left_foot_z_mean": left_z_mean,
        "right_foot_z_mean": right_z_mean,
        "foot_z_mean_delta": left_z_mean - right_z_mean,
        "left_foot_z_max": left_z_max,
        "right_foot_z_max": right_z_max,
        "foot_z_max_delta": left_z_max - right_z_max,
        "left_force_z_mean": left_force_z,
        "right_force_z_mean": right_force_z,
        "force_z_mean_delta": left_force_z - right_force_z,
        "left_force_z_max": left_force_z_max,
        "right_force_z_max": right_force_z_max,
        "force_z_max_delta": left_force_z_max - right_force_z_max,
        "left_stance_slip_mean": left_stance_slip,
        "right_stance_slip_mean": right_stance_slip,
        "stance_slip_mean": stance_slip,
        "stance_slip_max": stance_slip_max,
        "stance_slip_delta": left_stance_slip - right_stance_slip,
    }


def _scenario_stats(name: str, command: tuple[float, float, float], samples: dict, warmup: int):
    lin = np.vstack(samples["lin"]) if samples["lin"] else np.zeros((0, 3), dtype=np.float64)
    ang = np.vstack(samples["ang"]) if samples["ang"] else np.zeros((0, 3), dtype=np.float64)
    usable_start = min(warmup, len(lin))
    lin_eval = lin[usable_start:]
    ang_eval = ang[usable_start:]

    cmd = np.array(command, dtype=np.float64)
    mean_lin = np.mean(lin_eval, axis=0) if len(lin_eval) else np.zeros(3)
    mean_ang = np.mean(ang_eval, axis=0) if len(ang_eval) else np.zeros(3)
    err_samples = np.column_stack(
        [
            cmd[0] - lin_eval[:, 0],
            cmd[1] - lin_eval[:, 1],
            cmd[2] - ang_eval[:, 2],
        ]
    ) if len(lin_eval) else np.zeros((0, 3))

    start_pos = samples["start"]
    end_pos = samples["end"] if samples["end"] is not None else start_pos
    action_stats = _action_limit_stats(
        samples["actions"],
        samples["raw_actions"],
        samples["action_low"],
        samples["action_high"],
    )
    side_action_stats = _side_action_stats(
        samples["actions"],
        samples["raw_actions"],
        samples["joint_names"],
        warmup,
    )
    foot_stats = _foot_stats(samples, warmup)
    step_dt = float(samples.get("step_dt", 0.0))
    yaw_integral = float(np.sum(ang_eval[:, 2]) * step_dt) if len(ang_eval) else 0.0

    return {
        "name": name,
        "cmd_vx": float(cmd[0]),
        "cmd_vy": float(cmd[1]),
        "cmd_wz": float(cmd[2]),
        "steps": len(samples["lin"]),
        "eval_steps": len(lin_eval),
        "mean_vx": float(mean_lin[0]),
        "mean_vy": float(mean_lin[1]),
        "mean_wz": float(mean_ang[2]),
        "mae_vx": float(np.mean(np.abs(err_samples[:, 0]))) if len(err_samples) else 0.0,
        "mae_vy": float(np.mean(np.abs(err_samples[:, 1]))) if len(err_samples) else 0.0,
        "mae_wz": float(np.mean(np.abs(err_samples[:, 2]))) if len(err_samples) else 0.0,
        "rmse_vx": float(np.sqrt(np.mean(err_samples[:, 0] ** 2))) if len(err_samples) else 0.0,
        "rmse_vy": float(np.sqrt(np.mean(err_samples[:, 1] ** 2))) if len(err_samples) else 0.0,
        "rmse_wz": float(np.sqrt(np.mean(err_samples[:, 2] ** 2))) if len(err_samples) else 0.0,
        "disp_x": float(end_pos[0] - start_pos[0]),
        "disp_y": float(end_pos[1] - start_pos[1]),
        "yaw_int": yaw_integral,
        "fell": bool(samples["fell"]),
        "timeout": bool(samples["timeout"]),
        **action_stats,
        **side_action_stats,
        **foot_stats,
    }


def run_episode(
    base_env,
    wrapped_env,
    model: PPO,
    seed: int,
    command_term: str,
    warmup: int,
    scenarios: list[Scenario],
):
    obs, _ = wrapped_env.reset(seed=seed)
    low = np.asarray(base_env.action_space.low, dtype=np.float64).reshape(-1)
    high = np.asarray(base_env.action_space.high, dtype=np.float64).reshape(-1)
    joint_names = _joint_names(base_env)

    results = []
    terminated = False
    truncated = False

    for scenario in scenarios:
        _set_command(base_env, command_term, scenario.command)
        obs = _flat_obs(wrapped_env, base_env)
        samples = {
            "start": _pelvis_position(base_env),
            "end": None,
            "lin": [],
            "ang": [],
            "actions": [],
            "raw_actions": [],
            "action_low": low,
            "action_high": high,
            "joint_names": joint_names,
            "foot_z": [],
            "foot_vel_xy_norm": [],
            "foot_contact": [],
            "foot_force_z": [],
            "step_dt": base_env.unwrapped.step_dt,
            "fell": False,
            "timeout": False,
        }

        for _ in range(scenario.steps):
            _set_command(base_env, command_term, scenario.command)
            obs = _flat_obs(wrapped_env, base_env)

            raw_action = _predict_raw_action(model, obs)
            action, _ = model.predict(obs, deterministic=True)
            samples["raw_actions"].append(raw_action)
            samples["actions"].append(np.asarray(action, dtype=np.float64).reshape(-1))

            obs, _, terminated, truncated, _ = wrapped_env.step(action)
            lin_vel, ang_vel = _local_pelvis_velocity(base_env)
            foot_diag = _foot_diagnostics(base_env)
            samples["lin"].append(lin_vel)
            samples["ang"].append(ang_vel)
            samples["foot_z"].append(foot_diag["foot_z"])
            samples["foot_vel_xy_norm"].append(foot_diag["foot_vel_xy_norm"])
            samples["foot_contact"].append(foot_diag["foot_contact"])
            samples["foot_force_z"].append(foot_diag["foot_force_z"])

            if terminated or truncated:
                samples["fell"] = bool(terminated)
                samples["timeout"] = bool(truncated)
                break

        samples["end"] = _pelvis_position(base_env)
        results.append(_scenario_stats(scenario.name, scenario.command, samples, warmup))

        if terminated or truncated:
            break

    return results


def _score_scenario(row: dict) -> float:
    name = row["name"]
    score = 0.0
    score += 0.01 * row["steps"]

    if name == "zero":
        score -= 20.0 * abs(row["mean_vx"])
        score -= 20.0 * abs(row["mean_vy"])
        score -= 40.0 * abs(row["mean_wz"])
    else:
        score -= 12.0 * row["mae_vx"]
        score -= 12.0 * row["mae_vy"]
        score -= 20.0 * row["mae_wz"]

        if name.startswith("fwd") or name.startswith("bwd"):
            score += 6.0 * np.sign(row["cmd_vx"]) * row["mean_vx"]
        elif name.startswith("lat"):
            score += 6.0 * np.sign(row["cmd_vy"]) * row["mean_vy"]
        elif name.startswith("yaw"):
            score += 8.0 * np.sign(row["cmd_wz"]) * row["mean_wz"]

    if row["fell"]:
        score -= 20.0
    return float(score)


def _print_row(seed: int, row: dict) -> None:
    print(
        f"seed={seed} "
        f"{row['name']:<8s} "
        f"cmd=({row['cmd_vx']:+.2f},{row['cmd_vy']:+.2f},{row['cmd_wz']:+.2f}) "
        f"mean=({row['mean_vx']:+.3f},{row['mean_vy']:+.3f},{row['mean_wz']:+.3f}) "
        f"mae=({row['mae_vx']:.3f},{row['mae_vy']:.3f},{row['mae_wz']:.3f}) "
        f"disp=({row['disp_x']:+.2f},{row['disp_y']:+.2f}) "
        f"yaw_int={row['yaw_int']:+.2f} "
        f"near_limit={100.0 * row['near_limit_frac']:.1f}% "
        f"fz=({row['left_force_z_mean']:.1f}/{row['right_force_z_mean']:.1f}|"
        f"{row['left_force_z_max']:.1f}/{row['right_force_z_max']:.1f}) "
        f"slip={row['stance_slip_mean']:.3f}/{row['stance_slip_max']:.3f} "
        f"fell={row['fell']}"
    )


def _print_summary(label: str, rows: list[dict], scenarios: list[Scenario]) -> None:
    print(f"\nSUMMARY {label}")
    total_score = float(np.sum([_score_scenario(row) for row in rows]))
    print(f"score={total_score:.3f}")

    for scenario in scenarios:
        matching = [row for row in rows if row["name"] == scenario.name]
        if not matching:
            continue
        print(
            f"{scenario.name:<8s} "
            f"median_mean=({np.median([r['mean_vx'] for r in matching]):+.3f},"
            f"{np.median([r['mean_vy'] for r in matching]):+.3f},"
            f"{np.median([r['mean_wz'] for r in matching]):+.3f}) "
            f"median_mae=({np.median([r['mae_vx'] for r in matching]):.3f},"
            f"{np.median([r['mae_vy'] for r in matching]):.3f},"
            f"{np.median([r['mae_wz'] for r in matching]):.3f}) "
            f"median_yaw_int={np.median([r['yaw_int'] for r in matching]):+.2f} "
            f"median_lr_delta=("
            f"duty {np.median([r['contact_duty_delta'] for r in matching]):+.2f}, "
            f"force_z {np.median([r['force_z_mean_delta'] for r in matching]):+.1f}, "
            f"slip {np.median([r['stance_slip_delta'] for r in matching]):+.3f}, "
            f"leg_abs {np.median([r['leg_action_abs_delta'] for r in matching]):+.3f}) "
            f"median_fz={np.median([r['left_force_z_mean'] for r in matching]):.1f}/"
            f"{np.median([r['right_force_z_mean'] for r in matching]):.1f}|"
            f"{np.median([r['left_force_z_max'] for r in matching]):.1f}/"
            f"{np.median([r['right_force_z_max'] for r in matching]):.1f} "
            f"median_slip={np.median([r['stance_slip_mean'] for r in matching]):.3f}/"
            f"{np.median([r['stance_slip_max'] for r in matching]):.3f} "
            f"falls={sum(bool(r['fell']) for r in matching)}/{len(matching)}"
        )


def _run_score(env_cfg, agent_cfg, args_cli) -> None:
    env_cfg.sim.headless = not args_cli.render
    env_cfg.sim.render_mode = "human" if args_cli.render else None
    env_cfg.sim.enable_graphics = bool(args_cli.render)

    command_term_cfg = getattr(env_cfg.commands, args_cli.command_term, None)
    if command_term_cfg is not None and hasattr(command_term_cfg, "curriculum"):
        command_term_cfg.curriculum = False

    agx_args = list(args_cli.agx_args[1:]) if args_cli.agx_args else []
    base_env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode=env_cfg.sim.render_mode,
        agx_args=agx_args,
    )
    wrapped_env = EpisodeStatsWrapper(base_env)

    print(f"Task: {args_cli.task}")
    print(f"Action space: [{base_env.action_space.low.min():.3f}, {base_env.action_space.high.max():.3f}]")
    print(f"Seeds: {args_cli.seeds}")
    print(f"Warmup ignored per command: {args_cli.warmup} steps")
    print(f"Scenario set: {args_cli.scenario_set}")

    try:
        scenarios = SCENARIO_SETS[args_cli.scenario_set]
        for checkpoint in args_cli.checkpoint:
            checkpoint_path, label = _checkpoint_path(agent_cfg, args_cli.load_run, checkpoint)
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Model file not found: {checkpoint_path}")

            print(f"\n=== {label}: {checkpoint_path} ===")
            model = PPO.load(checkpoint_path, device=args_cli.device)

            if args_cli.pipeline_check:
                _pipeline_check(
                    base_env=base_env,
                    wrapped_env=wrapped_env,
                    model=model,
                    seed=args_cli.seeds[0],
                    command_term=args_cli.command_term,
                    command_xyz=tuple(args_cli.pipeline_command),
                    steps=args_cli.pipeline_steps,
                )
                continue

            all_rows = []
            for seed in args_cli.seeds:
                if args_cli.reset_per_scenario:
                    rows = []
                    for scenario in scenarios:
                        rows.extend(
                            run_episode(
                                base_env=base_env,
                                wrapped_env=wrapped_env,
                                model=model,
                                seed=seed,
                                command_term=args_cli.command_term,
                                warmup=args_cli.warmup,
                                scenarios=[scenario],
                            )
                        )
                else:
                    rows = run_episode(
                        base_env=base_env,
                        wrapped_env=wrapped_env,
                        model=model,
                        seed=seed,
                        command_term=args_cli.command_term,
                        warmup=args_cli.warmup,
                        scenarios=scenarios,
                    )
                all_rows.extend(rows)
                for row in rows:
                    _print_row(seed, row)

            _print_summary(label, all_rows, scenarios)
    finally:
        wrapped_env.close()


def main(args_namespace: argparse.Namespace) -> None:
    original_argv = sys.argv.copy()
    sys.argv = [sys.argv[0]] + build_hydra_argv(args_namespace)
    try:
        @hydra_task_config(args_namespace.task, "sb3_cfg_entry_point")
        def _score(env_cfg, agent_cfg):
            _run_score(env_cfg, agent_cfg, args_namespace)

        _score()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main(configure_parser().parse_args())
