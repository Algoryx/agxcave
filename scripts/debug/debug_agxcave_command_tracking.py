"""Lightweight fixed-command policy diagnostic for AGXCave humanoid runs.

This intentionally avoids TensorBoard and framework logging changes. It runs a
trained SB3 policy against a few fixed velocity commands and prints the measured
pelvis velocity plus action saturation statistics.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import agx
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper
from agxcave.cli.hydra_cli_utils import add_hydra_args, build_hydra_argv
from agxcave.cli.play_cli import _agent_cfg_value


@dataclass(frozen=True)
class Scenario:
    name: str
    command: tuple[float, float, float]


SCENARIOS = [
    Scenario("zero", (0.0, 0.0, 0.0)),
    Scenario("fwd_01", (0.1, 0.0, 0.0)),
    Scenario("fwd_03", (0.3, 0.0, 0.0)),
    Scenario("fwd_05", (0.5, 0.0, 0.0)),
    Scenario("yaw_02", (0.0, 0.0, 0.2)),
]


def configure_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run fixed-command diagnostics for an AGXCave SB3 humanoid policy."
    )
    parser.add_argument("--task", type=str, required=True, help="Name of the AGXCave task.")
    parser.add_argument("--load_run", type=str, required=True, help="Run timestamp folder to load.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="final",
        help="Checkpoint step number, or 'final' for final_model.zip.",
    )
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--command_term", type=str, default="base_velocity")
    parser.add_argument("--steps", type=int, default=300, help="Policy steps per fixed command.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds to evaluate.")
    parser.add_argument("--render", action="store_true", help="Enable graphics while debugging.")
    add_hydra_args(parser)
    parser.add_argument(
        "agx_args",
        nargs=argparse.REMAINDER,
        help="Additional AGX arguments (use '--' to separate).",
    )
    return parser


def _model_paths(agent_cfg, load_run: str, checkpoint: str | None) -> tuple[str, str]:
    experiment_name = _agent_cfg_value(agent_cfg, "experiment_name", None)
    run_dir = os.path.join("logs", "sb3", experiment_name, load_run)

    if checkpoint is None or checkpoint == "final":
        checkpoint_path = os.path.join(run_dir, "final_model.zip")
        model_label = "final"
    else:
        checkpoint_path = os.path.join(run_dir, f"model_checkpoint_{checkpoint}_steps.zip")
        model_label = f"{checkpoint} steps"

    return checkpoint_path, model_label


def _local_velocities(env) -> tuple[np.ndarray, np.ndarray]:
    env = env.unwrapped
    robot = env.scene.assets["robot"]
    pelvis = robot.ref_body

    lin = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    ang = pelvis.getFrame().transformVectorToLocal(pelvis.getAngularVelocity())
    return (
        np.array([lin.x(), lin.y(), lin.z()], dtype=np.float64),
        np.array([ang.x(), ang.y(), ang.z()], dtype=np.float64),
    )


def _pelvis_position(env) -> np.ndarray:
    env = env.unwrapped
    pelvis = env.scene.assets["robot"].ref_body
    pos = pelvis.getPosition()
    return np.array([pos.x(), pos.y(), pos.z()], dtype=np.float64)


def _set_command(env, command_term: str, command_xyz: tuple[float, float, float]) -> None:
    env = env.unwrapped
    command = torch.tensor([*command_xyz, 0.0], device=env.device, dtype=torch.float32)
    env.set_command_now(command_term, command, recompute_observation=True)


def _flat_obs_from_env(wrapped_env: EpisodeStatsWrapper, base_env):
    return wrapped_env.observation(base_env.unwrapped.obs_buf)


def _predict_raw_action(model: PPO, obs) -> np.ndarray:
    """Return policy mean before SB3 clips it to the saved action space."""
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        raw_action = model.policy._predict(obs_tensor, deterministic=True)
    return raw_action.cpu().numpy().reshape(-1)


def _action_joint_names(env) -> list[str]:
    names: list[str] = []
    action_manager = env.unwrapped.action_manager
    for term_name in action_manager.active_terms:
        term = action_manager.get_term(term_name)
        term_joint_names = getattr(term, "joint_names", None)
        if term_joint_names is None:
            names.extend([f"{term_name}_{idx}" for idx in range(term.action_dim)])
        else:
            names.extend([str(name).split(".")[-1] for name in term_joint_names])
    return names


def _top_limited_joints(
    actions: list[np.ndarray],
    joint_names: list[str],
    low: np.ndarray,
    high: np.ndarray,
    top_k: int = 4,
) -> str:
    if len(actions) == 0:
        return "none"

    stacked = actions if isinstance(actions, np.ndarray) else np.vstack(actions)
    span = high - low
    tol = np.maximum(0.05 * span, 1e-6)
    near_limit = (stacked <= (low + tol)) | (stacked >= (high - tol))
    fractions = np.mean(near_limit, axis=0)

    ranked = sorted(enumerate(fractions), key=lambda item: item[1], reverse=True)
    top = [(joint_names[idx], frac) for idx, frac in ranked[:top_k] if frac > 0.0]
    if not top:
        return "none"
    return ", ".join(f"{name}:{100.0 * frac:.0f}%" for name, frac in top)


def _action_stats(
    actions: list[np.ndarray],
    raw_actions: list[np.ndarray],
    joint_names: list[str],
    low: np.ndarray,
    high: np.ndarray,
) -> dict[str, float | str]:
    if not actions:
        return {
            "abs_mean": 0.0,
            "abs_max": 0.0,
            "raw_abs_mean": 0.0,
            "raw_abs_max": 0.0,
            "raw_outside_limit_frac": 0.0,
            "clip_delta_max": 0.0,
            "near_low_frac": 0.0,
            "near_high_frac": 0.0,
            "near_limit_frac": 0.0,
            "top_limited_joints": "none",
        }

    stacked = np.vstack(actions)
    raw_stacked = np.vstack(raw_actions) if raw_actions else stacked
    span = high - low
    tol = np.maximum(0.05 * span, 1e-6)
    near_low = stacked <= (low + tol)
    near_high = stacked >= (high - tol)
    near_limit = near_low | near_high
    raw_outside_limit = (raw_stacked < low) | (raw_stacked > high)
    clip_delta = np.abs(raw_stacked - stacked)

    return {
        "abs_mean": float(np.mean(np.abs(stacked))),
        "abs_max": float(np.max(np.abs(stacked))),
        "raw_abs_mean": float(np.mean(np.abs(raw_stacked))),
        "raw_abs_max": float(np.max(np.abs(raw_stacked))),
        "raw_outside_limit_frac": float(np.mean(raw_outside_limit)),
        "clip_delta_max": float(np.max(clip_delta)),
        "near_low_frac": float(np.mean(near_low)),
        "near_high_frac": float(np.mean(near_high)),
        "near_limit_frac": float(np.mean(near_limit)),
        "top_limited_joints": _top_limited_joints(stacked, joint_names, low, high),
    }


def run_scenario(base_env, wrapped_env, model, scenario: Scenario, seed: int, steps: int, command_term: str):
    obs, _ = wrapped_env.reset(seed=seed)
    _set_command(base_env, command_term, scenario.command)
    obs = _flat_obs_from_env(wrapped_env, base_env)

    start_pos = _pelvis_position(base_env)
    lin_samples = []
    ang_samples = []
    actions = []
    raw_actions = []
    rewards = []
    terminated = False
    truncated = False

    low = np.asarray(base_env.action_space.low, dtype=np.float64).reshape(-1)
    high = np.asarray(base_env.action_space.high, dtype=np.float64).reshape(-1)
    joint_names = _action_joint_names(base_env)

    for _ in range(steps):
        _set_command(base_env, command_term, scenario.command)
        obs = _flat_obs_from_env(wrapped_env, base_env)

        raw_action = _predict_raw_action(model, obs)
        action, _ = model.predict(obs, deterministic=True)
        action_np = np.asarray(action, dtype=np.float64).reshape(-1)
        raw_actions.append(raw_action)
        actions.append(action_np)

        obs, reward, terminated, truncated, _ = wrapped_env.step(action)
        rewards.append(float(reward))

        lin_vel, ang_vel = _local_velocities(base_env)
        lin_samples.append(lin_vel)
        ang_samples.append(ang_vel)

        if terminated or truncated:
            break

    end_pos = _pelvis_position(base_env)
    lin_arr = np.vstack(lin_samples) if lin_samples else np.zeros((0, 3), dtype=np.float64)
    ang_arr = np.vstack(ang_samples) if ang_samples else np.zeros((0, 3), dtype=np.float64)
    action_summary = _action_stats(actions, raw_actions, joint_names, low, high)

    cmd = np.array(scenario.command, dtype=np.float64)
    mean_lin = np.mean(lin_arr, axis=0) if len(lin_arr) else np.zeros(3)
    mean_ang = np.mean(ang_arr, axis=0) if len(ang_arr) else np.zeros(3)

    return {
        "seed": seed,
        "scenario": scenario.name,
        "cmd_vx": cmd[0],
        "cmd_vy": cmd[1],
        "cmd_wz": cmd[2],
        "steps": len(rewards),
        "fell": bool(terminated),
        "timeout": bool(truncated),
        "reward_sum": float(np.sum(rewards)) if rewards else 0.0,
        "mean_vx": float(mean_lin[0]),
        "mean_vy": float(mean_lin[1]),
        "mean_wz": float(mean_ang[2]),
        "err_vx": float(abs(cmd[0] - mean_lin[0])),
        "err_vy": float(abs(cmd[1] - mean_lin[1])),
        "err_wz": float(abs(cmd[2] - mean_ang[2])),
        "disp_x": float(end_pos[0] - start_pos[0]),
        "disp_y": float(end_pos[1] - start_pos[1]),
        **action_summary,
    }


def _print_result(result: dict[str, float | int | bool | str]) -> None:
    print(
        f"seed={result['seed']} "
        f"{result['scenario']:<7s} "
        f"cmd=({result['cmd_vx']:+.2f},{result['cmd_vy']:+.2f},{result['cmd_wz']:+.2f}) "
        f"steps={result['steps']:>4} "
        f"mean=({result['mean_vx']:+.3f},{result['mean_vy']:+.3f},{result['mean_wz']:+.3f}) "
        f"err=({result['err_vx']:.3f},{result['err_vy']:.3f},{result['err_wz']:.3f}) "
        f"disp=({result['disp_x']:+.3f},{result['disp_y']:+.3f}) "
        f"act_abs={result['abs_mean']:.3f}/{result['abs_max']:.3f} "
        f"raw_abs={result['raw_abs_mean']:.3f}/{result['raw_abs_max']:.3f} "
        f"raw_outside={100.0 * result['raw_outside_limit_frac']:.1f}% "
        f"clip_delta_max={result['clip_delta_max']:.3f} "
        f"near_limit={100.0 * result['near_limit_frac']:.1f}% "
        f"top_limits=[{result['top_limited_joints']}] "
        f"fell={result['fell']}"
    )


def _run_debug(env_cfg, agent_cfg, args_cli) -> None:
    env_cfg.sim.headless = not args_cli.render
    env_cfg.sim.render_mode = "human" if args_cli.render else None
    env_cfg.sim.enable_graphics = bool(args_cli.render)

    command_term_cfg = getattr(env_cfg.commands, args_cli.command_term, None)
    if command_term_cfg is not None and hasattr(command_term_cfg, "curriculum"):
        command_term_cfg.curriculum = False

    checkpoint_path, model_label = _model_paths(agent_cfg, args_cli.load_run, args_cli.checkpoint)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model file not found: {checkpoint_path}")

    agx_args = list(args_cli.agx_args[1:]) if args_cli.agx_args else []
    base_env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode=env_cfg.sim.render_mode,
        agx_args=agx_args,
    )
    wrapped_env = EpisodeStatsWrapper(base_env)
    model = PPO.load(checkpoint_path, device=args_cli.device)

    print(f"Loaded {model_label} model: {checkpoint_path}")
    print(f"Action space: low={base_env.action_space.low.min():.3f}, high={base_env.action_space.high.max():.3f}")
    print(f"Steps per command: {args_cli.steps}")
    print()

    try:
        all_results = []
        for seed in args_cli.seeds:
            for scenario in SCENARIOS:
                result = run_scenario(
                    base_env=base_env,
                    wrapped_env=wrapped_env,
                    model=model,
                    scenario=scenario,
                    seed=seed,
                    steps=args_cli.steps,
                    command_term=args_cli.command_term,
                )
                all_results.append(result)
                _print_result(result)

        print("\nSummary by scenario:")
        for scenario in SCENARIOS:
            rows = [r for r in all_results if r["scenario"] == scenario.name]
            if not rows:
                continue
            print(
                f"{scenario.name:<7s} "
                f"median_vx={np.median([r['mean_vx'] for r in rows]):+.3f} "
                f"median_vy={np.median([r['mean_vy'] for r in rows]):+.3f} "
                f"median_wz={np.median([r['mean_wz'] for r in rows]):+.3f} "
                f"median_err_vx={np.median([r['err_vx'] for r in rows]):.3f} "
                f"median_action_near_limit={100.0 * np.median([r['near_limit_frac'] for r in rows]):.1f}% "
                f"median_raw_outside_limit={100.0 * np.median([r['raw_outside_limit_frac'] for r in rows]):.1f}% "
                f"median_clip_delta_max={np.median([r['clip_delta_max'] for r in rows]):.3f} "
                f"falls={sum(bool(r['fell']) for r in rows)}/{len(rows)}"
            )
    finally:
        wrapped_env.close()


def main(args_namespace: argparse.Namespace) -> None:
    original_argv = sys.argv.copy()
    sys.argv = [sys.argv[0]] + build_hydra_argv(args_namespace)
    try:
        @hydra_task_config(args_namespace.task, "sb3_cfg_entry_point")
        def _debug(env_cfg, agent_cfg):
            _run_debug(env_cfg, agent_cfg, args_namespace)

        _debug()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main(configure_parser().parse_args())
