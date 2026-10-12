"""Scripted agents and reproducible experiment recording using the managed task."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import cast

import agx
import numpy as np
import torch
import yaml

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets.grippers.schunk_EGU_60.stable_grip import ASSET_DIR

from .env_cfg import StableGripEnvCfg
from . import mdp


class ForceVelocityController:
    """Force feedback in N -> closing velocity in m/s -> normalized policy action."""

    def __init__(self, jaw_limit=0.01, velocity_limit=0.001, gain=1e-5, deadband=0.01):
        if min(jaw_limit, velocity_limit, gain) <= 0 or deadband < 0:
            raise ValueError("Controller limits/gain must be positive and deadband non-negative.")
        self.jaw_limit = jaw_limit
        self.velocity_limit = min(velocity_limit, jaw_limit)
        self.gain = gain
        self.deadband = deadband

    def action(self, measured_force, target):
        error = target - float(np.mean(measured_force))
        velocity = (
            0.0
            if abs(error) <= self.deadband
            else np.clip(error * self.gain, -self.velocity_limit, self.velocity_limit)
        )
        return np.array([velocity / self.jaw_limit], dtype=np.float32)


def summarize(records, retained, cfg):
    episode = [row for row in records if row["phase"] == "episode"]
    transition = [row for row in records if row["phase"] == "force_transition"]
    result = {
        "retained": bool(retained),
        "physics_samples": len(episode),
        "recovery_times_s": [],
        "unrecovered_slip_events": 0,
    }
    if not episode:
        result["force_mean_per_finger_N"] = None
        result["force_peak_per_finger_N"] = None
        result["maximum_displacement_m"] = max((np.linalg.norm(r["displacement"]) for r in transition), default=0.0)
        return result
    forces = np.array([r["normal_force"] for r in episode])
    speeds = np.linalg.norm(np.array([r["slip"] for r in episode]), axis=2)
    result.update(
        force_mean_per_finger_N=forces.mean(axis=0).tolist(),
        force_peak_per_finger_N=forces.max(axis=0).tolist(),
        transition_force_peak_per_finger_N=(
            np.max(np.array([r["normal_force"] for r in transition]), axis=0).tolist() if transition else None
        ),
        accumulated_slip_per_finger_m=(speeds.sum(axis=0) * cfg.sim.dt).tolist(),
        signed_slip_integral_per_finger_m=(np.array([r["slip"] for r in episode]).sum(axis=0) * cfg.sim.dt).tolist(),
        maximum_displacement_m=float(max(np.linalg.norm(r["displacement"]) for r in episode + transition)),
        maximum_penetration_per_finger_m=np.max(np.array([r["penetration"] for r in episode]), axis=0).tolist(),
        simulated_episode_seconds=len(episode) * cfg.sim.dt,
    )
    event_start, stable_seconds = None, 0.0
    for row, speed in zip(episode, speeds):
        slipping = bool(np.max(speed) >= 0.001 or not all(row["contact_valid"]))
        if slipping:
            if event_start is None:
                event_start = row["time"]
            stable_seconds = 0.0
        elif event_start is not None:
            stable_seconds += cfg.sim.dt
            if stable_seconds >= 0.1:
                result["recovery_times_s"].append(float(row["time"] - 0.1 - event_start))
                event_start = None
    result["unrecovered_slip_events"] = int(event_start is not None)
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")


def run_experiment(
    cfg: StableGripEnvCfg,
    output: Path,
    target_force: float,
    *,
    controller="feedback",
    force_gain=1e-5,
    deadband=0.01,
    transition_seconds=1.0,
    force_ramp_end: float | None = None,
):
    if target_force <= 0 or transition_seconds <= 0 or (force_ramp_end is not None and force_ramp_end <= 0):
        raise ValueError("Force targets and transition duration must be positive.")
    if controller not in ("feedback", "zero"):
        raise ValueError("Controller must be feedback or zero.")
    cfg = cfg.copy()
    output.mkdir(parents=True, exist_ok=False)
    cfg.record_diagnostics = True
    measured_duration = cfg.episode_seconds
    transition_timeout = max(15.0, transition_seconds + 1.0)
    cfg.episode_seconds += transition_timeout
    cfg.validate()
    serialized = json.loads(json.dumps(cfg.to_dict(), default=str))
    (output / "env.yaml").write_text(yaml.safe_dump(serialized, sort_keys=False))
    geometry = ASSET_DIR / "fingers.openplx"
    metadata = {
        "seed": cfg.seed,
        "agx_version": agx.agxGetVersion(),
        "agxcave_version": version("agxcave"),
        "numpy_version": np.__version__,
        "torch_version": version("torch"),
        "geometry_sha256": hashlib.sha256(geometry.read_bytes()).hexdigest(),
        "geometry": {
            "source": "fingers.openplx",
            "finger_traits": ["WaraFinger1Body", "WaraFinger2Body"],
            "collision_boxes_per_finger": 2,
            "task_model_sha256": hashlib.sha256((ASSET_DIR / "stable_grip.openplx").read_bytes()).hexdigest(),
        },
        "static_hold_force_per_finger_N": cfg.static_hold_force,
        "force_targets_per_finger_N": cfg.force_targets(),
        "target_force_per_finger_N": target_force,
        "controller": controller,
        "force_gain_m_s_N": force_gain,
        "deadband_N": deadband,
        "transition_seconds": transition_seconds,
        "force_ramp_end_N": force_ramp_end,
        "transition_timeout_seconds": transition_timeout,
        "measured_duration_seconds": measured_duration,
    }
    env, sensing = None, None
    started = perf_counter()
    observations, actions, targets, times, rewards, executed = [], [], [], [], [], []
    result = {"status": "initializing", "preparation_success": False, "retained": False}
    try:
        env = ManagerBasedEnv(cfg)
        sensing = mdp.sensor(env)
        asset = mdp.gripper(env)
        cm = env.scene.contact_materials["finger_cube_contact"].cm
        if cm is None:
            raise RuntimeError("Finger contact material was not initialized.")
        model = cm.getFrictionModel()
        solver = env.sim.getDynamicsSystem().getSolver()
        metadata["effective_physics"] = {
            "dt": env.sim.getTimeStep(),
            "control_dt": env.step_dt,
            "solve_type": int(model.getSolveType()),
            "friction_model": "cone" if model.asIterativeProjectedConeFriction() is not None else "box",
            "global_force_iterative": solver.isForceIterative(),
            "resting_iterations": solver.getNumRestingIterations(),
            "impact_iterations": solver.getNumImpactIterations(),
            "dry_friction_iterations": solver.getNumDryFrictionIterations(),
            "friction_coefficient": cm.getFrictionCoefficient(),
            "youngs_modulus_Pa": cm.getYoungsModulus(),
            "restitution": cm.getRestitution(),
            "cube_mass_kg": sensing.cube.getMassProperties().getMass(),
            "actuator_force_limits_N": asset.joint_interface.joint_effort_limits(("finger_joint_1",)),
        }
        cone = model.asIterativeProjectedConeFriction()
        metadata["effective_physics"]["direct_exact_cone_projection"] = (
            cone.getEnableDirectExactConeProjection() if cone is not None else None
        )
        obs, _ = env.reset()
        metadata["trajectory"] = asset.trajectory.metadata()
        metadata["preparation"] = env.extras["grasp_preparation"]
        result["preparation_success"] = True
        observations.append(cast(torch.Tensor, obs["policy"]).cpu().numpy().ravel())
        times.append(0.0)
        agent = ForceVelocityController(asset.cfg.jaw_velocity_limit, gain=force_gain, deadband=deadband)
        asset.motion_ready = False
        sensing.phase = "force_transition"
        termination, truncation = False, False
        initial_force = float(np.mean(sensing.data["normal_force"]))
        motion_origin = None
        target_stable_seconds = 0.0
        info = {}
        while not (termination or truncation):
            t = env.step_count * env.step_dt
            if t < transition_seconds:
                u = min((t + env.step_dt) / transition_seconds, 1.0)
                ramp = u * u * (3 - 2 * u)
                target = initial_force + (target_force - initial_force) * ramp
            else:
                if motion_origin is None:
                    at_target = abs(np.mean(sensing.data["normal_force"]) - target_force) <= max(
                        2 * deadband, 0.05 * target_force
                    ) and np.all(sensing.data["contact_valid"])
                    target_stable_seconds = target_stable_seconds + env.step_dt if at_target else 0.0
                    if target_stable_seconds >= 0.1:
                        asset.motion_ready = True
                        motion_origin = t
                        metadata["force_transition_actual_seconds"] = t
                    elif t >= transition_timeout:
                        raise RuntimeError("Force target was not reached within the transition timeout.")
                target = target_force
                if force_ramp_end is not None and motion_origin is not None:
                    u = min((t - motion_origin) / measured_duration, 1.0)
                    target += (force_ramp_end - target_force) * u * u * (3 - 2 * u)
            action = agent.action(sensing.data["normal_force"], target)
            if controller == "zero" and motion_origin is not None:
                action[:] = 0
            obs, reward, termination, truncation, info = env.step(action)
            observations.append(cast(dict[str, torch.Tensor], obs)["policy"].cpu().numpy().ravel())
            times.append(env.step_count * env.step_dt)
            actions.append(action.copy())
            executed.append(asset.executed_velocity)
            targets.append(target)
            rewards.append(reward)
            if motion_origin is not None and env.step_count * env.step_dt - motion_origin >= measured_duration - 1e-9:
                truncation = True  # scripted measurement horizon; no extra physics step
        result.update(summarize(sensing.records, truncation and not termination, cfg))
        result["status"] = "completed" if truncation and not termination else "terminated"
        result["measurement_horizon_reached"] = bool(truncation and not termination)
        result["termination"] = {
            name: value for name, value in info["extras"].items() if name.startswith("Episode_Termination/")
        }
    except Exception as error:
        result.update(
            status="runtime_failed" if result["preparation_success"] else "preparation_failed",
            error=f"{type(error).__name__}: {error}",
        )
        if isinstance(error, ValueError):
            result["status"] = "invalid_configuration"
        if env is not None:
            metadata["preparation"] = env.extras.get("grasp_preparation", {})
            if metadata["preparation"]:
                metadata["trajectory"] = mdp.gripper(env).trajectory.metadata()
    finally:
        wall_seconds = perf_counter() - started
        result["wall_seconds"] = wall_seconds
        result["episode_steps"] = len(actions)
        result["simulation_seconds_per_wall_second"] = len(actions) * cfg.sim.dt * cfg.decimation / wall_seconds
        result["physics_steps_per_wall_second"] = len(sensing.records) / wall_seconds if sensing is not None else 0.0
        if sensing is not None:
            for filename, phases in (("physics.jsonl", {"episode"}), ("transition.jsonl", {"force_transition"})):
                with (output / filename).open("w") as stream:
                    for row in sensing.records:
                        if row["phase"] in phases:
                            stream.write(json.dumps(row) + "\n")
            with (output / "preparation.jsonl").open("w") as stream:
                for row in sensing.records:
                    if row["phase"] not in ("episode", "force_transition"):
                        stream.write(json.dumps(row) + "\n")
        np.savez_compressed(
            output / "policy.npz",
            observations=np.array(observations),
            actions=np.array(actions),
            times=np.array(times),
            executed_velocity=np.array(executed),
            force_target=np.array(targets),
            rewards=np.array(rewards),
        )
        write_json(output / "metadata.json", metadata)
        write_json(output / "summary.json", result)
        if env is not None:
            env.close()
    return result
