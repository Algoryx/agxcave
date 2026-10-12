"""Managed terms and the bounded reset-event grasp preparation."""

from __future__ import annotations

from time import perf_counter
from typing import cast

import numpy as np
import torch

from agxcave.agxenvs.assets.rigid_body import BoxRigidBody
from agxcave.agxenvs.assets.grippers.schunk_EGU_60.stable_grip import StableGripGripper
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from .sensing import GripSensor


class InvisibleSupport(BoxRigidBody):
    def _create_visual(self):
        pass


@configclass
class GraspPreparationCfg(ConfigBase):
    target_force: float = 2.0
    approach_speed: float = 0.005
    closing_speed: float = 0.001
    settling_seconds: float = 0.01
    airborne_seconds: float = 0.01
    phase_timeout: float = 15.0
    stable_speed: float = 0.005
    force_gain: float = 1e-3
    actuator_force_limit_factor: float = 2.2
    """Preparation actuator cap / per-finger target; the coupled jaws need about 2."""

    def __post_init__(self):
        if (
            min(
                self.target_force,
                self.approach_speed,
                self.closing_speed,
                self.settling_seconds,
                self.airborne_seconds,
                self.phase_timeout,
                self.stable_speed,
                self.force_gain,
                self.actuator_force_limit_factor,
            )
            <= 0
        ):
            raise ValueError("Grasp preparation parameters must be positive.")


def gripper(env) -> StableGripGripper:
    return cast(StableGripGripper, env.scene.assets["gripper"])


def sensor(env) -> GripSensor:
    return cast(GripSensor, env.scene.sensors["grip_sensor"])


def policy_observation(env):
    """41 values: planar/angular slip, wrenches, aperture, velocities, action and lookahead."""
    asset, measurement = gripper(env), sensor(env).data
    values = np.concatenate(
        [
            measurement["slip"].ravel(),
            measurement["angular_slip"].ravel(),
            measurement["wrench"].ravel(),
            [measurement["aperture"]],
            measurement["finger_velocity"],
            [asset.executed_velocity],
            asset.acceleration_reference().ravel(),
        ]
    )
    return torch.as_tensor(values, dtype=torch.float32, device=env.device).unsqueeze(0)


def set_velocity_action(env, closing_velocity):
    command = float(np.clip(closing_velocity / gripper(env).cfg.jaw_velocity_limit, -1.0, 1.0))
    env.action_manager.process_action(torch.tensor([command], device=env.device))


def prepare_grasp(env):
    """Reset event; physics-rate action-manager control without episode accounting."""
    asset, sensing = gripper(env), sensor(env)
    cfg = env.cfg.preparation
    started = perf_counter()
    effort_limits = asset.joint_interface.joint_effort_limits(("finger_joint_1",))
    preparation_force_limit = min(asset.cfg.actuator_force_limit, cfg.actuator_force_limit_factor * cfg.target_force)
    sensing.gripper = asset
    sensing.recording = env.cfg.record_diagnostics
    support = env.scene.assets["support"]
    cube = env.scene.assets["cube"]
    support_geometry = support.body.getGeometries()[0]
    support_geometry.setEnableCollisions(True)
    for body in asset.assembly.getRigidBodies():
        for geometry in body.getGeometries():
            env.sim.getSpace().setEnableCollisions(support_geometry, geometry, False)
    asset.sample_motion()
    preparation_log = {
        "success": False,
        "phase": "close",
        "phase_seconds": {},
        "actuator_force_limit_N": preparation_force_limit,
        "control_frequency_hz": 1.0 / env.physics_dt,
    }
    env.extras["grasp_preparation"] = preparation_log
    physics_steps = 0
    peak_force = np.zeros(2)

    def advance(closing_velocity):
        nonlocal physics_steps
        set_velocity_action(env, closing_velocity)
        env.action_manager.apply_action()
        physics_steps += 1
        render = (
            env.cfg.scene.reset_relaxation.render_relaxation
            and env.cfg.sim.render_interval > 0
            and physics_steps % env.cfg.sim.render_interval == 0
        )
        env._sim_ctx.step(render=render)
        sample = sensing.data
        np.maximum(peak_force, sample["normal_force"], out=peak_force)
        if np.max(sample["normal_force"]) > asset.cfg.actuator_force_limit:
            raise RuntimeError(f"Grasp preparation excessive force in {sensing.phase}: {sample['normal_force']}")
        return sample

    def phase(name, duration, done, command):
        sensing.phase = name
        preparation_log["phase"] = name
        start = float(env.sim.getTimeStamp())
        stable_seconds = 0.0
        while env.sim.getTimeStamp() - start < cfg.phase_timeout:
            sample = advance(command(sensing.data))
            stable_seconds = stable_seconds + env.physics_dt if done(sample) else 0.0
            if stable_seconds >= duration:
                preparation_log["phase_seconds"][name] = float(env.sim.getTimeStamp() - start)
                return
        raise RuntimeError(f"Grasp preparation timed out during {name}; forces={sensing.data['normal_force']}")

    contact_acquired = False

    def closing_command(sample):
        nonlocal contact_acquired
        contact_acquired = contact_acquired or np.max(sample["normal_force"]) > 0.1
        if np.all(sample["contact_valid"]) and np.all(
            (sample["normal_force"] >= cfg.target_force) & (sample["normal_force"] <= 1.25 * cfg.target_force)
        ):
            return 0.0
        # Brake before the next step could close the remaining tip-plane gap.
        # This avoids hitting the hard contact at the free-space approach speed.
        remaining_gap = sample["aperture"] - env.cfg.scene.cube.size[1]
        if not contact_acquired and remaining_gap > 2 * cfg.approach_speed * env.physics_dt:
            return cfg.approach_speed
        return np.clip(
            cfg.force_gain * (cfg.target_force - np.mean(sample["normal_force"])),
            -cfg.closing_speed,
            cfg.closing_speed,
        )

    try:
        asset.joint_interface.set_joint_effort_limits(
            {"finger_joint_1": (-preparation_force_limit, preparation_force_limit)}
        )
        phase(
            "close",
            cfg.settling_seconds,
            lambda s: bool(
                np.all(s["contact_valid"]) and np.allclose(s["normal_force"], cfg.target_force, rtol=0.1, atol=1e-6)
            ),
            closing_command,
        )

        def stable(s):
            return bool(
                np.all(s["contact_valid"])
                and cube.body.getVelocity().length() < cfg.stable_speed
                and np.min(s["normal_force"]) > env.cfg.static_hold_force
            )

        phase("settle", cfg.settling_seconds, stable, lambda s: 0.0)
        support_geometry.setEnableCollisions(False)
        phase("airborne", cfg.airborne_seconds, stable, lambda s: 0.0)
    except Exception as error:
        preparation_log["error"] = str(error)
        set_velocity_action(env, 0.0)
        env.action_manager.apply_action()
        raise
    finally:
        asset.refresh_velocity_hold()
        asset.joint_interface.set_joint_effort_limits(effort_limits)
        preparation_log.update(
            physics_steps=physics_steps,
            simulated_seconds=physics_steps * env.physics_dt,
            wall_seconds=perf_counter() - started,
            peak_normal_force_per_finger_N=peak_force.tolist(),
        )
    env.action_manager.reset()
    set_velocity_action(env, 0.0)
    env.action_manager.apply_action()
    sensing.begin_episode()
    asset.motion_ready = True
    preparation_log.update(success=True, phase="ready")


def _reward_tensor(env, value):
    return torch.tensor(value, dtype=torch.float32, device=env.device)


def retained(env):
    return _reward_tensor(env, not bool(dropped(env)))


def displacement_cost(env):
    return _reward_tensor(env, np.linalg.norm(sensor(env).data["displacement"]) / env.cfg.drop_displacement)


def slip_cost(env):
    return _reward_tensor(env, np.mean(np.linalg.norm(sensor(env).data["slip"], axis=1)) / 0.001)


def normal_force_cost(env):
    return _reward_tensor(env, np.mean(sensor(env).data["normal_force"]) / env.cfg.static_hold_force)


def excessive_force_cost(env):
    force = max(np.max(sensor(env).peak_force), np.max(sensor(env).data["normal_force"]))
    return _reward_tensor(env, float(excessive_force(env)) + float(max(0.0, force / env.cfg.excessive_force - 1.0)))


def dropped(env):
    return torch.tensor(
        bool(
            sensor(env).maximum_displacement > env.cfg.drop_displacement
            or np.linalg.norm(sensor(env).data["displacement"]) > env.cfg.drop_displacement
        ),
        dtype=torch.bool,
        device=env.device,
    )


def excessive_force(env):
    return torch.tensor(
        bool(
            np.max(sensor(env).peak_force) > env.cfg.excessive_force
            or np.max(sensor(env).data["normal_force"]) > env.cfg.excessive_force
        ),
        dtype=torch.bool,
        device=env.device,
    )


def time_out(env):
    return torch.tensor(env.step_count * env.step_dt >= env.cfg.episode_seconds, dtype=torch.bool, device=env.device)
