"""Run a scripted stable-grip experiment through the managed RL environment."""

import argparse
from datetime import datetime
from pathlib import Path

from agxcave.agxtasks.manipulation.stable_grip.env_cfg import StableGripEnvCfg, configure_physics
from agxcave.agxtasks.manipulation.stable_grip.experiments import run_experiment


def add_environment_arguments(parser):
    parser.add_argument("--motion", choices=("static", "vertical", "lateral", "combined"), default="static")
    parser.add_argument("--frequency", type=float, default=1.0)
    parser.add_argument("--acceleration", type=float, default=2.0)
    parser.add_argument("--phase", type=float, help="Fixed phase in radians; default samples a phase from the seed.")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--model", choices=("box", "cone"), default="box")
    parser.add_argument("--solve", choices=("direct", "iterative", "split"), default="direct")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--force-iterative", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--friction", type=float, default=1.0)
    parser.add_argument("--density", type=float, default=1000.0)
    parser.add_argument("--cube-size", type=float, default=0.04)
    parser.add_argument("--youngs-modulus", type=float, default=3.5e9)
    parser.add_argument("--controller", choices=("feedback", "zero"), default="feedback")
    parser.add_argument("--force-gain", type=float, default=1e-5)
    parser.add_argument("--deadband", type=float, default=0.01)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--render-preparation",
        action="store_true",
        help="Also draw reset preparation (slower resets); implies --render.",
    )


def config_from_arguments(args):
    cfg = StableGripEnvCfg()
    if args.dt <= 0 or abs(0.01 / args.dt - round(0.01 / args.dt)) > 1e-8:
        raise ValueError("dt must be a positive integer subdivision of 0.01 s.")
    if min(args.density, args.cube_size, args.youngs_modulus, args.friction) <= 0:
        raise ValueError("Density, cube size, Young's modulus, and friction must be positive.")
    cfg.sim.dt, cfg.decimation = args.dt, round(0.01 / args.dt)
    cfg.seed, cfg.episode_seconds = args.seed, args.duration
    cfg.scene.gripper.motion.mode = args.motion
    cfg.scene.gripper.motion.frequency_range = (args.frequency, args.frequency)
    cfg.scene.gripper.motion.acceleration_range = (args.acceleration, args.acceleration)
    cfg.scene.gripper.motion.phase = args.phase
    cfg.scene.cube.size = (args.cube_size,) * 3
    cfg.scene.cube.density = args.density
    cfg.drop_displacement = args.cube_size
    cube_x, cube_y, cube_z = cfg.scene.cube.init_state.pos
    cfg.scene.support.init_state.pos = (cube_x, cube_y, cube_z - args.cube_size / 2 - 0.005)
    cfg.scene.finger_cube_contact.parameters.friction_coefficient = args.friction
    cfg.scene.finger_cube_contact.parameters.youngs_modulus = args.youngs_modulus
    cfg.scene.cube_support_contact.parameters.youngs_modulus = args.youngs_modulus
    configure_physics(cfg, args.model, args.solve, args.iterations, args.force_iterative)
    if args.render or args.render_preparation:
        cfg.sim.headless, cfg.sim.render_interval = False, cfg.decimation
        cfg.scene.reset_relaxation.render_relaxation = args.render_preparation
    cfg.validate()
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument("--force-target", type=float, help="Normal force per finger in N; default is 1.1 mg/(2 mu).")
    parser.add_argument("--force-ramp-end", type=float)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/stable_grip") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    args = parser.parse_args()
    cfg = config_from_arguments(args)
    result = run_experiment(
        cfg,
        args.output,
        args.force_target if args.force_target is not None else cfg.force_targets()[0],
        controller=args.controller,
        force_gain=args.force_gain,
        deadband=args.deadband,
        force_ramp_end=args.force_ramp_end,
    )
    print(f"{result['status']}: {args.output}")
    if "error" in result:
        raise SystemExit(result["error"])


if __name__ == "__main__":
    main()
