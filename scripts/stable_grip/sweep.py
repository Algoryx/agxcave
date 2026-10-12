"""Sequential numerical/force/motion sweeps with shared seeds and trajectory demands."""

import argparse
import csv
import itertools
import json
from typing import Any, Callable
from datetime import datetime
from pathlib import Path

from agxcave.agxtasks.manipulation.stable_grip.experiments import run_experiment
from scripts.stable_grip.run import add_environment_arguments, config_from_arguments


def comma_list(value, cast: Callable[[str], Any] = str):
    return [cast(part.strip()) for part in value.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument("--motions", default="static,vertical,lateral,combined")
    parser.add_argument("--frequencies", default="0.5,1,2")
    parser.add_argument("--accelerations", default="1,2,4")
    parser.add_argument("--timesteps", default="0.002")
    parser.add_argument("--models", default="box,cone")
    parser.add_argument("--solves", default="direct,iterative,split")
    parser.add_argument("--iteration-counts", default="20,40,80")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--force-targets", help="Override computed five-target sweep, per-finger N.")
    parser.add_argument("--limit", type=int, help="Only run the first N cases.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Write case definitions without starting AGX simulations."
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/stable_grip") / datetime.now().strftime("sweep-%Y%m%d-%H%M%S-%f")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base_cfg = config_from_arguments(args)
    forces = comma_list(args.force_targets, float) if args.force_targets else base_cfg.force_targets()
    cases = []
    for motion, dt, model, solve, seed, force in itertools.product(
        comma_list(args.motions),
        comma_list(args.timesteps, float),
        comma_list(args.models),
        comma_list(args.solves),
        comma_list(args.seeds, int),
        forces,
    ):
        frequencies = [args.frequency] if motion == "static" else comma_list(args.frequencies, float)
        accelerations = [args.acceleration] if motion == "static" else comma_list(args.accelerations, float)
        counts = [None] if solve == "direct" and not args.force_iterative else comma_list(args.iteration_counts, int)
        for frequency, acceleration, iterations in itertools.product(frequencies, accelerations, counts):
            cases.append(
                dict(
                    motion=motion,
                    dt=dt,
                    model=model,
                    solve=solve,
                    seed=seed,
                    force=force,
                    frequency=frequency,
                    acceleration=acceleration,
                    iterations=iterations,
                )
            )
    if args.limit is not None:
        if args.limit < 1:
            parser.error("limit must be positive")
        cases = cases[: args.limit]
    (args.output / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"{len(cases)} cases in {args.output}", flush=True)
    if args.dry_run:
        return
    columns = ["case", *cases[0].keys(), "status", "preparation_success", "retained", "error"]
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index, case in enumerate(cases):
            case_args = argparse.Namespace(**{**vars(args), **{k: v for k, v in case.items() if k != "force"}})
            case_output = args.output / f"case-{index:05d}"
            try:
                cfg = config_from_arguments(case_args)
                result = run_experiment(
                    cfg,
                    case_output,
                    case["force"],
                    controller=args.controller,
                    force_gain=args.force_gain,
                    deadband=args.deadband,
                )
            except ValueError as error:
                case_output.mkdir(parents=True, exist_ok=True)
                result = {
                    "status": "invalid_configuration",
                    "preparation_success": False,
                    "retained": False,
                    "error": str(error),
                }
                (case_output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
            writer.writerow(
                {"case": str(case_output), **case, **{key: result.get(key) for key in columns if key in result}}
            )
            stream.flush()
            print(f"{index + 1}/{len(cases)} {result['status']}: {case_output}", flush=True)


if __name__ == "__main__":
    main()
