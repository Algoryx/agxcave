"""Export experiment traces and retention/force summaries as standalone figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_run(directory):
    records = []
    for name in ("transition.jsonl", "physics.jsonl"):
        path = directory / name
        if path.exists():
            records.extend(json.loads(line) for line in path.read_text().splitlines())
    if not records:
        return
    time = np.array([r["time"] for r in records])
    force = np.array([r["normal_force"] for r in records])
    slip = np.array([r["slip"] for r in records])
    displacement = np.array([r["displacement"] for r in records])
    penetration = np.array([r["penetration"] for r in records])
    fig, axes = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    for i in range(2):
        axes[0].plot(time, force[:, i], label=f"finger {i + 1}")
        axes[1].plot(time, 1000 * slip[:, i, 0], label=f"finger {i + 1} vertical")
        axes[1].plot(time, 1000 * slip[:, i, 1], linestyle="--", label=f"finger {i + 1} lateral")
        axes[3].plot(time, 1e6 * penetration[:, i], label=f"finger {i + 1}")
    policy = np.load(directory / "policy.npz")
    if len(policy["actions"]):
        axes[0].plot(policy["times"][1:], policy["force_target"], "k--", label="target")
        axes[4].step(policy["times"][:-1], policy["executed_velocity"] * 1000, where="post")
    axes[2].plot(time, displacement * 1000, label=["x", "y", "z"])
    for ax, label in zip(
        axes,
        [
            "Normal force (N)",
            "Signed slip (mm/s)",
            "Relative displacement (mm)",
            "Penetration (µm)",
            "Closing velocity (mm/s)",
        ],
    ):
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    for ax in axes[:4]:
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time after prepared reset (s)")
    fig.suptitle(directory.name)
    fig.tight_layout()
    fig.savefig(directory / "traces.png", dpi=160)
    plt.close(fig)


def plot_sweep(directory):
    groups = {}
    for path in sorted(directory.glob("case-*/summary.json")):
        metadata_path = path.parent / "metadata.json"
        if not metadata_path.exists():
            continue
        result, metadata = json.loads(path.read_text()), json.loads(metadata_path.read_text())
        physics = metadata.get("effective_physics", {})
        trajectory = metadata.get("trajectory", {})
        key = (
            trajectory.get("mode"),
            trajectory.get("frequency_hz"),
            trajectory.get("acceleration_amplitude_m_s2"),
            physics.get("friction_model"),
            physics.get("solve_type"),
            physics.get("dt"),
            physics.get("resting_iterations"),
            physics.get("global_force_iterative"),
            metadata.get("controller"),
            metadata["target_force_per_finger_N"],
        )
        groups.setdefault(key, []).append(result)
    rows = []
    for key, results in groups.items():
        prepared = [r for r in results if r["preparation_success"]]
        successes = [r for r in prepared if r["retained"]]
        measured = [r for r in prepared if r.get("force_mean_per_finger_N") is not None]
        rows.append(
            {
                **dict(
                    zip(
                        (
                            "motion",
                            "frequency_hz",
                            "acceleration_m_s2",
                            "model",
                            "solve_type",
                            "dt",
                            "resting_iterations",
                            "force_iterative",
                            "controller",
                            "target_force_N",
                        ),
                        key,
                    )
                ),
                "attempts": len(results),
                "prepared": len(prepared),
                "preparation_success_rate": len(prepared) / len(results),
                "retention_rate_given_preparation": len(successes) / len(prepared) if prepared else None,
                "overall_success_rate": len(successes) / len(results),
                "mean_force_N": float(np.mean([r["force_mean_per_finger_N"] for r in measured])) if measured else None,
            }
        )
    if not rows:
        return
    with (directory / "retention_force.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in rows:
        if row["mean_force_N"] is not None:
            ax.scatter(row["retention_rate_given_preparation"], row["mean_force_N"])
    ax.set_xlabel("Retention rate given successful preparation")
    ax.set_ylabel("Measured mean normal force per finger (N)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(directory / "retention_force.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--all-traces", action="store_true")
    args = parser.parse_args()
    if (args.directory / "summary.json").exists():
        plot_run(args.directory)
    else:
        plot_sweep(args.directory)
        if args.all_traces:
            for directory in args.directory.glob("case-*"):
                plot_run(directory)


if __name__ == "__main__":
    main()
