"""
INTERNAL MODELLING SCRIPT.
Post-process kinematics sweep data from excavator_track_kinematics.py.
Fits hinge->prismatic polynomials and plots the results.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import polynomial as poly


def parse_args():
    p = argparse.ArgumentParser(description="Read file and find kinematic polynomlial")
    p.add_argument(
        "file",
        help="file with data",
    )
    p.add_argument("--degree", type=int, default=4, help="degree of polyfit")
    p.add_argument("--output", help="Save the figure to this path instead of opening a window (e.g. fit.png).")

    return p.parse_args()


def main():
    args = parse_args()

    downsample_step = 1
    indices = slice(None, None, downsample_step)

    # Extract data
    data = np.load(args.file)
    time = data["time"][indices]
    theta = data["hinge_pos"][indices]
    theta_dot = data["hinge_vel"][indices]
    x = data["prismatic_pos"][indices]
    x_dot = data["prismatic_vel"][indices]
    cmd = data["vel_cmd"][indices]
    mapped_prismatic_vel_cmd = (
        data["mapped_prismatic_vel_cmd"][indices] if "mapped_prismatic_vel_cmd" in data.files else None
    )

    print("x min/max [m]", min(x), max(x))
    print("theta min/max [rad]", min(theta), max(theta))

    # data fitting
    result = poly.polyfit(theta, x, args.degree)
    x_fun = poly.Polynomial(result)
    df_dtheta = x_fun.deriv(1)

    def x_dot_func(th, th_dot):
        return df_dtheta(th) * th_dot

    print("polynomial coefficients", result)

    # Make some plots
    fig, axs = plt.subplots(2, 2, figsize=(15, 7))
    alpha = 0.5
    scatter_kwargs = {"s": 8, "alpha": alpha}

    def plot_scatter(ax, x, y, label, scatter_kwargs):
        ax.scatter(x, y, label=label, **scatter_kwargs)

    idx = (0, 0)
    plot_scatter(axs[idx], time, theta, "hinge position", scatter_kwargs)
    plot_scatter(axs[idx], time, x, "prismatic_positions", scatter_kwargs)
    plot_scatter(axs[idx], time, x_fun(theta), "fitted data", scatter_kwargs)
    axs[idx].set_xlabel("Time (s)")
    axs[idx].set_ylabel("Position (m) / (rad)")

    idx = (1, 0)
    plot_scatter(axs[idx], theta, x, "positions", scatter_kwargs)
    plot_scatter(axs[idx], theta, x_fun(theta), "polyfit", scatter_kwargs)
    axs[idx].set_xlabel("angle (rad)")
    axs[idx].set_ylabel("Position (m)")

    idx = (0, 1)
    plot_scatter(axs[idx], time, cmd, "velocity command", scatter_kwargs)
    plot_scatter(axs[idx], time, theta_dot, "hinge vel", scatter_kwargs)
    plot_scatter(axs[idx], time, x_dot, "prismatic_vel", scatter_kwargs)
    # plot_scatter(axs[idx], time, x_dot_func(theta, theta_dot), "fitted data", scatter_kwargs)
    if mapped_prismatic_vel_cmd is not None and mapped_prismatic_vel_cmd.size:
        plot_scatter(
            axs[idx],
            time[: mapped_prismatic_vel_cmd.size],
            mapped_prismatic_vel_cmd,
            "mapped prismatic vel cmd",
            scatter_kwargs,
        )
    axs[idx].set_xlabel("Time (s)")
    axs[idx].set_ylabel("Speed (m/s) / (rad/s)")

    idx = (1, 1)
    plot_scatter(axs[idx], theta_dot, x_dot, "speeds", scatter_kwargs)
    plot_scatter(axs[idx], theta_dot, x_dot_func(theta, theta_dot), "fitted data", scatter_kwargs)
    axs[idx].set_xlabel("Angular speed (rad/s)")
    axs[idx].set_ylabel("Linear speed (m/s)")

    for ax in axs.ravel():
        ax.legend()
    if args.output:
        fig.savefig(args.output, bbox_inches="tight")
        plt.close(fig)
        print("Saved figure to", args.output)
    else:
        plt.show()


if __name__ == "__main__":
    main()
