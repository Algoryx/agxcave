"""Preview generated convex hulls over the original finger meshes in local metre coordinates."""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

ASSET_DIR = Path(__file__).resolve().parents[2] / "agxcave/agxenvs/assets/grippers/schunk_EGU_60"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stable_grip/geometry.png"))
    args = parser.parse_args()
    text = (ASSET_DIR / "convex_fingers.openplx").read_text()
    fig = plt.figure(figsize=(14, 12))
    for finger in (1, 2):
        source = (ASSET_DIR / f"finger_{finger}.obj").read_text().splitlines()
        vertices = np.array([[float(v) * 0.001 for v in line.split()[1:4]] for line in source if line.startswith("v ")])
        vertices[:, 2] -= 0.000008
        faces = []
        for line in source:
            if line.startswith("f "):
                indices = [int(token.split("/")[0]) - 1 for token in line.split()[1:]]
                faces.extend([[indices[0], indices[j], indices[j + 1]] for j in range(1, len(indices) - 1)])
        trait = text.split(f"trait ConvexFinger{finger}Body:")[1].split("trait ")[0]
        hulls = []
        for match in re.findall(r"vertices: \[(.*?)\]", trait):
            points = np.array([[float(v) for v in p.split(",")] for p in re.findall(r"\{(.*?)\}", match)])
            points[:, 2] -= 0.000008
            hulls.append(points)
        for view in range(3):
            ax = fig.add_subplot(2, 3, (finger - 1) * 3 + view + 1, projection="3d")
            ax.add_collection3d(
                Poly3DCollection(
                    vertices[np.array(faces)],
                    facecolor=(0.5, 0.5, 0.5, 0.01),
                    edgecolor="black",
                    linewidth=0.15,
                    alpha=0.5,
                )
            )
            for index, points in enumerate(hulls):
                triangles = ConvexHull(points).simplices
                ax.add_collection3d(
                    Poly3DCollection(points[triangles], alpha=0.2, facecolor=plt.get_cmap("tab20")(index % 20))
                )
            bounds = np.concatenate([vertices, *hulls])
            ax.auto_scale_xyz(bounds[:, 0], bounds[:, 1], bounds[:, 2])
            ax.set_box_aspect((1, 1, 1.5))
            ax.tick_params(labelsize=7, pad=1)
            ax.view_init(elev=20, azim=[30, 90, 180][view])
            ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title=f"Finger {finger}: {len(hulls)} hulls")
    fig.suptitle("Black: original mesh; colours: convex collision hulls")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()
