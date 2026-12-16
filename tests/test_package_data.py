"""Regression tests for non-Python files distributed in AGX Cave wheels."""

import tomllib
from glob import glob
from pathlib import Path


def _load_pyproject() -> dict:
    with (Path(__file__).parents[1] / "pyproject.toml").open("rb") as pyproject_file:
        return tomllib.load(pyproject_file)


def test_pretrained_assets_are_included_as_data_files() -> None:
    pyproject = _load_pyproject()

    data_files = pyproject["tool"]["setuptools"]["data-files"]

    assert data_files["share/agxcave/pretrained/agxcave/Lift-Cube-Franka-v0/sb3"] == [
        "pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip",
        "pretrained/agxcave/Lift-Cube-Franka-v0/sb3/vec_normalize.pkl",
    ]
    assert data_files["share/agxcave/pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3"] == [
        "pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/sand_trained.zip",
        "pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/solid_trained.zip",
        "pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/env.yaml",
        "pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/agent.yaml",
        "pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/README.md",
    ]


def test_gofa_meshes_are_included_in_package_data() -> None:
    """The GoFa URDF files reference COLLADA meshes at runtime."""
    pyproject = _load_pyproject()

    package_data = pyproject["tool"]["setuptools"]["package-data"]["agxcave"]

    assert "**/*.dae" in package_data


def test_documentation_tree_is_packaged_at_matching_relative_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    data_files = _load_pyproject()["tool"]["setuptools"]["data-files"]
    packaged = {
        (Path(destination) / Path(source).name).as_posix()
        for destination, patterns in data_files.items()
        for pattern in patterns
        for source in glob(pattern, root_dir=root)
    }
    expected = {
        (Path("share/agxcave") / path.relative_to(root)).as_posix()
        for path in (root / "docs").rglob("*")
        if path.is_file() and path.suffix in {".md", ".png", ".svg"}
    }

    assert expected <= packaged, f"Documentation missing from package: {sorted(expected - packaged)}"
