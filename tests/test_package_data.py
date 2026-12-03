"""Regression tests for non-Python files distributed in AGXCave wheels."""

import tomllib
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
