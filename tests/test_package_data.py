from pathlib import Path
import tomllib


def test_pretrained_assets_are_included_as_data_files():
    with (Path(__file__).parents[1] / "pyproject.toml").open("rb") as pyproject_file:
        pyproject = tomllib.load(pyproject_file)

    data_files = pyproject["tool"]["setuptools"]["data-files"]

    assert data_files["share/agxcave/pretrained/agxcave/Lift-Cube-Franka-v0/sb3"] == [
        "pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip",
        "pretrained/agxcave/Lift-Cube-Franka-v0/sb3/vec_normalize.pkl",
    ]
