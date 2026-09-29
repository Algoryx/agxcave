from pathlib import Path
import tomllib


def test_pretrained_assets_are_included_recursively_as_package_data():
    with (Path(__file__).parents[1] / "pyproject.toml").open("rb") as pyproject_file:
        pyproject = tomllib.load(pyproject_file)

    package_config = pyproject["tool"]["setuptools"]["packages"]["find"]
    package_data = pyproject["tool"]["setuptools"]["package-data"]

    assert "pretrained*" in package_config["include"]
    assert package_data["pretrained"] == ["**/*"]
