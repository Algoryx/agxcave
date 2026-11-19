from math import inf, nan
from pathlib import Path

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.assets import LookupTableJointMapping, LookupTableJointMappingCfg


HEADER = "joint_position,actuator_position,derivative\n"


@pytest.fixture
def lookup_csv(tmp_path: Path) -> Path:
    path = tmp_path / "mapping.csv"
    # Nonuniform spacing and independent derivatives exercise both interpolants.
    path.write_text(HEADER + "0,1,2\n2,5,-4\n5,14,-1\n", encoding="utf-8")
    return path


@pytest.fixture
def lookup_cfg(lookup_csv: Path) -> LookupTableJointMappingCfg:
    return LookupTableJointMappingCfg(actuator_joint="cylinder", csv_path=lookup_csv)


@pytest.mark.parametrize("position,expected", [(0.0, 1.0), (1.0, 3.0), (2.0, 5.0), (3.0, 8.0), (5.0, 14.0)])
def test_lookup_joint_mapping_positions(lookup_cfg: LookupTableJointMappingCfg, position: float, expected: float):
    mapping = lookup_cfg.class_type(lookup_cfg)

    assert isinstance(mapping, LookupTableJointMapping)
    assert mapping.actuator_joint == "cylinder"

    result = mapping.position(position)

    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("position,derivative", [(0.0, 2.0), (1.0, -1.0), (2.0, -4.0), (3.0, -3.0), (5.0, -1.0)])
@pytest.mark.parametrize("velocity", [-2.0, 0.0, 3.0])
def test_lookup_joint_mapping_uses_supplied_derivatives(
    lookup_cfg: LookupTableJointMappingCfg, position: float, derivative: float, velocity: float
):
    mapping = LookupTableJointMapping(lookup_cfg)

    result = mapping.velocity(position, velocity)

    assert isinstance(result, float)
    assert result == pytest.approx(derivative * velocity)


def test_lookup_joint_mapping_selects_named_columns_and_allows_decreasing_outputs(tmp_path: Path):
    path = tmp_path / "custom.csv"
    path.write_text("description,slope,output,input\nfirst,-2,10,-1\nsecond,-6,2,3\n", encoding="utf-8")
    cfg = LookupTableJointMappingCfg(
        actuator_joint="cylinder",
        csv_path=path,
        input_column="input",
        output_column="output",
        derivative_column="slope",
    )

    mapping = LookupTableJointMapping(cfg)

    assert mapping.position(1.0) == pytest.approx(6.0)
    assert mapping.velocity(1.0, 2.0) == pytest.approx(-8.0)


@pytest.mark.parametrize("scale", [2.0, -0.5])
def test_lookup_joint_mapping_scales_positions_and_velocities_and_offsets_only_positions(
    lookup_cfg: LookupTableJointMappingCfg, scale: float
):
    lookup_cfg.output_scale = scale
    lookup_cfg.output_offset = 10.0

    mapping = LookupTableJointMapping(lookup_cfg)

    assert mapping.position(3.0) == pytest.approx(scale * 8.0 + 10.0)
    assert mapping.velocity(3.0, 2.0) == pytest.approx(scale * -6.0)


def test_lookup_joint_mapping_loads_file_once(lookup_cfg: LookupTableJointMappingCfg):
    mapping = LookupTableJointMapping(lookup_cfg)
    lookup_cfg.csv_path.write_text("invalid replacement contents\n", encoding="utf-8")

    assert mapping.position(3.0) == pytest.approx(8.0)
    assert mapping.velocity(3.0, 2.0) == pytest.approx(-6.0)


@pytest.mark.parametrize("position", [-0.1, 5.1])
def test_lookup_joint_mapping_rejects_out_of_range_queries_by_default(
    lookup_cfg: LookupTableJointMappingCfg, position: float
):
    mapping = LookupTableJointMapping(lookup_cfg)

    for query in (lambda: mapping.position(position), lambda: mapping.velocity(position, 0.0)):
        with pytest.raises(ValueError, match=r"outside \[0\.0, 5\.0\]") as error:
            query()
        assert str(position) in str(error.value)


@pytest.mark.parametrize("position,expected_position,derivative", [(-1.0, 1.0, 2.0), (6.0, 14.0, -1.0)])
@pytest.mark.parametrize("velocity", [-2.0, 0.0, 3.0])
def test_lookup_joint_mapping_clamps_to_endpoint_positions_and_derivatives(
    lookup_cfg: LookupTableJointMappingCfg,
    position: float,
    expected_position: float,
    derivative: float,
    velocity: float,
):
    lookup_cfg.out_of_range = "clamp"
    mapping = LookupTableJointMapping(lookup_cfg)

    assert mapping.position(position) == pytest.approx(expected_position)
    assert mapping.velocity(position, velocity) == pytest.approx(derivative * velocity)


@pytest.mark.parametrize("field", ["input_column", "output_column", "derivative_column"])
@pytest.mark.parametrize("name", ["", "  ", None])
def test_lookup_joint_mapping_validates_column_names_before_loading(
    lookup_cfg: LookupTableJointMappingCfg, field: str, name: str | None
):
    lookup_cfg.from_dict({field: name})

    with pytest.raises(ValueError, match="column names must be nonempty strings"):
        LookupTableJointMapping(lookup_cfg)


def test_lookup_joint_mapping_requires_distinct_column_names(lookup_cfg: LookupTableJointMappingCfg):
    lookup_cfg.output_column = lookup_cfg.input_column

    with pytest.raises(ValueError, match="column names must be distinct"):
        LookupTableJointMapping(lookup_cfg)


@pytest.mark.parametrize("scale", [0.0, nan, inf, -inf])
def test_lookup_joint_mapping_rejects_invalid_scale(lookup_cfg: LookupTableJointMappingCfg, scale: float):
    lookup_cfg.output_scale = scale

    with pytest.raises(ValueError, match="output_scale must be finite and nonzero"):
        LookupTableJointMapping(lookup_cfg)


@pytest.mark.parametrize("offset", [nan, inf, -inf])
def test_lookup_joint_mapping_rejects_invalid_offset(lookup_cfg: LookupTableJointMappingCfg, offset: float):
    lookup_cfg.output_offset = offset

    with pytest.raises(ValueError, match="output_offset must be finite"):
        LookupTableJointMapping(lookup_cfg)


def test_lookup_joint_mapping_rejects_unknown_bounds_policy(lookup_cfg: LookupTableJointMappingCfg):
    lookup_cfg.from_dict({"out_of_range": "extrapolate"})

    with pytest.raises(ValueError, match="out_of_range must be 'error' or 'clamp'"):
        LookupTableJointMapping(lookup_cfg)


def test_lookup_joint_mapping_validates_required_fields_before_loading():
    cfg = LookupTableJointMappingCfg()

    with pytest.raises(TypeError) as error:
        LookupTableJointMapping(cfg)

    assert "actuator_joint" in str(error.value)
    assert "csv_path" in str(error.value)


def test_lookup_joint_mapping_config_can_be_finalized_after_construction(lookup_csv: Path):
    cfg = LookupTableJointMappingCfg(output_scale=0.0)
    cfg.actuator_joint = "cylinder"
    cfg.csv_path = lookup_csv
    cfg.output_scale = 1.0

    assert LookupTableJointMapping(cfg).position(1.0) == pytest.approx(3.0)


@pytest.mark.parametrize(
    "contents,expected_error",
    [
        ("", "header must contain column"),
        ("0,1,2\n2,5,-4\n", "header must contain column"),
        ("joint_position,actuator_position\n0,1\n2,5\n", "column 'derivative' exactly once"),
        (HEADER.rstrip() + ",joint_position\n0,1,2,0\n2,5,-4,2\n", "column 'joint_position' exactly once"),
        (HEADER, "at least two data rows"),
        (HEADER + "0,1,2\n", "at least two data rows"),
        (HEADER + "0,1\n2,5,-4\n", "each row must have an equal number of columns"),
        (HEADER + "0,1,2,3\n2,5,-4\n", "each row must have an equal number of columns"),
        (HEADER + '0,1,2\n"2,5,-4\n', "unexpected end of data"),
        (HEADER + "0,1,2\n0,5,-4\n", "input positions must be strictly increasing"),
        (HEADER + "0,1,2\n-1,5,-4\n", "input positions must be strictly increasing"),
    ],
)
def test_lookup_joint_mapping_rejects_malformed_tables(tmp_path: Path, contents: str, expected_error: str):
    path = tmp_path / "invalid.csv"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError) as error:
        LookupTableJointMapping(LookupTableJointMappingCfg(actuator_joint="cylinder", csv_path=path))

    assert str(path) in str(error.value)
    assert expected_error in str(error.value) or expected_error in str(error.value.__cause__)


@pytest.mark.parametrize("column,index", [("joint_position", 0), ("actuator_position", 1), ("derivative", 2)])
@pytest.mark.parametrize("value", ["invalid", "", "nan", "inf", "-inf"])
def test_lookup_joint_mapping_rejects_invalid_sample_values(tmp_path: Path, column: str, index: int, value: str):
    row = ["0", "1", "2"]
    row[index] = value
    path = tmp_path / "invalid.csv"
    path.write_text(HEADER + ",".join(row) + "\n2,5,-4\n", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        LookupTableJointMapping(LookupTableJointMappingCfg(actuator_joint="cylinder", csv_path=path))

    assert str(path) in str(error.value)
    if value in ("invalid", ""):
        assert "must only contain numbers" in str(error.value)
        assert isinstance(error.value.__cause__, ValueError)
        assert "could not convert string to float" in str(error.value.__cause__)
    else:
        assert "must only contain finite numbers" in str(error.value)


@pytest.mark.parametrize("value", ["invalid", "nan"])
def test_lookup_joint_mapping_rejects_invalid_values_in_reordered_columns(tmp_path: Path, value: str):
    path = tmp_path / "multiline.csv"
    path.write_text(
        'description,slope,output,input\n"first\ncontinued",2,10,0\n' + f"second,3,{value},1\n",
        encoding="utf-8",
    )
    cfg = LookupTableJointMappingCfg(
        actuator_joint="cylinder",
        csv_path=path,
        input_column="input",
        output_column="output",
        derivative_column="slope",
    )

    with pytest.raises(ValueError) as error:
        LookupTableJointMapping(cfg)

    assert str(path) in str(error.value)
    if value == "invalid":
        assert "must only contain numbers" in str(error.value)
        assert isinstance(error.value.__cause__, ValueError)
    else:
        assert "must only contain finite numbers" in str(error.value)


@pytest.mark.parametrize("position", [1.0, 2.0])
def test_lookup_joint_mapping_rejects_nonincreasing_inputs_after_valid_prefix(tmp_path: Path, position: float):
    path = tmp_path / "ordering.csv"
    path.write_text(HEADER + f"0,1,2\n2,5,-4\n{position},8,-3\n0,14,-1\n", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        LookupTableJointMapping(LookupTableJointMappingCfg(actuator_joint="cylinder", csv_path=path))

    assert str(path) in str(error.value)
    assert "input positions must be strictly increasing" in str(error.value)


def test_lookup_joint_mapping_preserves_missing_file_errors(tmp_path: Path):
    path = tmp_path / "missing.csv"
    cfg = LookupTableJointMappingCfg(actuator_joint="cylinder", csv_path=path)
    cfg.validate()  # Validation itself does not read the file.

    with pytest.raises(FileNotFoundError) as error:
        LookupTableJointMapping(cfg)

    assert error.value.filename == str(path)
