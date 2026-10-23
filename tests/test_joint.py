import pytest

from agxcave.agxenvs.control.joint import Affine


@pytest.mark.parametrize(
    ("scale", "offset", "native", "mapped"),
    [
        (1.0, 0.0, 0.5, 0.5),
        (2.0, 0.0, 0.5, 1.0),
        (2.0, 1.0, 0.5, 2.0),
        (-2.0, 1.0, 0.5, 0.0),
        (2.0, 1.0, 0.0, 1.0),
    ],
)
def test_affine_position_mapping(scale, offset, native, mapped):
    affine = Affine(scale=scale, offset=offset)

    assert affine.map_position(native) == pytest.approx(mapped)
    assert affine.inv_map_position(mapped) == pytest.approx(native)


@pytest.mark.parametrize("offset", [0.0, 1.0])
@pytest.mark.parametrize(
    ("scale", "native", "mapped"),
    [
        (1.0, 0.3, 0.3),
        (2.0, 0.3, 0.6),
        (-2.0, 0.3, -0.6),
        (2.0, -0.3, -0.6),
        (-2.0, 0.0, 0.0),
    ],
)
def test_affine_velocity_mapping_ignores_position_offset(scale, offset, native, mapped):
    affine = Affine(scale=scale, offset=offset)

    assert affine.map_velocity(native) == pytest.approx(mapped)
    assert affine.inv_map_velocity(mapped) == pytest.approx(native)
