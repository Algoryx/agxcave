from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from agxcave.agxenvs.relaxation import ResetRelaxationStatus
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg, RelaxationCfg

try:
    from agxcave.agxenvs.assets.articulation import Articulation
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
    from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import Articulation.",
        allow_module_level=True,
    )

if TYPE_CHECKING:
    import agx
    import agxSDK

    from agxcave.agxenvs.control.joint_interface import JointInterface


def test_articulation_close_continues_close_callchain():
    calls: list[str] = []

    class _FakeJointInterface:
        def close(self):
            calls.append("joint_interface.close")

    articulation: Any = Articulation.__new__(Articulation)
    articulation._closed = False
    articulation.sim = object()
    articulation.joint_interface = _FakeJointInterface()
    articulation._merged_body = "merged_body"
    articulation._assembly = "assembly"
    articulation._bodies = [object()]
    articulation._constraints = [object()]
    articulation._body_transforms = [object()]
    articulation._materials = {"material": object()}
    articulation._kinematic_chains = {"chain": object()}
    articulation._openplx_result = object()
    articulation.ref_body = object()

    articulation.close()

    assert calls == ["joint_interface.close"]


def test_articulation_reset_resets_joint_interface_after_restoring_state(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def fake_reset_bodies(_bodies, _transforms):
        calls.append("bodies")

    def fake_reset_constraints(_constraints, rebind=False):
        assert rebind is False
        calls.append("constraints")

    monkeypatch.setattr("agxcave.agxenvs.assets.articulation.reset_bodies", fake_reset_bodies)
    monkeypatch.setattr("agxcave.agxenvs.assets.articulation.reset_constraints", fake_reset_constraints)

    articulation = Articulation.__new__(Articulation)
    articulation._bodies = []
    articulation._body_transforms = []
    articulation._constraints = []
    articulation._assembly_transform = cast(
        "agx.AffineMatrix4x4",
        SimpleNamespace(
            getTranslate=lambda: "translate",
            getRotate=lambda: "rotate",
        ),
    )
    articulation._assembly = cast(
        "agxSDK.Assembly",
        SimpleNamespace(
            setPosition=lambda value: calls.append(f"position:{value}"),
            setRotation=lambda value: calls.append(f"rotation:{value}"),
        ),
    )
    articulation.joint_interface = cast(
        "JointInterface", SimpleNamespace(reset=lambda: calls.append("joint_interface"))
    )

    articulation.reset()

    assert calls == [
        "bodies",
        "constraints",
        "position:translate",
        "rotation:rotate",
        "joint_interface",
    ]


def test_articulation_cache_body_transforms_is_initialization_only():
    articulation = Articulation.__new__(Articulation)
    articulation._is_initializing = False

    with pytest.raises(RuntimeError, match="asset is being initialized"):
        articulation._cache_body_transforms()


def test_articulation_relaxation_defaults_to_reference_body(monkeypatch: pytest.MonkeyPatch):
    captured_body_names: list[str] = []
    resolved_body_names: list[str] = []

    def fake_velocity_status_for_bodies(*, name, body_cfgs, bodies):
        captured_body_names.extend(body_cfg.body for body_cfg in body_cfgs)
        assert len(bodies) == 1
        return ResetRelaxationStatus(relaxed=True, name=name)

    monkeypatch.setattr(
        "agxcave.agxenvs.assets.articulation.velocity_status_for_bodies",
        fake_velocity_status_for_bodies,
    )

    articulation: Any = Articulation.__new__(Articulation)
    articulation.cfg = SimpleNamespace(
        relaxation=RelaxationCfg(),
        reference_body_name="ReferenceBody",
        name=None,
        model_name="Model",
    )
    articulation.get_rigid_body = lambda body_name: resolved_body_names.append(body_name) or object()

    status = articulation.reset_relaxation_status()

    assert status.relaxed is True
    assert captured_body_names == ["ReferenceBody"]
    assert resolved_body_names == ["ReferenceBody"]


def test_articulation_relaxation_uses_explicit_relaxation_bodies(monkeypatch: pytest.MonkeyPatch):
    captured_body_cfgs: list[tuple[str, float, float]] = []
    resolved_body_names: list[str] = []

    def fake_velocity_status_for_bodies(*, name, body_cfgs, bodies):
        captured_body_cfgs.extend(
            (body_cfg.body, body_cfg.max_linear_velocity, body_cfg.max_angular_velocity) for body_cfg in body_cfgs
        )
        assert len(bodies) == 2
        return ResetRelaxationStatus(relaxed=True, name=name)

    monkeypatch.setattr(
        "agxcave.agxenvs.assets.articulation.velocity_status_for_bodies",
        fake_velocity_status_for_bodies,
    )

    articulation: Any = Articulation.__new__(Articulation)
    articulation.cfg = SimpleNamespace(
        relaxation=RelaxationCfg(
            bodies=(
                RelaxedBodyCfg(body="FrontFrame", max_linear_velocity=0.1, max_angular_velocity=0.2),
                RelaxedBodyCfg(body="RearFrame", max_linear_velocity=0.3, max_angular_velocity=0.4),
            )
        ),
        reference_body_name="ReferenceBody",
        name=None,
        model_name="Model",
    )
    articulation.get_rigid_body = lambda body_name: resolved_body_names.append(body_name) or object()

    status = articulation.reset_relaxation_status()

    assert status.relaxed is True
    assert captured_body_cfgs == [
        ("FrontFrame", 0.1, 0.2),
        ("RearFrame", 0.3, 0.4),
    ]
    assert resolved_body_names == ["FrontFrame", "RearFrame"]


@pytest.mark.parametrize("asset_cls", [KomatsuExcavator, Forwarder895])
def test_vehicle_reset_does_not_step_simulation(asset_cls, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    monkeypatch.setattr(Articulation, "reset", lambda self: calls.append("reset"))

    asset = asset_cls.__new__(asset_cls)
    asset.sim = SimpleNamespace(stepForward=lambda: calls.append("step"))

    asset.reset()

    assert calls == ["reset"]
