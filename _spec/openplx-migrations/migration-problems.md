# OpenPLX Migration Problems

## 2026-09-28 OpenPLX 0.30.3 Validation

Environment: AGX 2.42.3.0 and OpenPLX 0.30.3.

The three new migration notes' breaking model symbols are absent from the 56
repository `.openplx` files. No model text changes were required by those
notes. Targeted integration tests initially reported 16 failures because AGX
object names now include the OpenPLX bundle namespace. Short model-name based
lookups missed actuators, bodies, and forwarder bogie members.

Resolved loaded object names through `LoadResult.scene().getObject(...).getName()`
and updated task-level AGX names to include the configured bundle namespace.
The targeted OpenPLX suite passed: 41 tests.

The full suite found additional task configuration and test helper names that
assumed the old short model prefix; those were updated. One optional excavator
reward joint is not present in the selected model, so its existing skip behavior
was retained. The LeRobot dataset test requires `HF_HOME` in a writable location
under this sandbox; verification uses `/tmp/agxcave-hf-cache`. Teleoperation
subprocess tests require `SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy`
in this headless environment.

Final validation:

- Full `uv run pytest -q --tb=short`: 437 passed, 1 Gymnasium deprecation
  warning (with the cache and SDL environment variables above).
- All 21 separate WARA `.openplx` models loaded through `OpenPLXLoad` in the
  OpenPLX 0.30.3 environment.
- `uv run ruff check`: passed; `uv run ruff format`: one file formatted.

## 2026-08-20 Initial Validation

Command:

```bash
uv run pytest
```

Environment:

- `AGX_DIR=/opt/Algoryx/AGX`
- `agxViewer --version`: AGX 2.42.2.0, OpenPLX 0.26.7

Result:

- 138 passed
- 27 failed
- 15 errors

Observed problem groups:

- URDF-backed Panda and GoFa models did not resolve `package://...` mesh paths
  through model-local `Urdf.PackagePath` objects. This prevented the OpenPLX
  model from producing the configured `signal_interface`.
- Komatsu excavator OpenPLX failed to resolve AGX-imported collision members:
  `RightSprocketCollision_3`, `RightRollerCollision_1`,
  `LeftSprocketCollision_1`, and `LeftRollerCollision_1`.
- Komatsu forwarder OpenPLX failed to resolve AGX-imported tire collision
  members such as `FrontTire_fr.CollisionCylinder_1`.
- Downstream Python failures in `agxcave/agxenvs/control/signals.py` were
  caused by missing `signal_interface` objects after OpenPLX load errors.

Actions:

- Migrated URDF package resolution to OpenPLX 0.26.7 import metadata
  `.package_path` for Panda, GoFa, Unitree G1, Unitree G1 with hand, and
  Unitree H1 models.
- Updated Komatsu AGX-imported collision member references to the names exposed
  by OpenPLX 0.26.7: unsuffixed sprocket/roller collision names for the
  excavator and unsuffixed `CollisionCylinder` names for forwarder tires.
- Sanitized duplicate geometry names inside
  `agxcave/agxenvs/assets/KomatsuForwarder/Forwarder_895.agx` while preserving
  the referenced tire `CollisionCylinder` names. OpenPLX 0.26.7 rejects those
  duplicate AGX child names as duplicate symbols during import.

## 2026-08-20 Final Validation

Commands:

```bash
uv run pytest tests/test_openplx_rigid_body.py tests/test_openplx_signal_timing.py tests/test_controller_builder.py tests/test_forwarder_reset_cache.py tests/test_named_contact_materials.py -q -s
uv run pytest
```

Result:

- Targeted OpenPLX suite: 28 passed.
- Full test suite: 180 passed, 1 warning.
