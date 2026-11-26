# LeRobot 0.7.0 migration findings

The upgrade from the previously pinned 0.6.1 to 0.7.0 requires changes to training logging, asynchronous playback, and test startup. The dependency pin and `training`/`remote` extras are already updated. The async playback and test-startup findings below describe the initial audit; they have since been addressed by the remote playback port documented in [the LeRobot guide](lerobot_ecosystem.md#run-asynchronous-inference). Training logging and the conditional option gaps remain separate work.

## Required changes

### Restore test startup

`tests/conftest.py::_isolate_lerobot_logs` imports `lerobot.async_inference.helpers`, which no longer exists. Replace the old async logging setup while preserving any necessary PyArrow initialization for Windows. Update the async tests to exercise the replacement integration without removing their episode isolation coverage.

At the initial audit, running `uv run --no-sync pytest -k lerobot -n 0` exited with an internal error during `pytest_configure`, before test collection, because of this import. This affects the whole test suite, even when selecting unrelated tests.

### Migrate training logging to Trackio

In `scripts/imitation_learning/train_lerobot.py`, replace the removed `WandBConfig` import and the `wandb` constructor argument with `TrackioConfig` and `trackio`. Construct the nested config explicitly, as the wrapper already does for evaluation and PEFT.

Update `training_configs/lerobot/{act,diffusion,gr00t}.yaml`, logging assertions in `tests/test_lerobot_train_config.py`, and W&B examples in `docs/lerobot_ecosystem.md`. Trackio retains fields such as `enable`, `project`, and `disable_artifact`, but has no equivalent for W&B `mode` or `entity`. Existing JSON checkpoint migration does not repair the wrapper's direct Python constructor calls. SB3 and SafeRL logging have separate W&B dependencies and behavior.

Sources: [default configuration classes](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/default.py), [training configuration and legacy checkpoint migration](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/train.py).

### Port asynchronous playback to remote inference

LeRobot removed `lerobot.async_inference` and replaced its gRPC implementation with Zenoh remote inference. The new `remote` extra supplies the replacement; it does not preserve `RobotClient`, `PolicyServer`, `TimedAction`, or `TimedObservation`.

The affected integration is:

- `agxcave/agxrl/lerobot/async_inference.py`
- `agxcave/cli/play_async/play_lerobot_async_impl.py`
- `agxcave/cli/play_async/serve_lerobot_async_impl.py`
- Their CLI options, async tests, and async playback documentation.

This requires a protocol migration rather than changing imports. The replacement server owns the checkpoint and named deployment. Map AGXCave observations to the explicit feature contract and preserve episode resets, rejection of stale action chunks, environment timing, episode limits, and shutdown behavior through the new session and generation contracts. Recheck policy admission, especially Diffusion, against the new remote contract before promising equivalent support.

Sources: [release breaking changes](https://github.com/huggingface/lerobot/releases/tag/v0.7.0), [remote inference contract](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md), [server configuration](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/configs.py).

## Changes needed when exposing new options

- **Policy precision:** normalize Hydra `policy.dtype` values into actual `torch.dtype` objects before calling `make_policy_config`. Direct Python construction rejects strings such as `bfloat16`. The current recipes do not specify this field. [Policy configuration](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/policies.py).
- **Structured training configuration:** explicitly construct `ParallelismConfig`, `AcceleratorConfig`, and `EMAConfig` when accepting those sections. The wrapper's generic forwarding converts them to dictionaries, whereas upstream expects dataclasses. Defaults remain correctly typed when these sections are absent. [Training configuration](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/train.py).
- **Policy outputs:** synchronous playback passes `select_action` directly to a tensor postprocessor. Policies that return an action/prediction `PolicyOutput` need the upstream `policy_output_to_transition` conversion. ACT, Diffusion, and GR00T still return tensors. [Output converter](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/processor/converters.py), [policy output contract](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/pretrained.py).

## Interfaces that remain available

The existing dataset helper imports, `LeRobotDatasetMetadata` re-export, dataset `create`/`resume`/`finalize` calls, merge options, and processor factory keywords remain available in 0.7.0. No dataset import rewrite is indicated by this inspection; collection, append, merge, and checkpoint playback still need runtime verification after the startup blockers are fixed.

Sources: [dataset facade](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/datasets/lerobot_dataset.py), [merge helper](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/datasets/dataset_tools.py), [policy factory](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/factory.py).

## Documentation and verification

Refresh `agxcave/agxtasks/WARA/wara_tutorial.md`, which still describes CUDA 12.8 defaults. The 0.7.0 release documents CUDA 13 PyPI defaults on Linux and NVIDIA driver 580.65 or newer, with a separate installation route for older drivers. [Installation breaking changes](https://github.com/huggingface/lerobot/releases/tag/v0.7.0).

Verify ACT/Diffusion training config construction, collection and dataset append/merge, synchronous playback, and remote playback across episode boundaries. Add focused coverage for supported dtype and nested configuration overrides and structured policy outputs. Run Ruff and the relevant pytest tests after implementation. `AGX_DIR` was unset during this audit; source the local AGX Dynamics environment before simulation tests.
