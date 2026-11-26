# LeRobot 0.7.0 migration findings

The upgrade from the previously pinned 0.6.1 to 0.7.0 required changes to training logging, asynchronous playback, and test startup. The dependency pin and `training`/`remote` extras are updated. Training logging, async playback, test startup, and the conditional option gaps below have been addressed; the findings below record the migration. See [the LeRobot guide](lerobot_ecosystem.md#run-asynchronous-inference) for remote playback.

## Required changes

### Restore test startup

`tests/conftest.py::_isolate_lerobot_logs` imports `lerobot.async_inference.helpers`, which no longer exists. Replace the old async logging setup while preserving any necessary PyArrow initialization for Windows. Update the async tests to exercise the replacement integration without removing their episode isolation coverage.

At the initial audit, running `uv run --no-sync pytest -k lerobot -n 0` exited with an internal error during `pytest_configure`, before test collection, because of this import. This affects the whole test suite, even when selecting unrelated tests.

### Migrate training logging to Trackio

Implemented: `scripts/imitation_learning/train_lerobot.py` now constructs `TrackioConfig` explicitly and passes it as `trackio` instead of using the removed `WandBConfig` API.

The ACT, Diffusion, and GR00T recipes, training configuration tests, and guide now use `trackio`. Custom Hydra recipes must also rename `wandb` to `trackio` and remove W&B-only fields such as `mode` and `entity`. Trackio retains fields such as `enable`, `project`, and `disable_artifact`. SB3 and SafeRL keep their separate W&B integrations.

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

## Optional configuration and policy outputs (implemented)

- **Policy precision:** fresh policies are decoded through draccus, including LeRobot's registered dtype codec. Hydra strings such as `bfloat16` become actual `torch.dtype` objects. Pretrained configuration continues through LeRobot's CLI parser. [Policy configuration](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/policies.py).
- **Structured training configuration:** the wrapper decodes the complete `TrainPipelineConfig` recursively through draccus, including optimizer and scheduler choices, image transforms, nested dataclasses, enums, and dtype fields. AGXCave resolves dataset paths, feature selection, pretrained policies, and policy presets around this shared decoder. Omitted sections retain their defaults. [Training configuration](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/train.py).
- **Policy outputs:** synchronous playback uses `policy_output_to_transition` and `transition_to_policy_action` to extract the action before tensor postprocessing. Both tensor and action/prediction `PolicyOutput` returns are supported. [Output converter](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/processor/converters.py), [policy output contract](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/pretrained.py).

## Interfaces that remain available

The existing dataset helper imports, `LeRobotDatasetMetadata` re-export, dataset `create`/`resume`/`finalize` calls, merge options, and processor factory keywords remain available in 0.7.0. No dataset import rewrite is indicated by this inspection; collection, append, merge, and checkpoint playback still need runtime verification after the startup blockers are fixed.

Sources: [dataset facade](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/datasets/lerobot_dataset.py), [merge helper](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/datasets/dataset_tools.py), [policy factory](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/factory.py).

## Documentation and verification

The WARA tutorial now documents CUDA 13 PyPI defaults on Linux and NVIDIA driver 580.65 or newer, with a separate installation route for older drivers. The training guide uses `torchrun` with LeRobot's own mixed precision configuration and notes the legacy FSDP checkpoint restriction. [Installation breaking changes](https://github.com/huggingface/lerobot/releases/tag/v0.7.0).

Verify ACT/Diffusion training config construction, collection and dataset append/merge, synchronous playback, and remote playback across episode boundaries. Add focused coverage for supported dtype and nested configuration overrides and structured policy outputs. Run Ruff and the relevant pytest tests after implementation. `AGX_DIR` was unset during this audit; source the local AGX Dynamics environment before simulation tests.
