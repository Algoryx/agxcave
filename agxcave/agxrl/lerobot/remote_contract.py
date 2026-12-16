"""Explicit AGX Cave remote deployment schemas, usable without AGX."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import draccus
import yaml
from lerobot.configs import is_depth_map
from lerobot.inference import FeatureSpec
from lerobot.remote_inference import ServerConfig


def load_server_config(path: Path) -> ServerConfig:
    """Read native LeRobot server configuration without consuming AGX Cave CLI arguments."""
    return draccus.parse(ServerConfig, config_path=str(path), args=[])


def validate_playback_contract(config: ServerConfig) -> None:
    """Reject deployments that the AGX Cave playback client cannot consume."""
    if config.execution.supported_modes != ["chunk"] or config.language.enabled:
        raise ValueError("AGX Cave remote playback supports ordinary chunks without language interaction.")
    if config.action_feature is None or config.action_feature.name != "action" or not config.action_feature.names:
        raise ValueError("Deployment requires an 'action' feature with ordered component names.")


def save_server_config(config: ServerConfig, path: Path, *, overwrite: bool = False) -> None:
    """Write portable YAML without Python-specific enum or tuple tags."""
    data = json.loads(json.dumps(asdict(config)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if overwrite else "x") as stream:
        yaml.safe_dump(data, stream, sort_keys=False)


def feature_spec(name: str, feature: dict, semantics: str) -> FeatureSpec:
    """Convert AGX Cave's CHW dataset schema to canonical remote HWC RGB or vector data."""
    shape = tuple(feature["shape"])
    if feature["dtype"] in {"image", "video"}:
        if is_depth_map(feature) or "depth_normalization_max_m" in (feature.get("info") or {}):
            raise ValueError(f"Depth input {name!r} requires synchronous playback. Use 'agxcave play lerobot'.")
        if len(shape) != 3:
            raise ValueError(f"Expected CHW RGB image for {name!r}, got {shape}.")
        channels, height, width = shape
        return FeatureSpec(name, (height, width, channels), "uint8", kind="rgb", semantics=semantics)
    return FeatureSpec(name, shape, feature["dtype"], names=tuple(feature["names"] or ()), semantics=semantics)


def validate_environment_contract(config: ServerConfig, features: dict, control_dt: float) -> None:
    """Validate local structure and control timing against the operator's declared contract."""
    if not math.isclose(control_dt, 1 / config.execution.action_fps, rel_tol=1e-6):
        raise ValueError(
            f"Control interval mismatch: environment={control_dt:g}s, "
            f"deployment={1 / config.execution.action_fps:g}s. Physics decimation is included."
        )
    for expected in [*config.features, config.action_feature]:
        if expected is None or expected.name not in features:
            raise ValueError(f"Environment is missing deployment feature: {expected}")
        actual = feature_spec(expected.name, features[expected.name], expected.semantics)
        if actual != expected:
            raise ValueError(f"Environment feature differs from deployment: {actual!r} != {expected!r}")
