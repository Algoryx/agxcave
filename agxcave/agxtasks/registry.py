from collections.abc import Iterator

import gymnasium as gym
from gymnasium.envs.registration import EnvSpec


AGXCAVE_NAMESPACE = "agxcave"


def agxcave_task_id(name: str, version: int) -> str:
    return f"{AGXCAVE_NAMESPACE}/{name}-v{version}"


def iter_registered_task_specs(namespace: str = AGXCAVE_NAMESPACE) -> Iterator[EnvSpec]:
    return (spec for spec in gym.registry.values() if spec.namespace == namespace)


def get_registered_task_ids(namespace: str = AGXCAVE_NAMESPACE) -> list[str]:
    return [spec.id for spec in iter_registered_task_specs(namespace)]
