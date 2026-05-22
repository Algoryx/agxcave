from collections.abc import Iterator

import gymnasium as gym
from gymnasium.envs.registration import EnvSpec


AGXCAVE_NAMESPACE = "agxcave"


def agxcave_task_id(name: str, version: int = 0) -> str:
    """Return the canonical Gymnasium environment ID for an AgxCave task.

    Args:
        name: Task name without the namespace or version suffix.
        version: Gymnasium task version appended as ``-v<version>``. Optional, Defaults to 0.

    Returns:
        A namespaced task ID such as ``agxcave/Excavator-Demo-v0``.
    """

    return f"{AGXCAVE_NAMESPACE}/{name}-v{version}"


def iter_registered_task_specs(namespace: str = AGXCAVE_NAMESPACE) -> Iterator[EnvSpec]:
    return (spec for spec in gym.registry.values() if spec.namespace == namespace)


def get_registered_task_ids(namespace: str = AGXCAVE_NAMESPACE) -> list[str]:
    return [spec.id for spec in iter_registered_task_specs(namespace)]
