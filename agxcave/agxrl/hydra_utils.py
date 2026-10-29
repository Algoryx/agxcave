"""Scoped training defaults for Hydra, independent of simulation imports."""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy

from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig


@contextmanager
def training_output_defaults(
    name: str,
    run_dir: str,
    sweep_dir: str,
    *,
    application_defaults: dict[str, str] | None = None,
) -> Iterator[None]:
    """Supply framework defaults while preserving YAML and CLI precedence.

    Optional application defaults are composed before the user's recipe. They
    keep settings such as run_dir overridable without requiring recipe entries.
    Only Hydra's root config is restored afterward; lazily registered plugin
    configs elsewhere in ConfigStore must remain available for later commands.
    """
    store = ConfigStore.instance()
    store.store(
        group="hydra/output",
        name=name,
        package="hydra",
        node={"run": {"dir": run_dir}, "sweep": {"dir": sweep_dir, "subdir": "${hydra.job.num}"}},
        provider="agxcave",
    )
    original = store.load("hydra/config.yaml")
    training_config = deepcopy(original.node)
    for entry in training_config.defaults:
        if isinstance(entry, DictConfig) and "output" in entry:
            entry.output = name
            break
    else:
        raise ValueError("Hydra configuration is missing its default output group.")
    training_config.job.chdir = False
    if application_defaults is not None:
        store.store(
            group="hydra/agxcave_training",
            name=name,
            package="_global_",
            node=application_defaults,
            provider="agxcave",
        )
        training_config.defaults.append({"agxcave_training": name})
    store.store(group="hydra", name="config", node=training_config, provider="agxcave")
    try:
        yield
    finally:
        store.store(
            group=original.group,
            name=original.name,
            node=original.node,
            package=original.package,
            provider=original.provider,
        )
