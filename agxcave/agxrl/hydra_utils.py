"""Scoped training defaults for Hydra, independent of simulation imports."""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from hydra.experimental.callback import Callback
from hydra.utils import get_method
from omegaconf import DictConfig, OmegaConf, open_dict


@contextmanager
def _runtime_config(config: DictConfig) -> Iterator[None]:
    hydra = HydraConfig.instance()
    original = hydra.cfg
    readonly = OmegaConf.is_readonly(config.hydra)
    try:
        hydra.set_config(config)
        yield
    finally:
        hydra.cfg = original
        OmegaConf.set_readonly(config.hydra, readonly)


class TrainingOutputGuard(Callback):
    """Check destinations before Hydra writes run or sweep metadata."""

    def __init__(self, validator: str) -> None:
        self._validate: Callable[[DictConfig, Path], bool] = get_method(validator)

    def _check(self, config: DictConfig, *, sweep: bool = False) -> tuple[Path, bool]:
        with _runtime_config(config):
            output = str(config.hydra.sweep.dir if sweep else config.hydra.run.dir)
            if sweep:
                output = os.path.join(output, str(config.hydra.sweep.subdir))
            destination = Path(output).absolute()
            allow_reuse = self._validate(config, destination)
            return destination, allow_reuse

    def on_run_start(self, config: DictConfig, **kwargs: object) -> None:
        try:
            self._check(config)
        except Exception as error:
            # Hydra otherwise turns callback exceptions into warnings and continues.
            raise SystemExit(str(error)) from error

    def on_multirun_start(self, config: DictConfig, **kwargs: object) -> None:
        from hydra._internal.core_plugins.basic_sweeper import BasicSweeper
        from hydra.core.override_parser.overrides_parser import OverridesParser

        try:
            # Populate the timestamp cache before composing individual sweep jobs.
            with _runtime_config(config):
                str(config.hydra.sweep.dir)
            loader = GlobalHydra.instance().config_loader()
            params = config.hydra.sweeper.get("params") or {}
            arguments = [f"{key}={value}" for key, value in params.items()]
            arguments.extend(config.hydra.overrides.task)
            overrides = OverridesParser.create(config_loader=loader).parse_overrides(arguments)
            jobs = BasicSweeper.split_arguments(overrides, max_batch_size=None)[0]
            destinations: set[Path] = set()
            for index, job_overrides in enumerate(jobs):
                job_config = loader.load_sweep_config(config, job_overrides)
                with open_dict(job_config.hydra.job):
                    job_config.hydra.job.id = index
                    job_config.hydra.job.num = index
                destination, allow_reuse = self._check(job_config, sweep=True)
                destination = destination.resolve()
                if destination in destinations and not allow_reuse:
                    raise ValueError(f"Multiple sweep jobs select {destination}. Choose a unique directory per job.")
                destinations.add(destination)
        except Exception as error:
            raise SystemExit(str(error)) from error


@contextmanager
def training_output_defaults(
    name: str,
    run_dir: str,
    sweep_dir: str,
    *,
    application_defaults: dict[str, str] | None = None,
    output_validator: str | None = None,
    write_metadata: bool = True,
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
    if not write_metadata:
        training_config.output_subdir = None
    if output_validator is not None:
        training_config.callbacks = {
            "agxcave_output_guard": {
                "_target_": "agxcave.agxrl.hydra_utils.TrainingOutputGuard",
                "validator": output_validator,
            },
            **training_config.callbacks,
        }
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
