from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, cast
import logging

import numpy as np

import agxSDK
from agxPythonModules.utils.environment import simulation

logger = logging.getLogger(__name__)


class DataLogger(agxSDK.StepEventListener):
    @dataclass(frozen=True, slots=True)
    class Entry:
        key: str
        value_fn: Callable[[], float | int | str | None]
        when: int = agxSDK.StepEventListener.POST_STEP

    def __init__(self, output_path: Path):
        super().__init__()
        simulation().add(self)
        self.setMask(agxSDK.StepEventListener.PRE_STEP | agxSDK.StepEventListener.POST_STEP)
        self._output_path = output_path
        self._entries: list[DataLogger.Entry] = []
        self._data: dict[str, list[float | int | str]] = {}
        self._static_fields: dict[str, float | int | str] = {}
        self._saved = False

    def add_entry(
        self,
        key: str,
        value_fn: Callable[[], float | int | str | None],
        when: int = agxSDK.StepEventListener.POST_STEP,
    ) -> None:
        self._entries.append(self.Entry(key=key, value_fn=value_fn, when=when))
        self._data.setdefault(key, [])

    def add_entries(
        self,
        entries: dict[str, Callable[[], float | int | str | None]],
        when: int = agxSDK.StepEventListener.POST_STEP,
    ) -> None:
        for key, value_fn in entries.items():
            self.add_entry(key, value_fn, when=when)

    def add_series_name(self, key: str, value: float | int | str) -> None:
        """Store a static label (e.g., joint name) associated with a logged series."""
        self._static_fields[key] = value

    def clear(self) -> None:
        self._entries.clear()
        self._data.clear()
        self._static_fields.clear()
        self._saved = False

    def pre(self, time):
        self._record(agxSDK.StepEventListener.PRE_STEP)

    def post(self, time):
        self._record(agxSDK.StepEventListener.POST_STEP)

    def _record(self, when: int) -> None:
        for entry in self._entries:
            if entry.when != when:
                continue
            value = entry.value_fn()
            if value is None:
                value = float("nan")
            self._data[entry.key].append(value)

    def save(self) -> None:
        if self._saved:
            return

        payload: dict[str, np.ndarray] = {}
        for key, values in self._data.items():
            payload[key] = np.array(values)
        for key, value in self._static_fields.items():
            payload[key] = np.array(value)
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self._output_path, allow_pickle = True, **payload)
        self._saved = True
        logger.info("DataLogger saved %d series to %s", len(payload), self._output_path)
