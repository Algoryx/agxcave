from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Sequence

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from .mapping import ActionMapping, ScaleModifierMapping

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv

    from .control_cfg import TeleoperationControlCfg


@dataclass
class MappingContext:
    """Container for variables common to all mappings under the same control."""

    scale_factors: list[float] = field(default_factory=list)
    """To be set by modifiers. For reading, use `scaling` property instead."""

    @property
    def scaling(self):
        """Product of all scaling factors for continuous action mappings."""

        return math.prod(self.scale_factors, start=1.0)

    def reset(self):
        self.scale_factors = [1.0] * len(self.scale_factors)

    def register_scale_modifier(self) -> int:
        """Returns a new list index that should be handled by the modifier."""

        num_modifiers = len(self.scale_factors)
        self.scale_factors.append(1.0)
        return num_modifiers


class TeleoperationControl(ABC):
    """Base class for teleoperation control.

    The control class is responsible for interfacing with all mappings,
    instantiating them, reading from them, etc.
    """

    cfg: TeleoperationControlCfg
    _context: MappingContext

    def __init__(self, env: ManagerBasedEnv, cfg: TeleoperationControlCfg) -> None:
        self.cfg = cfg
        self._env = env

        self._is_enabled = False
        self._should_close = False
        self._should_terminate_episode = False
        self._is_paused = False
        self._was_pause_pressed = False

        self._context = self._create_context()
        self._create_mappings()
        # Native callbacks keep working when physics and simulation callbacks stop.
        if self.cfg.pause_key is not None:
            KeyboardCallback.bind(
                name="pause_simulation",
                key=self.cfg.pause_key.value,
                callback=self._on_pause,
                mode=KeyboardCallback.Mode.NATIVE,
            )

    def reset(self):
        self._should_terminate_episode = False
        self._is_paused = False

        self._context.reset()
        for _, mapping in (*self._action_mappings, *self._modifier_mappings):
            mapping.reset()

    def get_action(self):
        """Return current command vector.

        Should be extended by polling-based device subclasses to handle the
        reserved mappings.
        """

        # Update modifiers before reading action mappings.
        for _, mapping in self._modifier_mappings:
            mapping.update()

        values: list[float] = []
        for _, mapping in self._action_mappings:
            mapping.update()
            values.extend(mapping.values)
        return np.asarray(values, dtype=np.float32)

    def get_info(self) -> Sequence[str]:
        """Returns help information for display.

        Returns information for both reserved and user-defined mappings.
        """

        action_mappings_info = [(name, mapping.info) for name, mapping in self._action_mappings]
        modifier_mappings_info = [(name, mapping.info) for name, mapping in self._modifier_mappings]
        mapped_info = action_mappings_info + modifier_mappings_info
        reserved_info = self._get_reserved_info()
        if self.cfg.pause_key is not None:
            reserved_info = [
                *reserved_info,
                ("Resume simulation" if self._is_paused else "Pause simulation", self.cfg.pause_key.name),
            ]

        min_mapped_padding = max(len(name) for name, _ in mapped_info)
        min_reserved_padding = max(len(name) for name, _ in reserved_info)
        padding = max(min_mapped_padding, min_reserved_padding)

        mapped_lines = [f"{name:<{padding}} | {info}" for name, info in mapped_info]
        reserved_lines = [f"{name:<{padding}} | {info}" for name, info in reserved_info]

        divider_length = max(
            max(len(line) for line in mapped_lines),
            max(len(line) for line in reserved_lines),
        )
        divider = "-" * divider_length

        lines = [
            "Teleoperation",
            divider,
            *mapped_lines,
            divider,
            *reserved_lines,
        ]
        return lines

    def human_enabled(self) -> bool:
        """Returns True if teleoperation should override actions."""

        return self._is_enabled

    def is_paused(self) -> bool:
        """Whether physics and episode progression should stop while rendering continues."""
        return self._is_paused

    def _on_pause(self, event: KeyboardCallback.Data) -> None:
        if event.down and not self._was_pause_pressed:
            self._toggle_pause()
        self._was_pause_pressed = event.down

    def _toggle_pause(self) -> None:
        self._is_paused = not self._is_paused

    def should_close(self) -> bool:
        """Returns True if the simulation should close."""

        return self._should_close

    def should_terminate_episode(self) -> bool:
        """Returns True if the episode should be terminated."""

        return self._should_terminate_episode

    def __str__(self) -> str:
        return "\n".join(self.get_info())

    def _create_mappings(self) -> None:
        """Filter, sort and create mappings.

        Action mappings are only created for in-use actions. The action mappings
        are sorted in the same order as the actions they correspond to in order
        for the action vector to be overridden correctly.
        """

        action_term_names = self._env.action_manager.active_terms
        action_terms = [self._env.action_manager.get_term(name) for name in action_term_names]

        sorted_action_mappings: list[tuple[str, ActionMapping]] = []
        modifier_mappings: list[tuple[str, ScaleModifierMapping]] = []

        # Modifiers have no corresponding action, and therefore no sort order.
        for name, mapping_cfg in self.cfg.modifier_mappings.items():
            mapping = mapping_cfg.class_type(mapping_cfg, name, self._context)
            modifier_mappings.append((name, mapping))

        for action_term_name, action_term in zip(action_term_names, action_terms):
            action_names = action_term.action_names

            if action_names:
                # Find mappings by action name.
                for action_name in action_names:
                    mapping_cfg = self.cfg.action_mappings.get(action_name)
                    if mapping_cfg is None:
                        raise RuntimeError(f"No teleoperation mapping specified for {action_term_name}.{action_name}")
                    mapping = mapping_cfg.class_type(mapping_cfg, action_name, self._context, action_term)
                    sorted_action_mappings.append((action_name, mapping))
            else:
                # Find mapping by action term name.
                mapping_cfg = self.cfg.action_mappings.get(action_term_name)
                if mapping_cfg is None:
                    raise RuntimeError(f"No teleoperation mapping specified for {action_term_name}")
                mapping = mapping_cfg.class_type(mapping_cfg, action_term_name, self._context, action_term)
                sorted_action_mappings.append((action_term_name, mapping))

        self._action_mappings = sorted_action_mappings
        self._modifier_mappings = modifier_mappings

    @abstractmethod
    def _create_context(self) -> MappingContext:
        """Initializes the container for variables common to all mappings."""

        raise NotImplementedError()

    @abstractmethod
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        """Returns help information about reserved mappings for display."""

        raise NotImplementedError()
