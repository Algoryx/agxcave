from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

import numpy as np

from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpacePoseAction, TaskSpacePositionAction
from .mapping import Mapping
from .mapping_cfg import PoseMappingCfg, PositionMappingCfg

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .control_cfg import TeleoperationControlCfg


class TeleoperationControl(ABC):
    """Base class for teleoperation control."""

    def __init__(self, env: ManagerBasedEnv, cfg: TeleoperationControlCfg):
        self.cfg = cfg
        self._env = env

        self._is_enabled = False
        self._should_close = False
        self._should_terminate_episode = False

        self._initialize_mappings()

    def reset(self):
        self._should_terminate_episode = False

        for _, mapping in self._mappings:
            mapping.reset()

    def get_action(self):
        """Return current command vector."""

        values: list[float] = []
        for _, mapping in self._mappings:
            values.extend(mapping.values)
        return np.asarray(values, dtype=np.float32)

    def get_info(self) -> Sequence[str]:
        """Returns help information for display."""

        mapped_info = [(name, mapping.info) for name, mapping in self._mappings]
        reserved_info = self._get_reserved_info()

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

    def should_close(self) -> bool:
        """Returns True if the simulation should close."""

        return self._should_close

    def should_terminate_episode(self) -> bool:
        """Returns True if the episode should be terminated."""

        return self._should_terminate_episode

    def __str__(self) -> str:
        return "\n".join(self.get_info())

    def _initialize_mappings(self) -> None:
        """Filter, sort and initialize mappings."""

        action_term_names = self._env.action_manager.active_terms
        action_terms = [self._env.action_manager.get_term(name) for name in action_term_names]

        sorted_mappings: list[tuple[str, Mapping]] = []

        # Modifiers have no corresponding action, and therefore no sort order.
        for name, mapping_cfg in self.cfg.modifier_mappings.items():
            mapping = mapping_cfg.class_type(mapping_cfg, name)
            sorted_mappings.append((name, mapping))

        for action_term_name, action_term in zip(action_term_names, action_terms):
            action_names = action_term.action_names

            if action_names:
                # Find mappings by name.
                for action_name in action_names:
                    mapping_cfg = self.cfg.scalar_mappings.get(action_name)
                    if mapping_cfg is None:
                        raise RuntimeError(f"No joystick teleoperation specified for {action_term_name}.{action_name}")
                    mapping = mapping_cfg.class_type(mapping_cfg, action_name, action_term)
                    if mapping is None:
                        raise RuntimeError(f"No teleoperation specified for {action_term_name}.{action_name}")
                    sorted_mappings.append((action_name, mapping))

            else:
                # XXX: Find task space mapping by type.
                match action_term:
                    case TaskSpacePositionAction():
                        name_and_mapping_cfg = next(
                            (
                                name_and_mapping
                                for name_and_mapping in self.cfg.task_space_mappings.items()
                                if isinstance(name_and_mapping[1], PositionMappingCfg)
                            ),
                            None,
                        )
                    case TaskSpacePoseAction():
                        name_and_mapping_cfg = next(
                            (
                                name_and_mapping
                                for name_and_mapping in self.cfg.task_space_mappings.items()
                                if isinstance(name_and_mapping[1], PoseMappingCfg)
                            ),
                            None,
                        )
                    case _:
                        raise NotImplementedError(
                            f"Joystick teleoperation not implemented for {action_term_name} of type {type(action_term)}"
                        )

                if name_and_mapping_cfg is None:
                    raise RuntimeError(f"Missing teleoperation mapping for {action_term_name}")
                name, mapping_cfg = name_and_mapping_cfg
                mapping = mapping_cfg.class_type(mapping_cfg, name, action_term)
                sorted_mappings.append((name, mapping))

        self._mappings = sorted_mappings

    @abstractmethod
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        """Returns help information about reserved mappings for display."""

        raise NotImplementedError()
