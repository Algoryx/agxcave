from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence
from agxPythonModules.utils.environment import application

import numpy as np

from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpacePoseAction, TaskSpacePositionAction
from .mapping import TeleoperationMapping
from .mapping_cfg import TeleoperationPoseMappingCfg, TeleoperationPositionMappingCfg

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .control_cfg import TeleoperationControlCfg


class TeleoperationControl(ABC):
    """Base class for teleoperation control."""

    def __init__(self, env: ManagerBasedEnv, cfg: TeleoperationControlCfg):
        self.cfg = cfg
        env.cfg.teleoperation = self.cfg
        self._env = env
        self.app = application()

        self._should_close = False
        self._human_on = False
        self._terminate_episode: bool = False
        self._initialize_impl()
        self._initialize_mappings()
        self._setup_bindings()

    @abstractmethod
    def _initialize_impl(self):  # like loading meshes
        """Open joystick / init pygame / bind keys, etc."""
        raise NotImplementedError

    def _setup_bindings(self):
        """Create UI text, callback helpers… (optional)."""
        pass

    def reset(self):
        self._terminate_episode = False

        for _, mapping in self._mappings:
            mapping.reset()

    def get_action(self):
        """Return current command vector."""

        values: list[float] = []
        for _, mapping in self._mappings:
            values.extend(mapping.values)
        return np.asarray(values, dtype=np.float32)

        raise NotImplementedError()

    def human_enabled(self) -> bool:
        return self._human_on

    def should_close(self) -> bool:
        return self._should_close

    def should_terminate_episode(self) -> bool:
        """Check if episode termination was requested. Override in subclasses."""
        return False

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

    @abstractmethod
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        """Returns help information about reserved mappings."""

        raise NotImplementedError()

    def _initialize_mappings(self) -> None:
        """Filter, sort and initialize mappings."""

        action_term_names = self._env.action_manager.active_terms
        action_terms = [self._env.action_manager.get_term(name) for name in action_term_names]

        sorted_mappings: list[tuple[str, TeleoperationMapping]] = []

        # Modifiers have no corresponding action, and therefore no sort order.
        for name, mapping_cfg in self.cfg.modifier_mappings.items():
            mapping = mapping_cfg.class_type(mapping_cfg)
            sorted_mappings.append((name, mapping))

        for action_term_name, action_term in zip(action_term_names, action_terms):
            action_names = action_term.action_names

            if action_names:
                # Find mappings by name.
                for action_name in action_names:
                    mapping_cfg = self.cfg.scalar_mappings.get(action_name)
                    if mapping_cfg is None:
                        raise RuntimeError(f"No joystick teleoperation specified for {action_term_name}.{action_name}")
                    mapping = mapping_cfg.class_type(mapping_cfg)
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
                                for name_and_mapping in self.cfg.position_mappings.items()
                                if isinstance(name_and_mapping[1], TeleoperationPositionMappingCfg)
                            ),
                            None,
                        )
                    case TaskSpacePoseAction():
                        name_and_mapping_cfg = next(
                            (
                                name_and_mapping
                                for name_and_mapping in self.cfg.pose_mappings.items()
                                if isinstance(name_and_mapping[1], TeleoperationPoseMappingCfg)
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
                mapping = mapping_cfg.class_type(mapping_cfg)
                sorted_mappings.append((name, mapping))

        self._mappings = sorted_mappings
