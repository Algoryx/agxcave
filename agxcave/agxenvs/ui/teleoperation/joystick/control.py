from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

import numpy as np

from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpacePositionAction
from ..control import TeleoperationControl
from .buttons import BUTTON_NAMES, CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON
from .mapping import JoystickMapping
from .mapping_cfg import JoystickPositionMappingCfg

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .control_cfg import JoystickControlCfg

# Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on macos
_pygame = None
def _load_pygame():
    global _pygame
    if _pygame is None:
        import pygame

        _pygame = pygame
    return _pygame


class JoystickControl(TeleoperationControl):
    """Human control with a joystick using state-based polling."""

    @override
    def __init__(self, env: ManagerBasedEnv, cfg: JoystickControlCfg):
        super().__init__(env, cfg)

        self.cfg: JoystickControlCfg

    @override
    def _initialize_impl(self) -> None:
        pygame = _load_pygame()
        pygame.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected - please connect a controller.")
        self._human_on = True

        # Ensure joystick info is up-to-date before initialize mappings.
        pygame.event.pump()
        self._mappings = self._get_sorted_mappings()

    @override
    def reset(self) -> None:
        self._terminate_episode = False

    @override
    def get_action(self) -> np.ndarray:
        pygame = _load_pygame()
        for evt in pygame.event.get():
            if evt.type == pygame.QUIT:
                self._should_close = True
            elif evt.type == pygame.JOYBUTTONDOWN:
                if evt.button == CLOSE_BUTTON:
                    self._should_close = True
                elif evt.button == TERMINATE_EPISODE_BUTTON:
                    self._terminate_episode = True

        values: list[float] = []
        for _, mapping in self._mappings:
            values.extend(mapping.value)
        return np.asarray(values, dtype=np.float32)

    def should_terminate_episode(self) -> bool:
        return self._terminate_episode

    def get_info(self) -> Sequence[str]:
        """Returns help information for display."""

        lines = ["Joystick Control", "-" * 50]
        for name, mapping in self._mappings:
            lines.append(f"{name:<15s} | {mapping.info}")
        lines.append("-" * 50)
        lines.append(f"{BUTTON_NAMES[TERMINATE_EPISODE_BUTTON]} (button {TERMINATE_EPISODE_BUTTON}): Terminate episode")
        lines.append(f"{BUTTON_NAMES[CLOSE_BUTTON]} (button {CLOSE_BUTTON}): Close application")
        return lines

    def __str__(self) -> str:
        return "\n".join(self.get_info())

    def _get_sorted_mappings(self) -> list[tuple[str, JoystickMapping]]:
        action_term_names = self._env.action_manager.active_terms
        action_terms = [self._env.action_manager.get_term(name) for name in action_term_names]

        sorted_mappings: list[tuple[str, JoystickMapping]] = []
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
                                if isinstance(name_and_mapping[1], JoystickPositionMappingCfg)
                            ),
                            None,
                        )
                        if name_and_mapping_cfg is None:
                            raise RuntimeError(f"Missing teleoperation mapping for {action_term_name}")
                        name, mapping_cfg = name_and_mapping_cfg
                        mapping = mapping_cfg.class_type(mapping_cfg)
                        sorted_mappings.append((name, mapping))
                    case _:
                        raise NotImplementedError(
                            f"Joystick teleoperation not implemented for {action_term_name} of type {type(action_term)}"
                        )

        return sorted_mappings
