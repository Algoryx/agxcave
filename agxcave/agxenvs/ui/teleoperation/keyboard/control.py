from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Sequence, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpacePositionAction

from ..control import TeleoperationControl
from .keys import CLOSE_KEY, TERMINATE_EPISODE_KEY, TOGGLE_HUMAN_KEY
from .mapping import KeyboardMapping
from .mapping_cfg import KeyboardPositionMappingCfg

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .control_cfg import KeyboardControlCfg


class KeyboardControl(TeleoperationControl):
    """Incremental scalar (e.g., joint) control through keyboard bindings."""

    @override
    def __init__(self, env: ManagerBasedEnv, cfg: KeyboardControlCfg):
        super().__init__(env, cfg)

        self.cfg: KeyboardControlCfg

    @override
    def _initialize_impl(self) -> None:
        """
        Set up key bindings and internal buffers.
        Called automatically from TeleopDeviceBase.__init__().
        """
        self._callbacks: dict[str, Callable] = {}
        self._terminate_episode = False
        self._terminate_pressed = False

        self._mappings = self._get_sorted_mappings()

        # Register callbacks for each mapped key.
        for name, mapping in self._mappings:
            mapping.bind_keys(mapping_name=name)

        # global shortcuts
        KeyboardCallback.bind(name="close_app", key=CLOSE_KEY, callback=self._on_close)
        KeyboardCallback.bind(
            name="toggle_human",
            key=TOGGLE_HUMAN_KEY,
            callback=self._on_toggle_human,
            mode=KeyboardCallback.Mode.NATIVE,
        )
        KeyboardCallback.bind(name="terminate_episode", key=TERMINATE_EPISODE_KEY, callback=self._on_terminate_episode)

    @override
    def reset(self) -> None:
        self._terminate_episode = False

    @override
    def get_action(self) -> np.ndarray:
        """Return current command vector."""
        values: list[float] = []
        for _, mapping in self._mappings:
            values.extend(mapping.value)
        return np.asarray(values, dtype=np.float32)

    def _on_close(self, evt) -> None:
        if evt.down:
            self._should_close = True

    def _on_toggle_human(self, evt) -> None:
        if evt.down:
            self._human_on = not self._human_on
            self.reset()  # avoid stale key states

    def _on_terminate_episode(self, evt) -> None:
        if evt.down and not self._terminate_pressed:
            self._terminate_episode = True
        self._terminate_pressed = evt.down

    def should_terminate_episode(self) -> bool:
        """Check if episode termination was requested."""
        return self._terminate_episode

    def add_callback(self, key: str, func: Callable) -> None:
        """Bind an extra callback to *key* (fires on key-down)."""

        def _cb(evt):
            if evt.down:
                func()

        self._callbacks[key] = func
        KeyboardCallback.bind(name=f"usercb_{key}", key=key, callback=_cb)

    def get_info(self) -> Sequence[str]:
        """Returns help information for display."""

        lines = ["Keyboard Control", "-" * 50]
        for name, mapping in self._mappings:
            lines.append(f"{name:<15s} | {mapping.info}")
        lines.append("-" * 50)
        lines.append(f"a: Toggle human on: {self._human_on}")
        lines.append("q: Close application")
        lines.append("t: Terminate episode")
        return lines

    def __str__(self) -> str:
        return "\n".join(self.get_info())

    def _get_sorted_mappings(self) -> list[tuple[str, KeyboardMapping]]:
        action_term_names = self._env.action_manager.active_terms
        action_terms = [self._env.action_manager.get_term(name) for name in action_term_names]

        sorted_mappings: list[tuple[str, KeyboardMapping]] = []
        for action_term_name, action_term in zip(action_term_names, action_terms):
            action_names = action_term.action_names

            if action_names:
                # Find mappings by name.
                for action_name in action_names:
                    mapping_cfg = self.cfg.scalar_mappings.get(action_name)
                    if mapping_cfg is None:
                        raise RuntimeError(f"No keyboard teleoperation specified for {action_term_name}.{action_name}")
                    mapping = mapping_cfg.class_type(mapping_cfg)
                    sorted_mappings.append((action_name, mapping))

            else:
                # XXX: Find task space mapping by type.
                match action_term:
                    case TaskSpacePositionAction():
                        name_and_mapping_cfg = next(
                            (
                                name_and_mapping
                                for name_and_mapping in self.cfg.position_mappings.items()
                                if isinstance(name_and_mapping[1], KeyboardPositionMappingCfg)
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
                            f"Keyboard teleoperation not implemented for {action_term_name} of type {type(action_term)}"
                        )

        return sorted_mappings
