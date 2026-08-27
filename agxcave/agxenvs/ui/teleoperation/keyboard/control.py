from __future__ import annotations
from typing import TYPE_CHECKING, Sequence, override

from agxPythonModules.utils.callbacks import KeyboardCallback

from ..control import TeleoperationControl
from .keys import CLOSE_KEY, TERMINATE_EPISODE_KEY, TOGGLE_ENABLED_KEY, get_key_name
from .mapping import KeyboardMappingMixin

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .control_cfg import KeyboardControlCfg


class KeyboardControl(TeleoperationControl):
    """Class for teleoperation with a keyboard."""

    def __init__(self, env: ManagerBasedEnv, cfg: KeyboardControlCfg):
        super().__init__(env, cfg)

        self._was_terminate_pressed = False

    @override
    def _initialize_mappings(self) -> None:
        super()._initialize_mappings()

        # Register callbacks for mapped keys.
        for name, mapping in self._mappings:
            assert isinstance(mapping, KeyboardMappingMixin)
            mapping.bind_keys(mapping_name=name)

        # Register callbacks for reserved keys.
        KeyboardCallback.bind(
            name="toggle_human",
            key=TOGGLE_ENABLED_KEY,
            callback=self._on_toggle_enabled,
            mode=KeyboardCallback.Mode.NATIVE,
        )
        KeyboardCallback.bind(name="close_app", key=CLOSE_KEY, callback=self._on_close)
        KeyboardCallback.bind(name="terminate_episode", key=TERMINATE_EPISODE_KEY, callback=self._on_terminate_episode)

    @override
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        toggle_key_name = get_key_name(TOGGLE_ENABLED_KEY) or "Invalid key"
        close_key_name = get_key_name(CLOSE_KEY) or "Invalid key"
        terminate_key_name = get_key_name(TERMINATE_EPISODE_KEY) or "Invalid key"
        return [
            (f"Toggle human {'off' if self._is_enabled else 'on'}", toggle_key_name),
            ("Close application", close_key_name),
            ("Terminate episode", terminate_key_name),
        ]

    def _on_toggle_enabled(self, event: KeyboardCallback.Data) -> None:
        if event.down:
            self._is_enabled = not self._is_enabled
            # Avoid stale key states.
            self.reset()

    def _on_close(self, evt) -> None:
        if evt.down:
            self._should_close = True

    def _on_terminate_episode(self, event: KeyboardCallback.Data) -> None:
        if event.down and not self._was_terminate_pressed:
            self._should_terminate_episode = True
        self._was_terminate_pressed = event.down
