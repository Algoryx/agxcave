from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence, override

from agxPythonModules.utils.callbacks import KeyboardCallback

from ..control import MappingContext, TeleoperationControl
from .keys import CLOSE_KEY, RESERVED_KEYS, TERMINATE_EPISODE_KEY, TOGGLE_ENABLED_KEY, get_key_name

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .control_cfg import KeyboardControlCfg


@dataclass
class KeyboardMappingContext(MappingContext):
    _mapped_keys: set[str | int] = field(default_factory=set)

    def reserve_key(self, key: str | int) -> None:
        """Raises error if key is already in use, either reserved or mapped."""

        if key in RESERVED_KEYS:
            raise ValueError(f"Cannot map key '{get_key_name(key)}': key is reserved.")
        elif key in self._mapped_keys:
            raise ValueError(f"Cannot map key '{get_key_name(key)}': key is already mapped.")

        self._mapped_keys.add(key)


class KeyboardControl(TeleoperationControl["KeyboardControlCfg", KeyboardMappingContext]):
    """Class for teleoperation with a keyboard."""

    def __init__(self, env: ManagerBasedEnv, cfg: KeyboardControlCfg):
        super().__init__(env, cfg)

        self._was_terminate_pressed = False

    @override
    def _create_context(self) -> KeyboardMappingContext:
        return KeyboardMappingContext()

    @override
    def _create_mappings(self) -> None:
        super()._create_mappings()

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
        """Callback for the reserved toggle-enabled key."""

        if event.down:
            self._is_enabled = not self._is_enabled
            # Avoid stale key states.
            self.reset()

    def _on_close(self, evt) -> None:
        """Callback for the reserved close key."""

        if evt.down:
            self._should_close = True

    def _on_terminate_episode(self, event: KeyboardCallback.Data) -> None:
        """Callback for the reserved terminate episode key."""

        # Ensure button is released before triggering again.
        if event.down and not self._was_terminate_pressed:
            self._should_terminate_episode = True
        self._was_terminate_pressed = event.down
