from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Sequence, override

from agxPythonModules.utils.callbacks import KeyboardCallback

from ..control import TeleoperationControl
from .keys import CLOSE_KEY, TERMINATE_EPISODE_KEY, TOGGLE_HUMAN_KEY, get_key_name
from .mapping import KeyboardMapping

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

    @override
    def reset(self) -> None:
        super().reset()

        for _, mapping in self._mappings:
            mapping.reset()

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

    @override
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        toggle_key_name = get_key_name(TOGGLE_HUMAN_KEY) or "Invalid key"
        close_key_name = get_key_name(CLOSE_KEY) or "Invalid key"
        terminate_key_name = get_key_name(TERMINATE_EPISODE_KEY) or "Invalid key"
        return [
            (f"Toggle human {'off' if self._human_on else 'on'}", toggle_key_name),
            ("Close application", close_key_name),
            ("Terminate episode", terminate_key_name),
        ]

    def __str__(self) -> str:
        return "\n".join(self.get_info())

    @override
    def _initialize_mappings(self) -> None:
        super()._initialize_mappings()

        assert all(isinstance(mapping, KeyboardMapping) for _, mapping in self._mappings)
        self._mappings: list[tuple[str, KeyboardMapping]]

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
