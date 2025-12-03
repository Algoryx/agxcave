from __future__ import annotations

from typing import TYPE_CHECKING
from agxPythonModules.utils.environment import application
from agxcave.agxenvs.utils.teleoperation_utils import filter_teleoperation_by_actions

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv


class TeleopDeviceBase:
    """Base class with the same template pattern used in AssetBase."""

    def __init__(self, env: ManagerBasedEnv, cfg):
        self.cfg = filter_teleoperation_by_actions(env, cfg)
        env.cfg.teleoperation = self.cfg
        self._env = env
        self.app = application()

        self._should_close = False
        self._human_on = False
        self._terminate_episode: bool = False
        self._initialize_impl()
        self._setup_bindings()

    # ------------------------------------------------------------------
    # Template methods — subclasses override only what they need
    # ------------------------------------------------------------------
    def _initialize_impl(self):                    # like loading meshes
        """Open joystick / init pygame / bind keys, etc."""
        raise NotImplementedError

    def _setup_bindings(self):
        """Create UI text, callback helpers… (optional)."""
        pass

    # ------------------------------------------------------------------
    # Public API expected by TeleoperationManager
    # ------------------------------------------------------------------
    def reset(self):                               # clear state every episode
        raise NotImplementedError

    def get_action(self):
        raise NotImplementedError

    def human_enabled(self) -> bool:
        return self._human_on

    def should_close(self) -> bool:
        return self._should_close

    def should_terminate_episode(self) -> bool:
        """Check if episode termination was requested. Override in subclasses."""
        return False

    def get_info(self):
        return ['']
