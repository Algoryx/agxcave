# Karam Daaboul | daaboul@fzi.de

class TeleopDeviceBase:
    """Base class with the same template pattern used in AssetBase."""

    def __init__(self, cfg, app=None):
        self.cfg = cfg
        self.app = app
        self._should_close = False
        self._human_on = False
        self._initialize_impl()       # ← mirror AssetBase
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

    def print_info(self):                          # on-screen help
        pass

    def get_info(self):
        return ['']