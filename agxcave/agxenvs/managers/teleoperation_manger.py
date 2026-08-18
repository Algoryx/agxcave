# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

from typing import List, TYPE_CHECKING, Dict, Sequence
import torch
from prettytable import PrettyTable

from agxcave.agxenvs.managers.manager_base import ManagerBase
from agxcave.agxenvs.ui.teleoperation import KeyboardControlCfg, JoystickControlCfg
from agxcave.agxenvs.ui.teleoperation_registry import build_teleop
from agxcave.agxenvs.ui.teleoperation.control import TeleoperationControl
from agxcave.agxenvs.ui.teleoperation.control_cfg import TeleoperationDeviceCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class TeleoperationManager(ManagerBase):
    """
    Manager that instantiates one or more human-interface devices
    (keyboard, game-pad, …) and lets the *active* device override
    the agent's action vector during roll-out.
    """

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    def __init__(self, cfg: object, env: ManagerBasedEnv):
        # bookkeeping
        self._device_names: List[str] = []
        # TODO: Remove unused list.
        self._device_cfgs: List[TeleoperationDeviceCfg] = []
        self._devices: dict[str, TeleoperationControl] = {}
        self._active: str | None = None
        super().__init__(cfg, env)

    # ------------------------------------------------------------------ #
    # pretty print
    # ------------------------------------------------------------------ #
    def __str__(self) -> str:
        table = PrettyTable()
        table.title = "Registered Teleoperation Devices"
        table.field_names = ["Index", "Name", "Mode", "Active"]
        table.align["Name"] = "l"
        table.align["Mode"] = "l"
        for i, name in enumerate(self._device_names):
            dev = self._devices[name]
            mode = (
                "joystick"
                if isinstance(dev.cfg, JoystickControlCfg)
                else "keyboard"
                if isinstance(dev.cfg, KeyboardControlCfg)
                else "unknown"
            )
            table.add_row([i, name, mode, "OK" if name == self._active else ""])
        return "<TeleoperationManager>\n" + table.get_string() + "\n"

    # ------------------------------------------------------------------ #
    # Gym-style hooks
    # ------------------------------------------------------------------ #
    def reset(self) -> Dict:
        """Call once per episode."""
        info: dict = {}
        for device in self._devices.values():
            device.reset()
            info.update(keybind_info=device.get_info())
        return info

    def compute(self) -> tuple[torch.Tensor | None, dict]:
        """
        Poll the active device. The order is changed to:
        1. Get action (updates internal state and processes events).
        2. Print info (displays the newly updated state).
        3. Check for closing.
        """
        info: dict = {}
        for device in self._devices.values():
            info.update(keybind_info=device.get_info())

        action_tensor: torch.Tensor | None = None

        if self._active and self._env.app:
            dev = self._devices[self._active]

            # --- STEP 1: Get action and update state FIRST ---
            if dev.human_enabled():
                # Get the action from the device, which updates its internal values.
                action_np = dev.get_action()
                action_tensor = torch.as_tensor(action_np, device=self._env.device, dtype=torch.float32)
                info.update(
                    teleop_override=1,
                    teleop_device=self._active,
                    teleop_action=action_np,
                )
            else:
                # If not human-enabled, we still call get_action to process
                # events like closing the app, but we discard the action vector.
                dev.get_action()
                info["teleop_override"] = 0

            # --- STEP 2: Check if the user wants to close ---
            if dev.should_close():
                raise SystemExit(0)

            # --- STEP 3: Check if the user wants to terminate the episode ---
            if dev.should_terminate_episode():
                info["teleop_terminate_episode"] = True

        return action_tensor, info

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def set_active(self, name: str):
        if name not in self._devices:
            raise ValueError(f"Unknown tele-operation device: {name}")
        self._active = name

    # ------------------------------------------------------------------ #
    # Required abstract methods from ManagerBase
    # ------------------------------------------------------------------ #
    @property
    def active_terms(self) -> List[str]:
        return []

    def get_active_iterable_terms(self) -> Sequence[tuple[str, Sequence[float]]]:
        """Return iterable of (term_name, values) for a given env index."""
        return []

    # ------------------------------------------------------------------ #
    # internal – parse cfg & create devices
    # ------------------------------------------------------------------ #
    def _prepare_terms(self):
        """
        Looks inside the manager's config (e.g., your JoystickCfg) and finds
        the actual device configurations (like JoystickControlCfg).

        This SUCCEEDS with your current setup.
        """
        # 1) Iterate through the attributes of your config (e.g., JoystickCfg)
        manager_cfg_items = {k: v for k, v in self.cfg.__dict__.items() if not k.startswith("__")}

        # With your JoystickCfg, this loop will run once.
        # term_name will be "joytick_control"
        # term_cfg will be the instance of JoystickControlCfg
        for term_name, term_cfg in manager_cfg_items.items():
            # 2) We check the TYPE of the config object itself to determine the mode
            if isinstance(term_cfg, JoystickControlCfg):
                mode = "joystick"
            elif isinstance(term_cfg, KeyboardControlCfg):
                mode = "keyboard"
            else:
                # If it's not a known device config, we ignore it.
                continue

            # 3) We build the device.
            # The name is the attribute name: "joytick_control"
            # The config payload is the object itself: the JoystickControlCfg instance.
            device_name = term_name
            # TODO: Replace with use of class_type.
            device = build_teleop(self._env, mode, term_cfg)

            self._device_names.append(device_name)
            self._devices[device_name] = device

            if self._active is None:
                self.set_active(device_name)
