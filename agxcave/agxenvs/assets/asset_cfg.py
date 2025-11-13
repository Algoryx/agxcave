# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from typing import ClassVar
from pathlib import Path
from dataclasses import MISSING

from .mesh_object import MeshObject
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class AssetBaseCfg:
    """
    In real code this would include init_state, etc.
    """
    # must point to your Python class that spawns it
    class_type: type = MISSING

    name: str | None = None

    @configclass
    class InitialStateCfg:
        """
        In real code this would include init_state, etc.
        """
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0) 
        rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
        
    init_state: InitialStateCfg = InitialStateCfg() 


@configclass
class MeshObjectCfg(AssetBaseCfg):
    
    """Config for any convex-mesh rigid object."""
    mesh_file: str = MISSING 
    """Path to the .obj/.ply/.stl file defining this body."""

    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Per-axis scaling applied to the raw mesh."""

    density: float = 1000.0
    """Material density (kg/m³)."""

    class_type: type = MeshObject
    """Points the spawner to our MeshObject class."""

    color: tuple[float, float, float] = (0.7, 0.7, 0.7)
    """Diffuse color for the OSG visual (values 0–1)."""

    cm_frame_visual: bool = False
    """Visualize the center of mass frame """

@configclass
class ArticulationCfg(AssetBaseCfg):
    """
    Base config for ANY multi-body asset (robot, excavator, …).
    """

    # Related to the OpenPLX model.
    plx_bundle_name: ClassVar[str] = MISSING
    plx_model_name: ClassVar[str] = MISSING
    plx_model_path: ClassVar[Path] = MISSING
    # The signal interface defines if to use prismatics or hinges to control the joints where we
    # have a choice, as well as the control type e.g. velocity or effort
    plx_signal_interface_name: str = MISSING

    # joint names & defaults
    joint_names: list[str]                          = []
    init_joint_pos: dict[str, float]                = {}
    joint_position_limits: dict[str, tuple[float,float]] = {}
    joint_velocity_limits: dict[str, tuple[float,float]] = {}
    joint_force_limits: dict[str, tuple[float,float]] = {}

    # actuator parameters
    hinge_force_ranges: list[float]                 = []
    motor_inertia: list[float]                      = []
    gear_ratio: list[float]                         = []

    # physics tweaks
    disable_gravity: bool                           = False
