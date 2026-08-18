from __future__ import annotations

from typing import Any

import agx
import agxSDK
import agxTerrain

def __getattr__(name: str) -> Any: ...

class Environment:
    @staticmethod
    def getOrCreate(simulation: agxSDK.Simulation) -> Environment: ...
    def add(self, obj: agx.RigidBody | agxTerrain.Terrain | Lidar) -> bool: ...
    def __getattr__(self, name: str) -> Any: ...

class RtOutput:
    XYZ_VEC3_F32: int
    INTENSITY_F32: int

class RtOutputVec4f:
    def add(self, value: int) -> None: ...
    def __getattr__(self, name: str) -> Any: ...

class Lidar:
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def __getattr__(self, name: str) -> Any: ...

class LidarModel:
    def __getattr__(self, name: str) -> Any: ...
