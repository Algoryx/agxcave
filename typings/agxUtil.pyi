from __future__ import annotations

from typing import Any, overload

import agx
import agxCollide

def __getattr__(name: str) -> Any: ...
def convertAttenuationToDampingCoefficient(attenuation: float, stiffnessConstant: float, h: float) -> float: ...
def convertDampingCoefficientToAttenuation(dampingCoefficient: float, stiffnessConstant: float, h: float) -> float: ...
@overload
def createConvex(
    vertices: agx.Vec3Vector,
    transformation: agx.Matrix3x3 = ...,
    translation: agx.Vec3 = ...,
    /,
) -> agxCollide.Convex: ...
@overload
def createConvex(
    filename: str,
    transformation: agx.Matrix3x3 = ...,
    translation: agx.Vec3 = ...,
    /,
) -> agxCollide.Convex: ...
@overload
def createTrimesh(
    filename: str,
    trimeshOptions: int = ...,
    vertexRotateAndScale: agx.Matrix3x3 = ...,
    vertexTranslate: agx.Vec3 = ...,
    /,
) -> agxCollide.Trimesh: ...
@overload
def createTrimesh(
    vertices: agx.Vec3Vector,
    indices: agx.UInt32Vector,
    trimeshOptions: int = ...,
    vertexRotateAndScale: agx.Matrix3x3 = ...,
    vertexTranslate: agx.Vec3 = ...,
    /,
) -> agxCollide.Trimesh: ...
@overload
def createTrimesh(heightField: agxCollide.HeightField, /) -> agxCollide.Trimesh: ...
def createRenderData(
    filename: str,
    vertexRotateAndScale: agx.Matrix3x3 = ...,
    vertexTranslate: agx.Vec3 = ...,
    /,
) -> agxCollide.RenderData: ...
