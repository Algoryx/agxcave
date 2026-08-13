# INTERNAL DEBUG SCRIPT - NOT A PUBLIC ENTRY POINT.
# Minimal scene to check that the Unitree H1 asset spawns under gravity on flat ground.

import argparse
import os
import sys


DEBUG_ENV_PREFIX = "UNITREE_H1_SPAWN_"


def _debug_env_name(name: str) -> str:
    return f"{DEBUG_ENV_PREFIX}{name.upper()}"


def _resolve_bool_debug_arg(name: str, parsed_value: bool) -> bool:
    env_name = _debug_env_name(name)
    if parsed_value:
        os.environ[env_name] = "1"
    return os.environ.get(env_name) == "1"


def _resolve_float_debug_arg(name: str, parsed_value: float, default: float) -> float:
    env_name = _debug_env_name(name)
    if parsed_value != default:
        os.environ[env_name] = str(parsed_value)
    return float(os.environ.get(env_name, parsed_value))


def _parse_debug_args() -> argparse.Namespace:
    original_argv = sys.argv[:]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--freeze-robot",
        action="store_true",
        help="Spawn the robot as static bodies. Useful to inspect the visual/collision pose before dynamics.",
    )
    parser.add_argument(
        "--disable-controllers",
        action="store_true",
        help="Remove the joint controller step listener after initialization to isolate passive physics/contact behavior.",
    )
    parser.add_argument(
        "--disable-ground",
        action="store_true",
        help="Do not create the Python ground. Useful to isolate internal robot dynamics from ground contact.",
    )
    parser.add_argument(
        "--controller-gain-scale",
        type=float,
        default=1.0,
        help="Scale all configured joint controller stiffness/damping values for this smoke test only.",
    )
    parser.add_argument(
        "--skip-joint-positions",
        action="store_true",
        help="Do not apply Python joint_pos reconfiguration. Uses the OpenPLX initial angles only.",
    )
    parser.add_argument(
        "--skip-reset",
        action="store_true",
        help="Do not call robot.reset() after construction. Useful to isolate reset/reconfiguration issues.",
    )
    parser.add_argument(
        "--disable-gravity",
        action="store_true",
        help="Set gravity to zero. If the robot still explodes, the issue is internal rather than falling/contact.",
    )
    args, remaining = parser.parse_known_args()
    args.original_argv = original_argv
    args.freeze_robot = _resolve_bool_debug_arg("freeze_robot", args.freeze_robot)
    args.disable_controllers = _resolve_bool_debug_arg("disable_controllers", args.disable_controllers)
    args.disable_ground = _resolve_bool_debug_arg("disable_ground", args.disable_ground)
    args.skip_joint_positions = _resolve_bool_debug_arg("skip_joint_positions", args.skip_joint_positions)
    args.skip_reset = _resolve_bool_debug_arg("skip_reset", args.skip_reset)
    args.disable_gravity = _resolve_bool_debug_arg("disable_gravity", args.disable_gravity)
    args.controller_gain_scale = _resolve_float_debug_arg(
        "controller_gain_scale",
        args.controller_gain_scale,
        1.0,
    )
    sys.argv = [sys.argv[0], *remaining]
    return args


DEBUG_ARGS = _parse_debug_args()

import agx
import agxCollide
import agxOSG
import agxRender
import agxSDK
from agxPythonModules.utils.callbacks import StepEventCallback as sec
from agxPythonModules.utils.environment import application, init_app, root, simulation

from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_CFG
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialParametersCfg
from agxcave.agxenvs.scene.materials.material import set_material_parameters_from_cfg


GROUND_SIZE_XY = 20.0
GROUND_THICKNESS = 0.05
GROUND_TOP_Z = 0.0
FLOOR_MATERIAL_NAME = "UnitreeH1.FloorMaterial"
FOOT_MATERIAL_NAME = "UnitreeH1.FootMaterial"


def _print_debug_args() -> None:
    print(
        "[unitree_h1_spawn] debug args: "
        f"disable_gravity={DEBUG_ARGS.disable_gravity} "
        f"disable_controllers={DEBUG_ARGS.disable_controllers} "
        f"disable_ground={DEBUG_ARGS.disable_ground} "
        f"freeze_robot={DEBUG_ARGS.freeze_robot} "
        f"skip_joint_positions={DEBUG_ARGS.skip_joint_positions} "
        f"skip_reset={DEBUG_ARGS.skip_reset} "
        f"controller_gain_scale={DEBUG_ARGS.controller_gain_scale}"
    )
    print(f"[unitree_h1_spawn] original argv: {DEBUG_ARGS.original_argv[1:]}")
    print(f"[unitree_h1_spawn] argv passed to AGX app: {sys.argv[1:]}")
    print(
        "[unitree_h1_spawn] debug env: "
        f"disable_gravity={os.environ.get(_debug_env_name('disable_gravity'))} "
        f"disable_controllers={os.environ.get(_debug_env_name('disable_controllers'))} "
        f"disable_ground={os.environ.get(_debug_env_name('disable_ground'))} "
        f"skip_joint_positions={os.environ.get(_debug_env_name('skip_joint_positions'))} "
        f"skip_reset={os.environ.get(_debug_env_name('skip_reset'))}"
    )


def _set_gravity_from_debug_args() -> None:
    gravity_z = 0.0 if DEBUG_ARGS.disable_gravity else -9.81
    simulation().setUniformGravity(agx.Vec3(0.0, 0.0, gravity_z))
    gravity = simulation().getUniformGravity()
    print(
        "[unitree_h1_spawn] gravity set to "
        f"({gravity.x():.3f}, {gravity.y():.3f}, {gravity.z():.3f})"
    )


def _create_ground() -> tuple[agx.RigidBody, agx.Material]:
    floor_material = agx.Material(FLOOR_MATERIAL_NAME)
    floor_material.getBulkMaterial().setDensity(1000.0)

    ground_shape = agxCollide.Box(GROUND_SIZE_XY * 0.5, GROUND_SIZE_XY * 0.5, GROUND_THICKNESS * 0.5)
    ground_geometry = agxCollide.Geometry(ground_shape)
    ground_geometry.setMaterial(floor_material)

    ground = agx.RigidBody(ground_geometry)
    ground.setName("ground")
    ground.setMotionControl(agx.RigidBody.STATIC)
    ground.setPosition(agx.Vec3(0.0, 0.0, GROUND_TOP_Z - GROUND_THICKNESS * 0.5))
    simulation().add(ground)

    node = agxOSG.createVisual(ground, root())
    agxOSG.setDiffuseColor(node, agx.Vec4f(0.58, 0.52, 0.42, 1.0))

    return ground, floor_material


def _scale_controller_gains(robot_cfg) -> None:
    scale = DEBUG_ARGS.controller_gain_scale
    if scale == 1.0:
        return

    print(f"[unitree_h1_spawn] scaling controller gains by {scale}")
    robot_cfg.controllers = {name: cfg.copy() for name, cfg in robot_cfg.controllers.items()}
    for controller_cfg in robot_cfg.controllers.values():
        if controller_cfg.stiffness is not None:
            controller_cfg.stiffness *= scale
        if controller_cfg.damping is not None:
            controller_cfg.damping *= scale


def _iter_robot_bodies(robot):
    def _iter_bodies_in_assembly(assembly: agxSDK.Assembly):
        for body in assembly.getRigidBodies():
            yield body
        for child_assembly in assembly.getAssemblies():
            yield from _iter_bodies_in_assembly(child_assembly)

    yield from _iter_bodies_in_assembly(robot.assembly)


def _set_robot_motion_control(robot, motion_control: int) -> None:
    body_count = 0
    for body in _iter_robot_bodies(robot):
        body.setMotionControl(motion_control)
        body.setVelocity(agx.Vec3())
        body.setAngularVelocity(agx.Vec3())
        body_count += 1

    print(f"[unitree_h1_spawn] set motion_control={motion_control} on {body_count} robot bodies")


def _print_robot_summary(robot) -> None:
    bodies = list(_iter_robot_bodies(robot))
    geometry_count = 0
    collision_geometry_count = 0
    min_body_z = None
    max_body_z = None

    for body in bodies:
        z = body.getPosition().z()
        min_body_z = z if min_body_z is None else min(min_body_z, z)
        max_body_z = z if max_body_z is None else max(max_body_z, z)
        for geometry in body.getGeometries():
            geometry_count += 1
            if geometry.getEnableCollisions():
                collision_geometry_count += 1

    print(
        "[unitree_h1_spawn] robot summary: "
        f"bodies={len(bodies)} "
        f"geometries={geometry_count} "
        f"collision_geometries={collision_geometry_count} "
        f"body_z_range=({min_body_z:.3f}, {max_body_z:.3f})"
    )

    for body_name in ("pelvis", "left_ankle_link", "right_ankle_link"):
        body = robot.assembly.getRigidBody(body_name)
        if body is None:
            print(f"[unitree_h1_spawn] body not found: {body_name}")
            continue
        pos = body.getPosition()
        body_geometry_count = sum(1 for _ in body.getGeometries())
        print(
            "[unitree_h1_spawn] "
            f"{body_name} pos=({pos.x():.3f}, {pos.y():.3f}, {pos.z():.3f}) "
            f"geometries={body_geometry_count}"
        )


def _disable_joint_controllers(robot) -> None:
    controller_count = len(robot.joint_interface.controllers)
    robot.joint_interface.controllers.clear()
    simulation().remove(robot.joint_interface)
    print(f"[unitree_h1_spawn] joint controllers disabled: cleared {controller_count} controllers")


def _configure_foot_ground_contact(robot, floor_material: agx.Material) -> None:
    contact_material = simulation().getMaterialManager().getOrCreateContactMaterial(
        robot.get_material(FOOT_MATERIAL_NAME),
        floor_material,
    )
    set_material_parameters_from_cfg(
        ContactMaterialParametersCfg(
            damping=0.075,
            youngs_modulus=2.0e8,
            restitution=0.0,
            tangential_restitution=0.0,
            friction_coefficient=0.6,
            surface_viscosity=1.0e-5,
            use_contact_area_approach=False,
            impact_compliance=0.0,
        ),
        contact_material,
    )


def build_scene() -> None:
    _print_debug_args()
    _set_gravity_from_debug_args()

    robot_cfg = UNITREE_H1_CFG.copy()
    if DEBUG_ARGS.skip_joint_positions:
        robot_cfg.init_state = robot_cfg.init_state.copy()
        robot_cfg.init_state.joint_pos = None
        print("[unitree_h1_spawn] Python joint_pos initialization disabled")
    _scale_controller_gains(robot_cfg)
    robot = robot_cfg.class_type(robot_cfg)
    if DEBUG_ARGS.disable_ground:
        print("[unitree_h1_spawn] Python ground creation disabled")
    else:
        _, floor_material = _create_ground()
        _configure_foot_ground_contact(robot, floor_material)
    if not DEBUG_ARGS.skip_reset:
        robot.reset()
        print("[unitree_h1_spawn] robot.reset() completed")
    else:
        print("[unitree_h1_spawn] robot.reset() skipped")

    _set_gravity_from_debug_args()

    if DEBUG_ARGS.disable_controllers:
        _disable_joint_controllers(robot)

    _print_robot_summary(robot)

    if DEBUG_ARGS.freeze_robot:
        _set_robot_motion_control(robot, agx.RigidBody.STATIC)
        print("[unitree_h1_spawn] robot bodies frozen as static")

    last_print_time = [-1.0]

    def _print_pelvis_pose(t: float) -> bool:
        if t - last_print_time[0] >= 1.0:
            last_print_time[0] = t
            pos = robot.ref_body.getPosition()
            vel = robot.ref_body.getVelocity()
            print(
                "[unitree_h1_spawn] "
                f"t={t:.2f}s "
                f"pelvis_pos=({pos.x():.3f}, {pos.y():.3f}, {pos.z():.3f}) "
                f"pelvis_speed={vel.length():.3f}"
            )
        return False

    sec.postCallback(_print_pelvis_pose)

    application().getSceneDecorator().setBackgroundColor(agxRender.Color.LightSkyBlue().asVec4f())


def setup_camera(app: agxOSG.ExampleApplication) -> None:
    camera_data = app.getCameraData()
    camera_data.eye = agx.Vec3(4.5, -6.0, 2.8)
    camera_data.center = agx.Vec3(0.0, 0.0, 1.0)
    camera_data.up = agx.Vec3(0.0, 0.0, 1.0)
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 500.0
    app.applyCameraData(camera_data)


if __name__ == "__main__":
    init_app(name=__name__, scenes=[(build_scene, "1")], onInitialized=setup_camera, autoStepping=True)
