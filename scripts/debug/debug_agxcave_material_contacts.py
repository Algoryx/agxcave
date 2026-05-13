"""Inspect humanoid floor/foot materials and AGX contact-material setup.

This script is intentionally read-only: it builds one AGXCave task instance and
prints the materials on the robot feet, configured floor assets, ground-like
rigid bodies, and the AGX contact material resolved between those materials.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from typing import Iterable

import agx
import gymnasium as gym

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.cli.hydra_cli_utils import add_hydra_args, build_hydra_argv


FOOT_HINTS = ("left_ankle_link", "right_ankle_link", "foot")
GROUND_HINTS = ("ground", "floor", "terrain")


def configure_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Print AGXCave humanoid foot/floor material and contact-material diagnostics."
    )
    parser.add_argument("--task", type=str, required=True, help="Name of the AGXCave task.")
    parser.add_argument("--render", action="store_true", help="Create a visible viewer while inspecting.")
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Optional zero-action env steps before printing contact forces/materials.",
    )
    parser.add_argument(
        "--show_all_bodies",
        action="store_true",
        help="Print every rigid body name. By default only foot/ground-like bodies are printed.",
    )
    add_hydra_args(parser)
    parser.add_argument(
        "agx_args",
        nargs=argparse.REMAINDER,
        help="Additional AGX arguments (use '--' to separate).",
    )
    return parser


def _safe_name(obj) -> str:
    if obj is None:
        return "<none>"
    get_name = getattr(obj, "getName", None)
    if callable(get_name):
        try:
            name = get_name()
            return name if name else "<unnamed>"
        except Exception as exc:  # pragma: no cover - AGX SWIG edge cases
            return f"<name-error:{type(exc).__name__}>"
    return repr(obj)


def _geometry_material_name(geom) -> str:
    get_material = getattr(geom, "getMaterial", None)
    if not callable(get_material):
        return "<no-getMaterial>"
    try:
        return _safe_name(get_material())
    except Exception as exc:  # pragma: no cover - AGX SWIG edge cases
        return f"<material-error:{type(exc).__name__}>"


def _body_geometries(body) -> list:
    get_geometries = getattr(body, "getGeometries", None)
    if not callable(get_geometries):
        return []
    try:
        return list(get_geometries())
    except TypeError:
        geoms = []
        idx = 0
        while True:
            try:
                geom = body.getGeometry(idx)
            except Exception:
                break
            if geom is None:
                break
            geoms.append(geom)
            idx += 1
        return geoms


def _body_materials(body) -> list[str]:
    names = []
    for geom in _body_geometries(body):
        names.append(_geometry_material_name(geom))
    return names


def _iter_sim_bodies(sim) -> list:
    get_bodies = getattr(sim, "getRigidBodies", None)
    if callable(get_bodies):
        try:
            return list(get_bodies())
        except Exception:
            pass
    return []


def _print_body_table(title: str, bodies: Iterable, show_all: bool = False) -> None:
    print(f"\n{title}")
    rows = []
    for body in bodies:
        name = _safe_name(body)
        lowered = name.lower()
        if not show_all and not any(hint in lowered for hint in (*FOOT_HINTS, *GROUND_HINTS)):
            continue
        materials = _body_materials(body)
        rows.append((name, materials))

    if not rows:
        print("  <none>")
        return

    for name, materials in sorted(rows):
        print(f"  {name}")
        if materials:
            for idx, material in enumerate(materials):
                print(f"    geom[{idx}] material={material}")
        else:
            print("    <no geometries>")


def _friction_coeff(cm, direction_name: str, direction_value) -> str:
    get_coeff = getattr(cm, "getFrictionCoefficient", None)
    if not callable(get_coeff):
        return f"{direction_name}=<no getter>"
    try:
        return f"{direction_name}={get_coeff(direction_value):.6g}"
    except Exception as exc:
        return f"{direction_name}=<error:{type(exc).__name__}>"


def _contact_material_summary(sim, mat_a, mat_b) -> str:
    if mat_a is None or mat_b is None:
        return "<missing material>"

    mgr = sim.getMaterialManager()
    cm = mgr.getContactMaterial(mat_a, mat_b)
    if cm is None:
        return "NO existing contact material"

    parts = ["found"]

    for attr_name in ("getRestitution", "getYoungsModulus", "getDamping"):
        fn = getattr(cm, attr_name, None)
        if callable(fn):
            try:
                parts.append(f"{attr_name[3:].lower()}={fn():.6g}")
            except Exception:
                pass

    parts.append(_friction_coeff(cm, "mu_primary", agx.ContactMaterial.PRIMARY_DIRECTION))
    parts.append(_friction_coeff(cm, "mu_secondary", agx.ContactMaterial.SECONDARY_DIRECTION))

    get_model = getattr(cm, "getFrictionModel", None)
    if callable(get_model):
        try:
            model = get_model()
            parts.append(f"friction_model={type(model).__name__ if model else '<none>'}")
            if model is not None:
                get_solve_type = getattr(model, "getSolveType", None)
                if callable(get_solve_type):
                    try:
                        parts.append(f"solve_type={get_solve_type()}")
                    except Exception:
                        pass
        except Exception as exc:
            parts.append(f"friction_model=<error:{type(exc).__name__}>")

    return ", ".join(parts)


def _material_from_first_geom(body):
    for geom in _body_geometries(body):
        get_material = getattr(geom, "getMaterial", None)
        if callable(get_material):
            mat = get_material()
            if mat is not None:
                return mat
    return None


def _find_bodies_by_hints(bodies: Iterable, hints: tuple[str, ...]) -> list:
    result = []
    for body in bodies:
        name = _safe_name(body).lower()
        if any(hint in name for hint in hints):
            result.append(body)
    return result


def _print_contact_pairs(sim, foot_bodies: list, ground_bodies: list) -> None:
    print("\nFoot-floor contact-material lookup")
    if not foot_bodies:
        print("  No foot-like bodies found.")
        return
    if not ground_bodies:
        print("  No ground/floor-like bodies found.")
        return

    seen = set()
    for foot in foot_bodies:
        foot_mat = _material_from_first_geom(foot)
        for ground in ground_bodies:
            ground_mat = _material_from_first_geom(ground)
            key = (_safe_name(foot_mat), _safe_name(ground_mat))
            if key in seen:
                continue
            seen.add(key)
            print(
                f"  {_safe_name(foot)} [{_safe_name(foot_mat)}] x "
                f"{_safe_name(ground)} [{_safe_name(ground_mat)}]"
            )
            print(f"    {_contact_material_summary(sim, foot_mat, ground_mat)}")


def _print_asset_materials(base_env) -> None:
    print("\nScene asset get_material() values")
    for asset_name, asset in sorted(base_env.scene.assets.items()):
        get_material = getattr(asset, "get_material", None)
        if not callable(get_material):
            continue

        refs = [None]
        if asset_name == "robot":
            refs.extend(["FootMaterial", "FloorMaterial", "tires", "tracks", "tool"])
        for ref in refs:
            try:
                mat = get_material(ref)
            except Exception as exc:
                print(f"  {asset_name}.get_material({ref!r}) -> <error:{type(exc).__name__}>")
                continue
            print(f"  {asset_name}.get_material({ref!r}) -> {_safe_name(mat)}")


def _print_live_contacts(base_env, foot_bodies: list) -> None:
    try:
        import agxCollide
    except Exception:
        return

    print("\nLive foot geometry contacts")
    if not foot_bodies:
        print("  No foot-like bodies found.")
        return

    for foot in foot_bodies:
        contacts = agxCollide.GeometryContactPtrVector()
        try:
            base_env.sim.getSpace().getGeometryContacts(contacts, foot)
        except Exception as exc:
            print(f"  {_safe_name(foot)}: <error:{type(exc).__name__}>")
            continue

        print(f"  {_safe_name(foot)}: {len(contacts)} contacts")
        for idx, contact in enumerate(contacts):
            try:
                g0 = contact.geometry(0)
                g1 = contact.geometry(1)
                rb0 = g0.getRigidBody()
                rb1 = g1.getRigidBody()
                print(
                    f"    contact[{idx}] "
                    f"{_safe_name(rb0)}[{_geometry_material_name(g0)}] x "
                    f"{_safe_name(rb1)}[{_geometry_material_name(g1)}]"
                )
            except Exception as exc:
                print(f"    contact[{idx}] <error:{type(exc).__name__}>")


def _run_debug(env_cfg, _agent_cfg, args_cli) -> None:
    env_cfg.sim.headless = not args_cli.render
    env_cfg.sim.render_mode = "human" if args_cli.render else None
    env_cfg.sim.enable_graphics = bool(args_cli.render)

    agx_args = list(args_cli.agx_args[1:]) if args_cli.agx_args else []
    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode=env_cfg.sim.render_mode,
        agx_args=agx_args,
    )
    base_env = env.unwrapped

    try:
        obs, _ = env.reset(seed=0)
        action = base_env.action_space.sample() * 0.0
        for _ in range(args_cli.steps):
            obs, *_ = env.step(action)

        sim_bodies = _iter_sim_bodies(base_env.sim)
        robot = base_env.scene.assets.get("robot")
        robot_bodies = list(getattr(robot, "_bodies", [])) if robot is not None else []
        asset_bodies = []
        for asset in base_env.scene.assets.values():
            body = getattr(asset, "body", None)
            if body is not None:
                asset_bodies.append(body)

        all_bodies = sim_bodies or [*robot_bodies, *asset_bodies]
        print(f"Task: {args_cli.task}")
        print(f"sim bodies discovered: {len(sim_bodies)}")
        print(f"robot bodies discovered: {len(robot_bodies)}")
        print(f"single-body scene assets discovered: {len(asset_bodies)}")

        _print_asset_materials(base_env)
        _print_body_table("Robot foot/ground-like bodies", robot_bodies, args_cli.show_all_bodies)
        _print_body_table("Scene single-body assets", asset_bodies, True)
        _print_body_table("Simulation foot/ground-like bodies", all_bodies, args_cli.show_all_bodies)

        foot_bodies = _find_bodies_by_hints(all_bodies, FOOT_HINTS)
        ground_bodies = _find_bodies_by_hints(all_bodies, GROUND_HINTS)
        _print_contact_pairs(base_env.sim, foot_bodies, ground_bodies)
        _print_live_contacts(base_env, foot_bodies)

        material_counts = defaultdict(int)
        for body in all_bodies:
            for material in _body_materials(body):
                material_counts[material] += 1
        print("\nMaterial usage counts")
        for name, count in sorted(material_counts.items()):
            print(f"  {name}: {count} geometries")
    finally:
        env.close()


def main(args_namespace: argparse.Namespace) -> None:
    original_argv = sys.argv.copy()
    sys.argv = [sys.argv[0]] + build_hydra_argv(args_namespace)
    try:
        @hydra_task_config(args_namespace.task, "sb3_cfg_entry_point")
        def _debug(env_cfg, agent_cfg):
            _run_debug(env_cfg, agent_cfg, args_namespace)

        _debug()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main(configure_parser().parse_args())
