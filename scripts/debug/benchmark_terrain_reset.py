"""Compare full/guarded reset work and shared convergence on actual terrain grids.

Run after sourcing AGX, for example:
    NUMBA_NUM_THREADS=1 uv run python scripts/debug/benchmark_terrain_reset.py --suite --output /tmp/terrain-reset-review.json

Each case runs in a fresh process. Timings exclude state hashing and deliberate
cache hardening; they include terrain reset and scene-owned relaxation. This is
a terrain-only benchmark, not an estimate of complete training throughput.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def run_case(args: argparse.Namespace) -> dict:
    import agx
    import numpy as np

    from agxcave.agxenvs.relaxation_cfg import ResetRelaxationCfg
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
    from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
    from agxcave.agxenvs.terrains.heightfield_recipes_cfg import AndSetDifficulty, CombinedHeightfieldRecipeCfg
    from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
    from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
    from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg, TerrainRelaxationCfg
    from agxcave.agxenvs.utils.configclass import configclass

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        viewer = None
        reset_relaxation = ResetRelaxationCfg(max_steps=200, stable_steps=2)
        terrain: DeformableTerrainCfg = DeformableTerrainCfg(
            num_elements_x=args.grid,
            num_elements_y=args.grid,
            element_size=args.spacing,
            soil_particle_size_scaling=args.particle_scale,
            max_depth=1.0,
            terrain_material="sand_1",
            initial_compaction=0.85,
            initial_compaction_depth=0.10,
            seed=123,
            regenerate_each_episode=True,
            reset_avalanche_mode=args.mode,
            relaxation=TerrainRelaxationCfg(enabled=True),
            heightfield=HeightfieldGeneratorCfg(
                recipe=CombinedHeightfieldRecipeCfg(
                    children=[
                        [
                            (
                                "Octaves",
                                {
                                    "num_octaves": 3,
                                    "start": 2.0,
                                    "persistence": 0.6,
                                    "amplitude_start": 0.03,
                                    "random_amp": 0.0,
                                    "random_sign": False,
                                },
                            ),
                            ("WeightedSum", {}),
                        ],
                        AndSetDifficulty(difficulty=args.difficulty),
                    ]
                )
            ),
        )

    ctx = SimulationContext(SimulationCfg(headless=True, render_interval=0, num_threads=1), agx_args=[])
    scene = None
    try:
        start = time.perf_counter()
        scene = InteractiveScene(SceneCfg(), ctx)
        construction_s = time.perf_counter() - start
        terrain = scene.terrain
        assert isinstance(terrain, DeformableTerrain)
        resets = []
        for iteration in range(3):
            if iteration == 2:
                native = terrain.terrain
                native.getTerrainGridControl().setSurfaceCompactionToDepth(
                    agx.Vec2i64(args.grid // 2, args.grid // 2), 1.2, 0.10
                )
                native.triggerForceAvalancheAll()
                ctx.step(render=False)
            start = time.perf_counter()
            scene.reset()
            queued_s = time.perf_counter() - start
            relaxation = scene.post_reset_relaxation()
            total_s = time.perf_counter() - start
            assert relaxation.stable
            assert terrain.last_reset_avalanche is not None
            state_start = time.perf_counter()
            heights = terrain._surface_heights().copy()
            cache = np.fromiter(
                (
                    terrain.terrain.getTanReposeAngle(agx.Vec2i64(x, y))
                    for x in range(args.grid)
                    for y in range(args.grid)
                ),
                dtype=np.float64,
                count=args.grid**2,
            )
            resets.append(
                dict(
                    label=("first", "repeated", "after_hardening")[iteration],
                    reset_s=queued_s,
                    total_s=total_s,
                    relaxation=asdict(relaxation),
                    queue=asdict(terrain.last_reset_avalanche),
                    heights_sha256=hashlib.sha256(heights.tobytes()).hexdigest(),
                    repose_sha256=hashlib.sha256(cache.tobytes()).hexdigest(),
                    solid_mass=terrain.terrain.calculateTotalSolidMass(),
                    particles=terrain.terrain.getNumSoilParticles(),
                    diagnostic_s=time.perf_counter() - state_start,
                )
            )
        return dict(
            agx_version=agx.agxGetVersion(),
            mode=args.mode,
            grid=args.grid,
            spacing=args.spacing,
            particle_scale=args.particle_scale,
            difficulty=args.difficulty,
            construction_s=construction_s,
            resets=resets,
        )
    finally:
        if scene is not None:
            scene.close()
        ctx.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--mode", choices=("full", "guarded"), default="full")
    parser.add_argument("--grid", type=int, default=751)
    parser.add_argument("--spacing", type=float, default=0.08)
    parser.add_argument("--particle-scale", type=float, default=1.0)
    parser.add_argument("--difficulty", type=float, default=5.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.suite:
        result = run_case(args)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cases = []
        for grid, spacing, scale in ((751, 0.08, 1.0), (801, 0.02, 0.5)):
            for difficulty in (0.0, 5.0):
                paired = []
                for mode in ("full", "guarded"):
                    path = args.output.with_name(f"{args.output.stem}_{grid}_d{difficulty}_{mode}.json")
                    command = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--mode",
                        mode,
                        "--grid",
                        str(grid),
                        "--spacing",
                        str(spacing),
                        "--particle-scale",
                        str(scale),
                        "--difficulty",
                        str(difficulty),
                        "--output",
                        str(path),
                    ]
                    subprocess.run(command, check=True, env=os.environ.copy())
                    paired.append(json.loads(path.read_text()))
                for full, guarded in zip(paired[0]["resets"], paired[1]["resets"], strict=True):
                    for key in ("heights_sha256", "repose_sha256", "solid_mass", "particles"):
                        assert full[key] == guarded[key], (grid, difficulty, full["label"], key)
                cases.extend(paired)
                print(f"Matched full/guarded native state: grid={grid}, difficulty={difficulty}", flush=True)
        result = dict(cases=cases, paired_native_states_equal=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
