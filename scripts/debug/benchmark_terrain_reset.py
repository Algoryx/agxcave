"""Measure forced reset evaluation and native avalanche readiness on actual grids.

Requires the AGX Python avalanche activity/queue APIs from AGX MR 4873.
Run after sourcing a compatible AGX build, for example:
    NUMBA_NUM_THREADS=1 uv run python scripts/debug/benchmark_terrain_reset.py --suite --output /tmp/terrain-reset-review.json

Each case runs in a fresh process. Timings include terrain reset and shared
relaxation, excluding diagnostics. This is not a training-throughput benchmark.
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

    from agxcave.agxenvs.relaxation_cfg import ResetRelaxationCfg
    from agxcave.agxenvs.sensors import HeightScanner
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
    from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
    from agxcave.agxenvs.terrains.heightfield_recipes_cfg import AndSetDifficulty, CombinedHeightfieldRecipeCfg
    from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
    from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
    from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg, TerrainRelaxationCfg
    from agxcave.agxenvs.utils.cleanup import CleanupStack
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

    with CleanupStack() as cleanup:
        ctx = SimulationContext(SimulationCfg(headless=True, render_interval=0, num_threads=1), agx_args=[])
        cleanup.callback(ctx.close)
        start = time.perf_counter()
        scene = InteractiveScene(SceneCfg(), ctx)
        cleanup.callback(scene.close)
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
            state_start = time.perf_counter()
            heights = HeightScanner._height_field_heights(terrain.height_field)
            resets.append(
                dict(
                    label=("first", "repeated", "after_hardening")[iteration],
                    reset_s=queued_s,
                    total_s=total_s,
                    relaxation=asdict(relaxation),
                    heights_sha256=hashlib.sha256(heights.tobytes()).hexdigest(),
                    solid_mass=terrain.terrain.calculateTotalSolidMass(),
                    particles=terrain.terrain.getNumSoilParticles(),
                    diagnostic_s=time.perf_counter() - state_start,
                )
            )
        return dict(
            agx_version=agx.agxGetVersion(),
            grid=args.grid,
            spacing=args.spacing,
            particle_scale=args.particle_scale,
            difficulty=args.difficulty,
            construction_s=construction_s,
            resets=resets,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="store_true")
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
                path = args.output.with_name(f"{args.output.stem}_{grid}_d{difficulty}.json")
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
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
                cases.append(json.loads(path.read_text()))
                print(f"Completed native reset case: grid={grid}, difficulty={difficulty}", flush=True)
        result = dict(cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
