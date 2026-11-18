# Guarded avalanche reset review

## Changes and ownership

This branch replaces the H1-specific guarded_sand policy with an opt-in guarded
policy based on native material properties. The full native scan remains the
default. No current task enables guarding or terrain relaxation by default.

DeformableTerrain owns reset queueing, fallback decisions and native soil-state
inspection. TerrainBase owns height convergence and lifecycle hooks. The scene
registers enabled terrain alongside assets and uses the existing shared
ResetRelaxation implementation for stepping, consecutive stability, optional
participants, failure reporting and finalization. A typed lifecycle protocol
expresses the shared contract; terrain is not disguised as a robot asset.

ResetAvalancheResult remains a queue diagnostic. Readiness checks require an
actual physics step, stable heights, no native modified surface vertices and
bounded free-particle linear/angular motion. Enabling guarded resets requires
enabled terrain relaxation. Explicit scene-wide disabling or required=False can
still bypass gating, consistent with existing shared lifecycle semantics.

## Guard justification and scope

For the inspected AGX build, the native repose tangent is the tangent of friction
plus delta repose multiplied by max(2**(rate*max(0, compaction-1)), 1). Our height
reset clears old compaction before applying the configured initial state. With
initial compaction <=1, the multiplier is one independently of task, material
name or layer depth. The implementation retains conservative single-material,
swell-factor-one, nonnegative finite rate/error-threshold and valid-angle guards.
Authored slopes, unstable eight-neighbor geometry and unsupported states retain
the full scan. All stale eligible cached tangents are queued through AGX rather
than overwritten; locked-border treatment matches the native full-scan policy.

The swell-factor restriction is intentionally retained instead of claiming
support for all materials. Native cache/scaling semantics still require review
and release-specific revalidation. This is not a substitute for a future native
bulk cache-refresh API.

## Native benchmark, 18 November 2026

Terrain-only, headless, one AGX/Numba/BLAS thread. Each full/guarded case ran in a
fresh process, with seed 123, sand_1, compaction .85 in the top .10m, depth 1m,
regenerated terrain and the H1 noise recipe. The table entries are seconds for
reset plus shared relaxation. Each phase has one observation per case, not a
statistical performance estimate. Construction and diagnostic snapshots are
excluded from these reset timings and recorded separately in JSON.

| Grid / spacing / particle scale | Difficulty | Policy | First reset | Repeated reset | After hardening |
| --- | ---: | --- | ---: | ---: | ---: |
| 751 / 0.08 / 1.0 | 0 | full | 5.666 | 5.883 | 5.791 |
| 751 / 0.08 / 1.0 | 0 | guarded | 6.604 | 1.415 | 1.470 |
| 751 / 0.08 / 1.0 | 5 | full | 4.163 | 4.085 | 4.130 |
| 751 / 0.08 / 1.0 | 5 | guarded | 5.108 | 1.560 | 1.582 |
| 801 / 0.02 / 0.5 | 0 | full | 6.762 | 6.216 | 6.029 |
| 801 / 0.02 / 0.5 | 0 | guarded | 7.098 | 2.615 | 2.654 |
| 801 / 0.02 / 0.5 | 5 | full | 5.340 | 5.338 | 5.074 |
| 801 / 0.02 / 0.5 | 5 | guarded | 6.742 | 2.676 | 2.660 |

All four paired cases match exactly across all three phases for height hashes,
every cached repose tangent, total solid mass and particle counts. Before the
third reset a central column is hardened to 1.2 and native processing updates its
cache. Guarding queues the stale column when restoring the authored loose state.
Every phase completes shared relaxation successfully in two or three simulation
steps, including two consecutive stable statuses. Warm zero-column queues still step
physics and do not bypass convergence.

The first guarded reset queues the full grid and can be slower. Warm gains do
not imply an initial-load improvement or a complete training speedup. These tests
contain no robot, tool contact or policy update. Smaller native regressions cover
actual unstable-surface fallback, mixed materials, authored slopes, locked borders,
invalid native parameters, optional/disabled/error lifecycle and moving particles.

AGX build: AGX-2.42.3.1-67c3295a4a (patched). Hardware/packages: {"cpu": "AMD Ryzen Threadripper PRO 7995WX 96-Cores", "python": "3.12.3", "artificial_terrains": "0.20.1", "numba": "0.68.1", "numpy": "2.2.6", "agx_threads": 1, "numba_threads": 1, "blas_threads": 1}.
Repeat native correctness and performance checks against the official AGX release
selected for this MR; no official-release validation is claimed here.

Reproduce with the script and command in [terrain documentation](terrains.md#benchmarking-reset-work).
Local raw JSON/log evidence is preserved in the new notes/framework/
guarded_avalanche_review_20261118 directory; original experiment records are unchanged.


## Regression and default validation

The complete avalanche-branch suite passes: **1,864 passed, one skipped**, with
one existing Gym deprecation warning (143.82 s). Whole-repository Ruff check and
format check pass; scoped Pyright reports zero errors and warnings for the
changed runtime, tests and benchmark. Every one of 27 registered task configs
was inspected: 18 configure terrain, all retain disabled terrain relaxation and
full native scans. The deformable-locomotion MR/worktree is unchanged by this work.
