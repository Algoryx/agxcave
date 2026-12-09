# Prevent test-suite OOM when hardware rendering is unavailable

## Goal

Let developers run plain pytest on machines without a usable GPU. Skip tests
that require real AGX rendering before they initialize the renderer. Preserve
renderer coverage on GPU-equipped developer machines and CI runners.

AGX 2.50 starts a graphics device even for offscreen sessions. On Linux,
renderer startup with Mesa's software Vulkan adapter exhausted system memory
in a serial test run. The GPU check itself needs protection from the same
startup failure.

## Implementation Steps

1. Register the `requires_gpu` marker in `pyproject.toml`. Mark the offscreen
   bucket-filling case, the two OpenPLX visual-mapping cases with
   `render_interval=1`, the four rigid-body graphics visibility cases, and the
   two native video-capture cases. Audit the remaining renderer entry points.
2. Check marked cases in `pytest_runtest_setup` before fixture setup. Use the same
   `require_gpu()` helper in fixtures when `--view-agx` enables rendering. Follow
   AGX's `NO_GPU` convention and skip rendering cases without probing when it is
   set. Otherwise, check GPU availability only when a selected test needs it.
   Reuse one result per local Linux pytest invocation across xdist workers.
   Keep that result in the current run's temporary state and coordinate the
   first probe so concurrent workers cannot start duplicate probes.
3. Use AGX's subprocess probe as the model. Start a minimal offscreen session,
   step a few frames, and check `agxRender.isSoftwareGraphicsAdapter()`.
   Inherit the test environment so the probe sees the same drivers as pytest.
   On Linux, launch inside a usable systemd user scope with a hard memory cap
   and swap disabled. Start with AGX's 4 GiB probe budget and verify it on a
   cold GPU start. Give the probe a timeout and ensure its scope is cleaned up
   if it hangs. An unavailable cap, software adapter, startup error, or
   timeout should produce a specific skip reason. With
   `AGXCAVE_REQUIRE_GPU_TESTS=1`, report such a result as a test failure.
4. Provide an explicit renderer-test opt-in for environments with a known
   working graphics backend that lack a supported probe limit. Document the
   default behavior, the manual skip switch, the opt-in, and strict GPU CI.
   Add a release note under `changes/`.

## Verification

- Verify that `NO_GPU=1` skips all renderer cases without starting a probe.
  Confirm that unmarked tests and the `render_interval=0` OpenPLX cases run.
- Verify that a marked test's module-scoped fixture never starts when
  `NO_GPU=1` is set or the probe reports an unusable GPU.
- Cover successful hardware detection, software adapter rejection, missing
  containment, probe crash, and timeout. Verify skip reasons and strict CI
  failures. Check that CPU-only selections and collection-only runs launch
  no probe and that the default xdist run launches at most one.
- On Linux, verify the renderer cases with hardware and test the isolated,
  capped probe with software Vulkan forced. Verify that inability to start
  a systemd user scope leaves the renderer uninitialized.
- Verify CPU-only and explicit renderer opt-in behavior on Windows and macOS.
  Record platform results separately and use the repository's configured
  capped pytest command for local test runs.

Linux verification completed with AGX 2.50 and five pytest workers.

- With `AGXCAVE_REQUIRE_GPU_TESTS=1` and NVIDIA Vulkan selected, all 47
  focused tests passed. The systemd journal recorded one renderer probe.
- With both `NO_GPU=1` and strict mode set, the two CPU-only OpenPLX cases
  passed. The four selected renderer cases, including `--view-agx`, skipped
  without launching a probe.
- Forcing Mesa software Vulkan killed the standalone probe inside its
  4 GiB scope. The launcher reported the failure and AGX's adapter message.
- Ruff and whitespace checks passed. Native Windows and macOS verification
  remains pending.

## Decisions

- Keep the guard in pytest. Simulation behavior and renderer defaults in
  application code are outside this fix.
- Reuse AGX's marker and `NO_GPU` switch. An explicit `NO_GPU` setting
  bypasses probing. A verified GPU CI lane should use AGXCave's strict mode.
- The initial automatic probe is Linux-only. Windows and macOS get portable
  skipping and explicit opt-in in the first change. Add automatic probing on
  those platforms when a memory-bounded launcher has been verified. A Windows
  Job Object is a candidate. A Metal device query could identify missing
  hardware on macOS, but the full AGX startup still needs containment for an
  automatic probe.
- Never fall back to an uncapped automatic probe. Keep driver selection and
  full-suite memory budgets in workstation or CI configuration.
