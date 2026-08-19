# AGX Python Stubs

## Goal

Reduce the Pyright diagnostic count by adding python stubs to remove typing errors caused by swigged agx API and focusing analysis on maintained project sources

## Implementation Steps

1. Configure Pyright to analyze only maintained project paths.

   Pyright should include the package, tests, and scripts:

   ```toml
   [tool.pyright]
   include = ["agxcave", "tests", "scripts"]
   exclude = ["build"]
   ```

   Generated package copies under `build/` should stay excluded so diagnostics are not duplicated against build artifacts.

2. Add AGX stubs centralized under `typings/`.

   AGX SWIG module typing should be represented in local `.pyi` stubs instead of scattered `Any` casts in production code. Stub additions should prefer concrete AGX APIs where the project knows the runtime type.

## Verification

- Run `uv run pyright` and confirm the diagnostic count drops relative to the previous baseline.
