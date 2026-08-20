AGX Dynamics typing overrides for Pyright.

Point Pyright's `stubPath` at this directory, or rely on Pyright's default
`typings` stub path when running from the repository root.

These stubs intentionally cover only AGX APIs that need local correction. The
upstream AGX Python wrappers provide runtime behavior, while these `.pyi` files
replace problematic inferred signatures during static analysis.
