# Portable SB3 environment paths

## Goal

Store AGXCave-packaged asset paths in SB3 `env.yaml` snapshots independently
of the checkout or installation location, and resolve them during playback.

## Implementation Steps

1. Add a small shared path-serialization helper that represents absolute paths
   below the `agxcave` package root as `agxcave://` paths.
2. Use it when training produces YAML-safe configuration data.
3. Resolve that representation while restoring `Path`-typed playback
   configuration values; retain support for pre-existing absolute snapshots.
4. Add focused save and load tests, including the existing Franka asset path.

## Verification

- A packaged OpenPLX asset is saved without the local checkout prefix.
- Playback resolves that saved value to the current installation's package
  location and preserves its `Path` type.
- Absolute paths in legacy snapshots still load unchanged.

## Decisions

- Only paths inside the installed `agxcave` package are made portable. Paths
  outside it remain absolute because there is no stable, unambiguous base for
  external user assets.
- `agxcave://` is an explicit serialized marker, avoiding ambiguity with
  ordinary relative or absolute filesystem paths.
