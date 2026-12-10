# The configuration model

Task configurations describe which objects to build and how they behave.
Managers compose reusable terms; scene configurations assemble assets, sensors,
frames and terrain. Task variants can specialize existing configurations instead
of duplicating a runtime environment.


AGX Cave uses `XXXCfg` classes to declare what should be built and `XXX` runtime
classes to implement behavior. For example, an asset config declares the asset's
source, initial state, and options; the corresponding asset class loads the AGX
objects, exposes runtime methods, and owns lifecycle behavior such as `close()`.

Root configuration classes inherit `ConfigBase` from
`agxcave.agxenvs.utils.configclass` and retain the `@configclass` decorator:

```python
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class ExampleCfg(ConfigBase):
    count: int = 1
```

`ConfigBase` implements `copy()`, `replace()`, `to_dict()`, `from_dict()`, and
`validate()` with typed signatures. Both `copy()` and `replace()` return the
concrete config type, preserving subclass fields in Python and Pyright. They use
`dataclasses.replace()` and the existing config initialization chain, including
mutable-member copying. `to_dict()` converts nested members recursively, while
`from_dict()` updates the existing config and its nested configs in place.

Subclasses inherit these helpers through their config parent; independent nested
config classes also need `ConfigBase`. Existing decorator-only configs retain
the runtime helper API, but need the base to expose that API to static checking.

`ConfigBase.validate()` recursively rejects fields left as `MISSING`. Config
classes may add their own `validate()` method for local invariants; `@configclass`
wraps it so the generic required-field check runs first. Custom validators do not
need to call `super()` to get that check, but may call it to run parent-specific
validation. The generic validator returns an empty list on success, while a
wrapped custom validator returns `None`.

Runtime owners call validation when they consume a config. For example,
`ManagerBasedEnv` validates `ManagerBasedEnvCfg` during construction, asset
classes validate asset configs during initialization, and managers validate term
configs while resolving callables and parameters.


## Configuration during training and playback

A registered task supplies defaults. Saved SB3 run configuration supplies the
training baseline for playback, and task-owned `play_mode()` methods select
playback conditions before environment construction. Explicit overrides can
then change configurable values. See [playback profiles](../reference/playback_settings.md)
for the complete order and workflow boundaries.

To change settings in practice, follow [Customize a task configuration](../guides/configuration.md).
For a complete task configuration, follow the [arm tutorial](../tutorials/robotic_arm.md).

[All concepts](../README.md#concepts)
