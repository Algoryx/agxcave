# Specification: Typed ConfigBase.copy()

## Goal

Make `.copy()` visible to Pyright by moving its implementation onto an explicit
`ConfigBase` class. Config copies must preserve their concrete subclass type in
both Python and static analysis, while retaining the current copy behavior.

Status: implemented; runtime verification is pending user permission for pytest.
Static verification is complete. See the implementation results below.

## Current Behavior

[`configclass.py`](../agxcave/agxenvs/utils/configclass.py) attaches `.copy()` to
each decorated class with `setattr(cls, "copy", _copy_class)`. The helper calls
`dataclasses.replace(obj)`.

Pyright recognizes the dataclass behavior of `@configclass`, but does not infer
the extra method from this assignment. Calls such as
`KOMATSU_EXCAVATOR_CFG.copy()` therefore produce an unknown-attribute diagnostic.

`dataclasses.replace()` constructs a new instance and runs its initialization
and post-initialization behavior. For these configs, that includes the existing
mutable-member copying performed by `_custom_post_init`. Preserving that chain
is part of this change's contract.

## Scope

This change covers the real `ConfigBase.copy()` implementation, migration of
maintained config hierarchies to that base, documentation, and regression tests.

The following remain separate work:

- Moving `replace()`, `to_dict()`, `from_dict()`, or `validate()` onto the base.
- Replacing the existing dataclass-transform marker or otherwise redesigning
  `@configclass`.
- Fixing unrelated Pyright diagnostics, changing config fields, or changing
  asset and simulation behavior.

In particular, `validate()` currently combines the generic `MISSING` check with
custom validation. Adding an inherited validator would affect the decorator's
method detection and needs its own design and tests.

## ConfigBase Contract

Define `ConfigBase` in `agxcave/agxenvs/utils/configclass.py`, alongside the
decorator. The supported import is:

```python
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
```

Use a normal class with a real method, rather than a typing-only declaration or
a separate stub:

```python
from dataclasses import is_dataclass, replace
from typing import Self


class ConfigBase:
    def copy(self) -> Self:
        """Return a new config of the same concrete type."""
        if not is_dataclass(self):
            raise TypeError("ConfigBase.copy() requires a dataclass instance")
        return replace(self)
```

The guard expresses the dataclass requirement to Pyright as well as rejecting
an invalid direct use of the base. This pattern was checked with the repository's
installed Pyright, including subclasses decorated with the existing
`@configclass`, and produced zero diagnostics in an isolated example.

`ConfigBase` introduces no fields, constructor, post-initialization hook, or
validation method. It is not itself decorated with `@dataclass` or `@configclass`.
This avoids introducing dataclass inheritance constraints solely to type the
method implementation.

Required behavior:

- `cfg.copy()` returns a distinct instance of `type(cfg)`.
- Pyright infers that same concrete type through `Self`, including for subclasses.
- Existing field values, mutable-member independence, initialization behavior,
  and exception propagation match the current `dataclasses.replace()` path.
- Copying does not introduce a call to `validate()`.
- No `Any` cast, ignore comment, or replacement of `.copy()` is needed at callers.

## Decorator Integration and Compatibility

Remove the unconditional `setattr(cls, "copy", _copy_class)` assignment and
delete `_copy_class` after checking that it has no remaining references.

For classes inheriting `ConfigBase`, the decorator must leave `.copy()` alone.
They use normal method inheritance, including any explicitly declared override.
Do not insert bases dynamically or synthesize replacement classes.

Preserve existing decorator-only usage for downstream code during this
migration. A class that does not inherit `ConfigBase` may still receive the
shared implementation through this narrow compatibility branch:

```python
if not issubclass(cls, ConfigBase):
    setattr(cls, "copy", ConfigBase.copy)
```

This retains the existing runtime API without keeping a second implementation.
It does not make legacy classes statically typed: their authors must add
`ConfigBase` to obtain the Pyright benefit. Do not add runtime warnings or remove
this compatibility path as part of this change.

Keep the other generated methods and their existing behavior unchanged. Keep
`copy` excluded from config-field discovery, and update comments that currently
describe every helper as dynamically injected.

## Migration

Add `ConfigBase` to each independent maintained `@configclass` hierarchy. Add it
to the root only when descendants already inherit that root:

```python
@configclass
class AssetBaseCfg(ConfigBase):
    # Existing fields remain here.
    ...


@configclass
class ArticulationCfg(AssetBaseCfg):
    ...
```

`KomatsuExcavatorCfg` and other articulation subclasses then obtain the method
without repeating the base or its declaration. Nested classes are independent
unless they explicitly inherit a migrated config: for example,
`AssetBaseCfg.InitialStateCfg` also needs `ConfigBase`.

Inventory all `@configclass` definitions rather than relying on a filename or
`Cfg` suffix. Cover the package, maintained scripts, and tests, including config
groups in task files, nested definitions, and locally defined test configs.
Retain decorator-only fixtures specifically testing legacy compatibility.

Update examples in the decorator docstring and documentation, plus root configs
in [`env_cfg.py.template`](../agxcave/cli/templates/env_cfg.py.template), so newly
generated projects use the typed API. Existing subclasses of migrated package
configs need no redundant inheritance change.

Keep existing `.copy()` call sites. Restore any workaround introduced solely for
an unknown `.copy()` diagnostic where that code still exists; leave legitimate
`dataclasses.replace()` calls in place. Ordinary dataclasses do not need to
inherit this base merely because they are configuration objects.

Document the new base in [`architecture.md`](../docs/architecture.md) and add an
entry to the next development release in `releaselog.md` when implementing.

## Verification

Add focused tests in `tests/test_configclass_copy.py` covering:

1. A copied config is a distinct instance with the same concrete type and values.
2. Mutating copied lists, dictionaries, and nested configs leaves the original
   unchanged.
3. A decorated subclass preserves its subclass fields and inherits the shared
   method. Check that the decorator does not replace the inherited method.
4. Custom post-initialization behavior still runs through the existing copy path;
   copying does not start running validation.
5. Adding `ConfigBase` does not add dataclass fields or serialized config keys.
6. Legacy decorator-only configs retain working `.copy()` behavior using the
   shared implementation.
7. Calling `.copy()` on an undecorated, non-dataclass `ConfigBase` instance raises
   the specified `TypeError`.

Include `typing.assert_type()` checks analyzed by Pyright for a root config and a
derived config. Verify chained access to subclass fields after `.copy()`, plus
a representative migrated asset config. Runtime tests alone cannot establish
that Pyright preserves `Self`.

Retain and run the existing dictionary and validation tests to detect accidental
changes to field discovery, serialization, and generic/custom validation order.

Before running pytest, obtain user permission as required by `AGENTS.md` and
ensure the local AGX environment is sourced. The initial focused command is:

```bash
uv run pytest tests/test_configclass_copy.py tests/test_configclass_dict.py tests/test_configclass_validate.py
```

After the repository-wide inheritance migration, run the full suite with user
permission. Complete the normal static checks:

```bash
uv run ruff check
uv run ruff format
uv run pyright
```

Compare Pyright diagnostics before and after in the same environment, with the
`learn` extra installed as required by the developer guidelines. Check diagnostic
details as well as totals: migrated config instances must have no unknown
`.copy()` errors, and `Self` must not be replaced by `Any` to reduce the count.
Resolve diagnostics introduced or exposed by this migration within its affected
code. Update `pyright-status.txt` only after measuring a lower total.

## Decisions and Acceptance Criteria

- The base owns the implementation and its type declaration in one place.
- `Self` preserves concrete config types without per-class overrides.
- `dataclasses.replace()` remains the copying mechanism; substituting
  `deepcopy()` would change initialization semantics.
- Explicit root inheritance provides the static contract. A compatibility
  assignment preserves the existing downstream decorator-only runtime API.
- The decorator continues to own field processing and initialization; migrating
  additional generated helpers is outside this change.

The change is complete when maintained config hierarchies expose `.copy()` to
Pyright, the new typing checks and runtime tests pass, and existing config
initialization, mutable-field isolation, serialization, and validation behavior
are preserved. Keep this specification current if implementation evidence
requires a different decision. Do not modify `decision-log.md`.

## Implementation Results

- Added the real `ConfigBase.copy() -> Self` method and retained the shared-method
  compatibility assignment for decorator-only configs. The compatibility branch
  follows validation setup so Pyright's `issubclass` narrowing does not affect
  the existing dynamically supplied `validate()` method.
- Migrated 133 existing root classes in 50 Python files; descendants inherit
  the method through their existing parents. Updated the project template,
  current documentation examples, architecture documentation, and release log.
  Historical version-specific migration examples retain their original API.
- Added nine copy regression tests, including static `assert_type()` checks.
  Existing dictionary and validation tests remain in place.
- Ran `uv sync --extra learn` before recording comparable Pyright results:
  454 errors before and 442 after. All 11 unknown-`copy` diagnostics disappeared,
  with no new diagnostics. Updated `pyright-status.txt` to the measured count.
- Ruff lint and formatting pass. An AST comparison confirmed that the 50 config
  migration files contain only base-class and import changes. The generated
  environment template parses successfully.
- Focused and full pytest runs await user permission under `AGENTS.md`.
