# Specification: Typed ConfigBase Helpers

## Goal

Make all public config helpers visible to Pyright by implementing them on
`ConfigBase`: `copy()`, `replace()`, `to_dict()`, `from_dict()`, and `validate()`.
Copies and replacements preserve the concrete subclass type in both Python and
static analysis. Existing initialization, dictionary conversion, and validation
behavior remains owned by the existing config utilities.

Status: implemented; runtime verification awaits user permission for pytest.
Static verification is complete. The original copy-only scope was extended at
the user's request to include all public helpers.

## Background

Previously, [`configclass.py`](../agxcave/agxenvs/utils/configclass.py) injected
helper functions into decorated classes using `setattr`. Pyright understood the
dataclass behavior but could not see the additional methods. Giving the helpers
real implementations on an explicit base provides a shared runtime and typing
contract without per-caller casts or duplicate stub declarations.

## Scope

The base owns the five public instance helpers. The decorator continues to own
field processing, dataclass construction, and composition of initialization and
custom validation. Its private class-processing functions remain implementation
details, as does the recursive validation routine that traverses dictionaries,
lists, tuples, and nested objects.

Changing the dataclass-transform marker, redesigning constructor behavior,
changing config fields, and fixing unrelated Pyright diagnostics are outside
this change.

## ConfigBase Contract

Define the ordinary, undecorated base in
`agxcave/agxenvs/utils/configclass.py`. It introduces no fields, constructor, or
post-initialization hook. Config subclasses still use `@configclass`:

```python
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class ExampleCfg(ConfigBase):
    count: int = 1
```

| Method | Return type | Behavior |
| --- | --- | --- |
| `copy()` | `Self` | Construct a new config through `dataclasses.replace(self)`. |
| `replace(**kwargs: Any)` | `Self` | Construct a new config through `dataclasses.replace(self, **kwargs)`. |
| `to_dict()` | `dict[str, Any]` | Delegate recursive conversion to `class_to_dict`. |
| `from_dict(data: dict[str, Any])` | `None` | Delegate in-place updates to `update_class_from_dict` with the existing empty namespace prefix. |
| `validate()` | `list[str] \| None` | Run the existing recursive required-field check; custom validators are composed by the decorator. |

`copy()` and `replace()` use an `is_dataclass(self)` guard before calling
`dataclasses.replace()`. This makes the implementation type-check without a
cast and rejects direct use on a non-dataclass instance with a clear `TypeError`.
Both methods use `Self`, preserving the concrete type for root and derived
configs. Keep the existing initialization chain and mutable-member copying;
substituting `deepcopy()` would change post-initialization semantics.

Dictionary conversion and update retain the current behavior for nested configs,
collections, unknown keys, and incompatible values. Copying and replacement do
not start running validation. Explicit overrides of these four helpers follow
ordinary method inheritance and are not overwritten by the decorator.

## Validation Contract

`ConfigBase.validate()` delegates to the existing recursive `_validate` helper.
That helper retains its internal path-prefix argument, traversal rules, error
messages, and `TypeError` for fields left as `MISSING`. The public instance
method is called as `cfg.validate()`.

The decorator handles validation as follows:

1. If the class inherits exactly `ConfigBase.validate`, leave it untouched.
   Generic-only roots and subclasses share the method directly and return an
   empty list on success. They do not acquire a redundant wrapper.
2. If the class supplies or inherits a custom validator, compose
   `ConfigBase.validate` before that validator using the existing
   `_combined_function`. A missing field stops execution before custom code.
3. If a legacy class has no validator, attach `ConfigBase.validate`.

Custom validators remain written as `def validate(self) -> None`. Their wrappers
return `None`, matching the existing custom-validation convention. The base
return annotation allows both successful result forms without making those
custom overrides incompatible with Pyright. Callers should use validation for
its exceptions rather than depending on a return value.

Inherited custom validators must run once per validation call. A custom child
validator may use `super().validate()` to include parent-specific checks. The
existing composition can repeat the generic check through such an inheritance
chain; this change does not redesign that behavior or remove required checks.

## Decorator Integration and Compatibility

Remove the superseded `_copy_class`, `_class_to_dict`,
`_update_class_from_dict`, and `_replace_class_with_kwargs` wrappers. Their
implementations live on `ConfigBase`.

Typed configs inherit the methods. For downstream classes that still use only
`@configclass`, attach the four non-validation implementations directly from
`ConfigBase`; attach or compose validation as described above. This preserves
the existing runtime API without a second implementation or runtime warnings.
Legacy classes must add the base to gain static visibility.

Keep all five names excluded from config-field discovery. Do not insert bases
dynamically, synthesize replacement classes, or weaken signatures to hide typing
errors.

## Hierarchy and Documentation Migration

Each independent maintained `@configclass` hierarchy inherits `ConfigBase` at
its root. Existing descendants keep their current parents. Independent nested
config classes also need the base, including `AssetBaseCfg.InitialStateCfg`.
Ordinary dataclasses are not migrated merely because they represent settings.

The original migration covered 133 roots in 50 Python files, including task
config groups and test fixtures. Keep deliberate decorator-only fixtures for
compatibility tests. New generated projects must use the typed API through the
updated [`env_cfg.py.template`](../agxcave/cli/templates/env_cfg.py.template).

Document the complete helper API in
[the configuration model](../docs/concepts/configuration.md), keep current examples
and the release log aligned, and preserve historical version-specific examples.
Existing method call sites remain valid. No decision-log changes are part of
this work.

## Verification

Keep all existing tests and add coverage for the complete helper API:

- Distinct copies and replacements preserve concrete types, field values, and
  independence of mutable collections and nested configs.
- Initialization hooks still run; copying and replacement do not run validation.
- Unknown replacement fields and invalid direct uses of the base raise errors.
- Inherited helpers are not converted into dataclass fields or serialized keys.
- `to_dict()` and `from_dict()` retain recursive conversion, in-place nested
  updates, and existing error behavior.
- Explicit helper overrides remain effective.
- Generic validation reports nested missing-field paths and stays inherited.
- Missing-field checks precede custom validators; inherited custom validators
  run once, and child validators can call their parent with `super()`.
- Decorator-only classes retain all five shared helpers and custom validation.
- `typing.assert_type()` verifies dictionary and mutation return types,
  validation's result contract, and concrete `Self` results for root, derived,
  and representative asset configs.

Before pytest, obtain user permission under `AGENTS.md` and ensure the local
AGX environment is sourced. Start with:

```bash
uv run pytest tests/test_configclass_copy.py tests/test_configclass_helpers.py tests/test_configclass_dict.py tests/test_configclass_validate.py tests/test_manager_based_env_cfg.py
```

Run the full suite with permission because config helpers affect all config
hierarchies. Run the normal static checks:

```bash
uv run ruff check
uv run ruff format
uv run pyright
```

Compare diagnostic details before and after in the same environment with the
`learn` extra installed. There must be no new diagnostics or unknown-attribute
errors for the five helpers on migrated configs. Update `pyright-status.txt`
only to a measured lower count.

## Implementation Results

- The copy migration reduced Pyright errors from 454 to 442, removing all 11
  unknown-copy diagnostics without introducing new diagnostics.
- Moving the remaining helpers reduced errors from 442 to 428, again with no
  new diagnostics. No unknown-attribute diagnostics remain for any of the five
  helper names. `pyright-status.txt` records 428 errors.
- Added six helper tests and four validation tests alongside the nine copy tests
  and the existing dictionary and validation coverage.
- Ruff lint and formatting pass. Runtime pytest verification is pending user
  permission; successful static checks do not establish runtime test results.

## Acceptance Criteria

All five public helpers have real, typed implementations on the shared base.
Config hierarchies expose them to Pyright, concrete copy/replacement types are
preserved, legacy runtime APIs remain available, and required-field checks still
precede custom validation. Completion of runtime verification requires the
focused and full test suites to pass. Keep this specification current as the
implementation and verification evolve.
