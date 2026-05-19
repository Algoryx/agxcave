# Plan: Namespace-Based AGXCave Task Discovery

## Goal

Move AGXCave task discovery away from registry snapshot diffs and string-prefix checks. `agxcave.agxtasks`
should own task discovery using Gymnasium's structured namespace metadata.

## Current State

- Importing `agxcave.agxtasks` registers built-in tasks as a side effect.
- `agxcave.agxtasks.__init__` imports `.excavator` and `.forwarder`; those modules call `gym.register(...)`.
- External providers are loaded through the `agxcave.tasks` entry point group.
- Current task IDs use names like `AgxCave-Trenching-v0`.
- Gymnasium parses those IDs with `spec.namespace == None`, so code cannot reliably distinguish AGXCave tasks without string matching.
- `scripts/list_tasks.py` currently depends on comparing the Gym registry before and after importing `agxcave.agxtasks`, which breaks if imports are reordered.
- `agxcave/cli/cli.py` has the same registry snapshot-diff logic for the `agxcave list-tasks` subcommand.

## Target Design

Use Gymnasium namespaces for AGXCave task IDs:

```python
gym.register(
    id="agxcave/Trenching-v0",
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={...},
)
```

Gymnasium then exposes:

```python
spec.namespace == "agxcave"
spec.name == "Trenching"
spec.version == 0
```

Add a small registry helper module at `agxcave/agxtasks/registry.py`:

```python
import gymnasium as gym


AGXCAVE_NAMESPACE = "agxcave"


def agxcave_task_id(name: str, version: int) -> str:
    return f"{AGXCAVE_NAMESPACE}/{name}-v{version}"


def iter_registered_task_specs(namespace: str = AGXCAVE_NAMESPACE):
    return (
        spec
        for spec in gym.registry.values()
        if spec.namespace == namespace
    )


def get_registered_task_ids(namespace: str = AGXCAVE_NAMESPACE) -> list[str]:
    return [spec.id for spec in iter_registered_task_specs(namespace)]
```

Re-export the public pieces from `agxcave.agxtasks`:

```python
from .registry import AGXCAVE_NAMESPACE, agxcave_task_id, get_registered_task_ids, iter_registered_task_specs
```

Use the same helper when constructing built-in task IDs:

```python
from agxcave.agxtasks.registry import agxcave_task_id

gym.register(
    id=agxcave_task_id("Trenching", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={...},
)
```

Keep sorting at the CLI boundary:

```python
for task_id in sorted(get_registered_task_ids()):
    print(f"  - {task_id}")
```

This keeps the API from implying that registration order is meaningless, while still making CLI output deterministic.

## Migration Plan

1. Add `agxcave/agxtasks/registry.py` with `AGXCAVE_NAMESPACE`, `agxcave_task_id`, `iter_registered_task_specs`, and `get_registered_task_ids`.
2. Register namespaced task IDs in the built-in task modules using `agxcave_task_id(...)`.
3. Re-export the registry API from `agxcave.agxtasks`.
4. Replace the old `AgxCave-...` IDs with namespaced `agxcave/...-vN` IDs. Do not register legacy aliases.
5. Update `scripts/list_tasks.py` to call `agxcave.agxtasks.get_registered_task_ids()` instead of comparing registry snapshots.
6. Update `agxcave/cli/cli.py` so `agxcave list-tasks` uses the same `get_registered_task_ids()` API.
7. Update tests that discover AGXCave tasks from `gym.registry` to use namespace-based discovery.
8. Update Hydra task config registration so task IDs containing `/` are stored under a Hydra group with the original top-level config shape.
9. Update the pytest for `scripts/list_tasks.py` to assert the namespaced IDs are listed.
10. Update internal docs/examples/config defaults to use namespaced IDs.

## External Task Providers

Document that external AGXCave task providers should register tasks under the `agxcave` namespace if they want to appear in AGXCave task discovery:

```python
gym.register(id=agxcave_task_id("My-External-Task", version=0), ...)
```

The existing `agxcave.tasks` entry point group can remain responsible for loading external providers. The namespace identifies which loaded Gym specs belong to AGXCave.

## Tests

- Add or update a unit test that imports `agxcave.agxtasks` and verifies `get_registered_task_ids()` returns at least five known namespaced IDs.
- Keep the `scripts/list_tasks.py` subprocess test so the CLI behavior is covered.
- Add or update a CLI subprocess test for `agxcave list-tasks`, or include it in the existing list-task test coverage.
- Run:

```bash
uv run pytest tests/test_list_tasks.py
uv run ruff check agxcave/agxtasks agxcave/cli/cli.py scripts/list_tasks.py tests/test_list_tasks.py
uv run ruff format --check agxcave/agxtasks agxcave/cli/cli.py scripts/list_tasks.py tests/test_list_tasks.py
```
