# Decision log for AGX Cave

## Play env.yaml

Decision: Use saved env.yaml when playing trained policy.

Decision: Allow hydra overrides for both train and play command.

### Reasoning

Playing the policy with the saved env.yaml makes sure everything is configured the same way as in training. It's also needed when using --hydra-multirun because each run may have a different env.yaml.

Hydra overrides can still be usable for the play command, for example to test the policy in environments that were not used in training.

### Pros

- Pretrained policies will still work if config is changed.

### Cons

- Some breaking changes might make the saved env.yaml no longer compatible, for example OpenPLX breaking changes.

### Alternatives

- Always use current config for play command.
- Only use hydra overrides for train command.

## Consistent command line interface (2026-09-22)

Decision: Use explicit framework subcommands, such as `sb3` and `lerobot`, for common workflows, including playback and training.

### Reasoning

Having a consistent command line interface helps with discoverability for new users. It can also be used as an API for other applications (for example AGX-Browser).

### Pros

- Functionality discoverable from command line.
- Each framework can expose only the options it supports for each workflow.
- Command structure can remain consistent as additional frameworks and workflows are added.

### Cons

- Users must select a framework subcommand.
- Shared options must be kept consistent across framework implementations.

### Alternatives

- Keep separate framework-specific scripts as the only interfaces.
- Infer the framework from supplied configuration or model paths.

## Storing pretrained policies (2026-09-22)

Decision: Pretrained policies should be stored in a separate directory structure within the repo with keys for task name and framework (for example sb3, lerobot).

Review 2026-10-02: A small problem have arised when running agxcave from a separate project with agxcave as a dependency. In that case the path to the pretrained policy will be somewhere inside the .venv like ".venv/share/agxcave/pretrained" which differs from the documentation. However we decided to ignore this problem because in the future we want to separate assets from the lib completely, so this problem should dissapear.

### Reasoning

We want to be able to showcase what AGX Cave can achieve. The goal is to have a pretrained policy for each task.

### Pros

- Easy to find the policy for a task.
- Policies are always available in the repo without additional downloads.

### Cons

- Every download of AGX Cave needs to download all policies.

### Alternatives

- Download policies somewhere else.


## Ignore Incompatible Variable Overrides (2026-09-23)

Decision: Ignore Incompatible Variable Overrides

### Reasoning

In order to get to as few pyright errors as possible we ignore Incompatible Variable Overrides.
The pattern of specialization in config subclasses is causing 100+ of these

### Pros/Cons

Pros
- Simple
- Keep using the specialization pattern without any warnings

Cons
- Possible that an actual override error slips through, but low risk.

### Alternatives

Using Generics would solve this but is deemed to intrusive at this point. It would be quite intrusive in the code.
We can still opt-in to generics by removing the ignore and ask Codex/Claude to fix them with generics.

## How to solve "Cannot access attribute" and "is not assignable to declared type" (2026-10-13)

Decision: explicitly cast to subclass when need of subclass attributes and methods

### Reasoning

When a subclass is needed i.e. when doing `robot = env.scene.articulations[robot_cfg.name]` and later need to access a KomatsuExcavator attribute, cast to the subclass directly to show the intent.

### Pros/Cons

Pros
- Simple and non-intrusive
- Shows intent

Cons
- Does not prevent runtime errors from occuring, but that might actually be a good thing

### Alternatives

Turning the pyright error off - but then we may miss important instances

Below is also a solution, but it is more intrusive and does not provide a better runtime response
```bash
robot = env.scene.assets[robot_cfg.name]
assert isinstance(robot, Articulation)
```

## Validation in `__post_init__` or `validate`? (2026-11-10)

Decision: Put configuration validation in `validate` rather than `__post_init__`. Keep initialization and default-setting logic in `__post_init__`. Call `cfg.validate()` before consuming the configuration, preferably in the highest shared implementation constructor that owns the configuration contract. Overridden validators should call `super().validate()`.

### Reasoning
Configs can be modified between instantiation and usage in an implementation class. Therefore a config should be validated after configuration is complete, immediately before use.

### Pros/Cons

Pros
- Implementation classes reject invalid configurations

Cons
- `cfg.validate()` must be called manually by implementation classes

## Random number generation (2026-11-25)

Decision: Use `env.seed`, when set, to seed the global Python, NumPy, and PyTorch generators before scene construction. Use it as the Gymnasium seed on the first reset if the caller omits a seed. An explicit `reset(seed=...)` takes precedence and reseeds both Gymnasium and the global generators. Later unseeded resets continue the existing streams.

Decision: Use `agent.seed` for the SB3 training process, including on resume when a checkpoint stores a seed. Each worker uses `agent.seed + rank` at its first reset. That seed takes precedence over `env.seed` at reset, while construction uses `env.seed` when set.

### Reasoning

Gymnasium applies its seed at reset, while AGX Cave can draw from the global generators during scene construction.

### Pros/Cons

Pros

- Distinct, repeatable reset streams for SB3 workers.
- The current run config determines which seed SB3 uses on resume.

Cons

- Environments in the same process share the global generators, so their draws can affect one another. But we do not really support environments in the same process.

### Alternatives

Use the saved SB3 model seed on resume. This can give the training process and workers different base seeds.

## Prefer `CleanupStack` over try/finally for resource cleanup (2026-11-26)

Decision: Prefer `CleanupStack` over manual `try/finally` for managing owned resources and their close callchain.

- Register cleanup immediately after each successful construction, before reset or other setup that can fail.
- Register callbacks in acquisition order so dependent resources close before their simulation context.
- Register the highest-level owner's cleanup, such as `env.close()`, and let it close its scene and assets.
- Tests must leave fixture-owned resources to their fixtures.

### Reasoning

Sequential cleanup calls in a single `finally` block can skip later cleanup if an earlier call raises. `CleanupStack` attempts every registered callback and preserves preceding setup and cleanup failures in the exception chain.

### Pros/Cons

Pros

- Cleanup runs automatically in reverse order when later setup or assertions fail.
- One cleanup failure does not prevent remaining cleanup attempts.
- Ownership and teardown order are explicit.

Cons

- Callback registration order must match resource dependencies.

### Alternatives

Nested `try/finally` blocks can provide equivalent teardown guarantees, but require more manual coordination as resources are acquired.
