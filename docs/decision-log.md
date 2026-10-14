# Decisions

## Ignore Incompatible Variable Overrides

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

When a subclass is needed i.e. when doing `robot = env.scene.assets[robot_cfg.name]` and later need to access an Articulation attribute, cast to the subclass directly to show the intent.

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

