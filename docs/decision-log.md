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
