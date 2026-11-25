# Task guides

The [registered task catalogue](catalogue.md) lists every bundled task and variant,
with a screenshot, short overview, configuration links, and commands for each bundled pretrained
policy. It is generated from the task registry and repository policy files.
Use `uv run agxcave list-tasks` to include any installed external task providers.
Complete [Getting started](../guides/getting_started.md)
before running the commands, and use the repository root as the working directory.

The catalogue tables list configured actions, observation terms, rewards,
termination conditions, and control frequency. Use the zero-agent commands to
inspect tasks without a pretrained policy.

See [Unitree H1 locomotion](unitree_h1_locomotion.md) for its playback profile and
interactive command controls.

[All documentation](../index.md)

```{toctree}
:hidden:
:maxdepth: 2

unitree_h1_locomotion
catalogue
```
