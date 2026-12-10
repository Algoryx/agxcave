# Use the AGX Cave CLI

The installed `agxcave` command lists tasks, runs simple agents, trains SB3
policies, and plays SB3 and LeRobot policies. With uv, prefix commands with `uv run`.

```bash
uv run agxcave --help
uv run agxcave list-tasks
```

Choose the workflow you need:

- [First simulation](getting_started.md#run-the-first-example)
- [SB3 training](stable_baselines3.md)
- [LeRobot collection and training](lerobot.md)
- [Policy playback](playback.md)

LeRobot training currently uses a repository script or `lerobot-train`; the
shared `agxcave` CLI supplies playback. For syntax, supported options and help
commands, see the [CLI reference](../reference/cli.md).

[All guides](../README.md#guides)
