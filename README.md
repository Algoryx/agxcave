# AGXCave

A simulation environment for robotic manipulation tasks using the **AGX Dynamics** physics engine.

![AGXCave Overview](docs/figs/agxcave3.svg)

Installation instructions, [getting started](docs/getting_started.md), and [Safe RL training guide](docs/safe_rl.md).


## Developer guidelines

### UV
Prefer to use uv as Python package and project manager.

TODO: Add more uv usage instructions

```bash
# install all dependencies required for learning
uv sync --extra learn

# run tests
uv run pytest
```

#### Notes

In order to support multiple python versions, we .gitignore the uv .python-version file. Use `uv python pin <version>` to select your version. E.g. different Linux distros support different python versions, and we need to allow developers on multiple Linux distros.
