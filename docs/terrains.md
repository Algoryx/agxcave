## Terrains

This project uses [**artificial_terrains**](https://github.com/erikwallin86/artificial_terrains), a Python library and script for generating procedural terrains (heightfields).

A detailed description of the framework can be found in the accompanying paper:
- **Paper**: [A modular and extensible library for parameterized terrain generation](https://arxiv.org/pdf/2506.19751)
- **Repository**: [github.com/erikwallin86/artificial_terrains](https://github.com/erikwallin86/artificial_terrains)

### Examples
The package comes with a collection of example terrain configurations that can be imported and used directly:
They also serve as a starting point for creating your own configurations.

```python
import artificial_terrains as at
from artificial_terrains.examples import FLAT_IN_CENTER, SPLIT_AND_STACK

# Run a terrain pipeline from an example
at.run(FLAT_IN_CENTER, verbose=True)

terrain = at.get_terrain()
```


### Usage within TerrainModel
`TerrainModelCfg` contains an `artificial_terrains_cfg: list = [('Plane', None)]`, which can be altered to set up any type of terrain. Either using an example defined in the AgxCave library or the artificial_terrains library, or a custom setup
```
terrain = TerrainModelCfg(
    terrain_material="sand_1",
    render_heights=False,
    render_compaction=True,
    num_elements_x=300,
    num_elements_y=300,
    element_size=0.1,
    # 1. Setup terrain using example defined in AgxCave repo
    artificial_terrains_cfg=FLAT,
    #
    # 2. Setup terrain using example in artificial_terrains repo, after import
    # artificial_terrains_cfg=artificial_terrains.examples.FLAT,
    #
    # 3. Custom setup
    # artificial_terrains_cfg=[
    #     ('Random', 3),
    #     ('Gaussian', {}),
    #     ('Combine', {})],
    regenerate_each_episode=True,
)
```
`regenerate_each_episode´ determines if the terrain is regenerated each episode, or if the same terrain is reused across multiple episodes.

### Installation and use
The package is included in the requirements file (`agxcave/pyproject.toml`).
It can also be installed directly via:
```bash
python -m pip install artificial_terrains
```

Alternatively, to use the script interface you can clone the repository and run:
```
python generate_terrain.py ...
```
or, for rendering using blender
```
blender --python generate_terrain.py ...
```
