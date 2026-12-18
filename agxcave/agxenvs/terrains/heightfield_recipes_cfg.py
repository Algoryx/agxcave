# Heightfield recipe examples for the artificial_terrains library.

# Examples can easily be extended or combined.

import os
from math import isfinite
from typing import Literal

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

from dataclasses import field, fields
import numpy as np


@configclass
class HeightfieldRecipeCfg(ConfigBase):
    def set_parameter(self, name: str, value: object) -> int:
        """Set a configuration field and return the number of updated recipes."""
        if name not in {config_field.name for config_field in fields(self)}:
            return 0

        setattr(self, name, value)
        return 1

    @property
    def modules(self) -> list:
        """Each config must expose a list of modules."""
        raise NotImplementedError(f"{type(self).__name__} must define a `modules` property")
        # return []

    # Needs to be iterable to behave as a list for artifical_terrains
    def __iter__(self):
        return iter(self.modules)

    # Make sure cfg:s can be added, with the result being a 'Combined cfg'
    def __add__(self, other: "HeightfieldRecipeCfg") -> "CombinedHeightfieldRecipeCfg":
        if not isinstance(other, (HeightfieldRecipeCfg, list)):
            return NotImplemented
        return CombinedHeightfieldRecipeCfg(children=[self, other])

    def __radd__(self, other):
        if not isinstance(other, (HeightfieldRecipeCfg, list)):
            return NotImplemented
        return CombinedHeightfieldRecipeCfg(children=[other, self])


@configclass
class CombinedHeightfieldRecipeCfg(HeightfieldRecipeCfg):
    """Composite config, holds children configs."""

    children: list = field(default_factory=list)

    @property
    def modules(self):
        # flatten children’s modules
        combined = []
        for child in self.children:
            if isinstance(child, list):
                combined.extend(child)
            else:
                combined.extend(child.modules)
        return combined

    def set_parameter(self, name: str, value: object) -> int:
        return sum(
            child.set_parameter(name, value) for child in self.children if isinstance(child, HeightfieldRecipeCfg)
        )


@configclass
class FlatCfg(HeightfieldRecipeCfg):
    @property
    def modules(self):
        return [
            ("Plane", {}),
        ]


@configclass
class AngledPlaneCfg(HeightfieldRecipeCfg):
    pitch_deg: float = 10

    @property
    def modules(self):
        return [
            ("Plane", {"pitch_deg": self.pitch_deg * np.random.uniform(0, 1), "yaw_deg": np.random.uniform(0, 180)}),
        ]


@configclass
class AndFlatInCenterCfg(HeightfieldRecipeCfg):
    """Compose a central plane over the existing heightfield.

    The default sharp mask and randomized plane orientation preserve the
    original recipe. A positive transition_width smoothly blends each side.
    Set randomize_orientation=False for a fixed pitch with no random draws.
    """

    width: float = 5
    pitch_deg: float = 0
    enabled: bool = True
    transition_width: float = 0.0
    randomize_orientation: bool = True

    def validate(self) -> None:
        super().validate()
        if not isinstance(self.enabled, bool) or not isinstance(self.randomize_orientation, bool):
            raise ValueError("Flat center enabled and randomize_orientation must be booleans.")
        if not isfinite(self.width) or self.width <= 0.0:
            raise ValueError("Flat center width must be finite and positive.")
        if not isfinite(self.transition_width) or self.transition_width < 0.0:
            raise ValueError("Flat center transition_width must be finite and nonnegative.")
        if not isfinite(self.pitch_deg):
            raise ValueError("Flat center pitch_deg must be finite.")

    @property
    def modules(self) -> list:
        self.validate()
        if not self.enabled:
            return []
        if self.transition_width == 0.0:
            mask = ("Cube", {"width": self.width})
        else:
            ramp = f"np.clip((np.maximum(np.abs(x), np.abs(y)) - {self.width / 2!r}) / {self.transition_width!r}, 0.0, 1.0)"
            mask = ("Function", {"expression": f"1.0 - ({ramp})**2 * (3.0 - 2.0 * ({ramp}))"})
        pitch, yaw = self.pitch_deg, 0.0
        if self.randomize_orientation:
            pitch *= np.random.uniform(0, 1)
            yaw = np.random.uniform(0, 360)
        return [
            mask,
            ("AsFactor", {}),
            ("Plane", {"pitch_deg": pitch, "yaw_deg": yaw}),
            ("ToPrimary", {}),
            ("Compose", {}),
        ]


# Gaussian hill, fully parameterized
@configclass
class GaussianHillCfg(HeightfieldRecipeCfg):
    position: tuple[float, float] = (0, 5)

    @property
    def modules(self):
        return [
            (
                "Gaussian",
                {
                    "position": self.position,
                    "height": 2.5,
                    "width": 5,
                    "aspect": 1.5,
                    "yaw_deg": 45,
                    "pitch_deg": None,
                },
            ),
        ]


# N number of random Gaussian hills
@configclass
class GaussianHillRandomCfg(HeightfieldRecipeCfg):
    number: int = 3

    @property
    def modules(self):
        return [("Random", self.number), ("Gaussian", {}), ("Combine", {})]


# Mountain in horizon
@configclass
class MountansInHorizonCfg(HeightfieldRecipeCfg):
    width: float = 30
    height_scale: float = 0.5

    @property
    def modules(self):
        return [
            ("Basic", 10),
            ("Add", 1.5),
            ("Scale", self.height_scale),
            ("Donut", {"width": self.width}),
            ("CombineLast", "Prod"),
        ]


@configclass
class AndMountainsInHorizonCfg(MountansInHorizonCfg):
    """Add peripheral hills without scaling or replacing the preceding terrain."""

    @property
    def modules(self):
        return [("ToPrimary", {})] + super().modules + [("CombineLast", "Add")]


# Explicit function
@configclass
class ExplicitFunctionCfg(HeightfieldRecipeCfg):
    function: str = "np.sin(2*np.pi*x/20.0)"

    @property
    def modules(self):
        return [
            ("Function", self.function),
        ]


# Save
@configclass
class AndSaveCfg(HeightfieldRecipeCfg):
    folder: str = "Terrains/basic"

    @property
    def modules(self):
        return [("Save", self.folder)]


# Load
@configclass
class LoadCfg(HeightfieldRecipeCfg):
    folder: str = "Terrains/basic"

    @property
    def modules(self):
        return [("Load", self.folder)]


@configclass
class LoadOrGenerateAndSetSlopeCfg(HeightfieldRecipeCfg):
    """Example of some extended functionality"""

    folder: str = "Terrains/octaves"
    slope_deg: float = 8
    roughness: float = 1.03

    @property
    def modules(self):
        modules = []
        if os.path.exists(self.folder):
            modules.extend(
                [
                    ("Load", self.folder),
                    ("Random", "weights"),
                ]
            )
        else:
            modules.extend(
                [
                    ("Octaves", {}),
                    ("Save", self.folder),
                ]
            )
        modules.extend(
            [
                ("Slope", {}),
                ("SetSlope", self.slope_deg),
                # ('Roughness', {}),
                # ('SetRoughness', self.roughness),
                ("WeightedSum", {}),
            ]
        )
        return modules


@configclass
class AndSetDifficulty(HeightfieldRecipeCfg):
    """Curriculum thing, interpolating with Plane to set difficulty"""

    difficulty: float = 0.0

    @property
    def modules(self):
        return [("Scale", self.difficulty)]


@configclass
class AndChanceOfAlreadyDug(HeightfieldRecipeCfg):
    """Add possibility of already dug trench"""

    direction: Literal["x", "y"] = "x"
    yaw_deg: float = 0.0
    position: tuple[float, float] = (5, 0)

    @property
    def modules(self):
        direction_yaw_deg = 0.0 if self.direction == "x" else 90.0
        yaw_deg = self.yaw_deg + direction_yaw_deg

        return [
            # Cube defining the possible dig region
            (
                "Cube",
                {
                    "position": self.position,
                    "height": -1.0,
                    "width": 3,
                    "aspect": 3,
                    "yaw_deg": yaw_deg,
                },
            ),
            # Multiply by a step-function which might overlap
            ("SetDistribution", "height=uniform(0,0.5)"),
            ("SetDistribution", f"position_{self.direction}_distribution=uniform(0,15)"),
            ("Random", 1),
            ("Step", {"yaw_deg": yaw_deg}),
            ("Combine", "Prod"),
            ("Combine", "Add"),
        ]


# Flat ground
FLAT = [
    ("Plane", {}),
]


# Flat ground
ANGLED_PLANE = [
    ("Plane", {"pitch_deg": 10}),
]


# Gaussian hill, fully parameterized
GAUSSIAN_HILL = [
    (
        "Gaussian",
        {
            "position": [5, 5],
            "height": 2.5,
            "width": 5,
            "aspect": 1.5,
            "yaw_deg": 45,
            "pitch_deg": None,
        },
    ),
]


# One way to get two Gaussian hills
GAUSSIAN_HILL_2 = [
    (
        "Gaussian",
        {
            "position": [[5, 5], [-5, 5]],
            "height": [2.5, 1.5],
            "width": 5,
            "aspect": 1.5,
            "yaw_deg": 45,
            "pitch_deg": None,
        },
    ),
    ("Combine", {}),
]

# Three random Gaussian hills
GAUSSIAN_HILL_RANDOM_3 = [("Random", 3), ("Gaussian", {}), ("Combine", {})]


# Large donut
DONUT_HILL = [
    ("Donut", {"width": 20}),
]


# Sample gaussian hills, along a circle
GAUSSIAN_HILLS_WITH_SAMPLED_LOCATIONS = [
    ("Donut", {"width": 20}),
    ("AsProbability", {}),  # Use donut as distribution,
    ("Random", 5),  # when sampling positions
    (
        "Gaussian",
        {
            "width": [2, 2, 2, 2, 2],  # We override the widths and heights
            "height": [1, 1, 1, 1, 1],
        },
    ),
    ("Combine", "Max"),  # combine with 'max', such that hills don't add to each other
]


# Mountain in horizon
MOUNTANS_IN_HORIZON = [
    ("Basic", 10),
    ("Add", 1.5),  # Get noise in [1.5, 2.5]
    ("Scale", 0.5),
    ("Donut", {"width": 30}),
    ("Combine", "Prod"),
]


# Explicit function of x
SINUS_X = [
    ("Function", "np.sin(2*np.pi*x/20.0)"),
]


# Explicit function of r=np.sqrt(x^2+y^2)
SINUS_R = [
    ("Function", "np.sin(2*np.pi*r/10.0)"),
]

# Explicit function of x and y
FUNCTION_XY = [
    ("Function", "5*(x/np.max(x))**2+np.sin(y/2)"),
]

# Rocks of different size
ROCKS = [
    ("Rocks", {}),
    ("Combine", {}),
]


# Rocks, unevenly scattered
SCATTERED_ROCKS = [
    ("Basic", 10),
    ("Scale", 10),
    ("Clip", {}),
    ("AsFactor", {}),
    ("Rocks", {}),
    ("Combine", {}),
    ("Scale", {}),
]


# Toy lunar surface example
LUNAR = [
    ("SetDistribution", "height=uniform(0,0.5)"),
    ("SetDistribution", "width=uniform(5,10)"),
    ("Random", 10),
    ("Donut", {}),
    ("Combine", "Max"),
    ("Sphere", {"width": 500}),
    ("ToPrimary", {}),
    ("Combine", {}),
]


# Save to folder
SAVE = [
    ("Basic", 15),
    ("Save", "Terrains/basic"),
]

# Load from folder
LOAD = [
    ("Load", "Terrains/basic"),
]


# Set position/extent
EXTENT = [
    ("Extent", [-10, 20, -10, 20]),
    ("Plane", {}),
]


# Use Octaves
GROUND_FROM_NOISE = [
    ("Octaves", {}),
    ("WeightedSum", {}),
]


# Use Octaves, and save
GROUND_FROM_NOISE_SAVE = [
    ("Octaves", {}),
    ("Save", "Terrains/octaves"),
    ("WeightedSum", {}),
]

# Load from single octaves, and construct different results
GROUND_FROM_NOISE_LOAD = [
    ("Load", "Terrains/octaves"),
    ("Random", "weights"),  # Special command to generate new weights
    ("WeightedSum", {}),
]


# Load from single octaves, and construct different results with set (approximate) slope and roughness
GROUND_FROM_NOISE_LOAD_SET_SLOPE_AND_ROUGHNESS = [
    ("Load", "Terrains/octaves"),
    ("Random", "weights"),  # Special command to generate new weights
    ("Slope", {}),
    ("SetSlope", 5),
    ("Roughness", {}),
    ("SetRoughness", 1.03),
    ("WeightedSum", {}),
]


# Sample slope from some distribution
GROUND_FROM_NOISE_LOAD_SAMPLE_SLOPE = [
    ("Load", "Terrains/octaves"),
    ("Random", "weights"),  # Special command to generate new weights
    ("Slope", {}),
    ("SetDistribution", "target_slope_deg=uniform(0,10)"),
    ("Sample", "target_slope_deg"),
    ("SetSlope", {}),
    ("Roughness", {}),
    ("SetRoughness", 1.03),
    ("WeightedSum", {}),
]

# Use Loop:2x2 and Stack.
# Could be used for parallelization, but is currently not
SPLIT_AND_STACK = [
    ("GridSize", 150),  # Hack, must half this
    ("Loop", "2x2"),
    ("Seed", "persistent_random"),  # Get same seed each loop, but different each run
    ("Basic", {}),
    ("WeightedSum", {}),
    ("EndLoop", {}),
    ("Stack", {}),
]


# Use Over to make flat at machine
FLAT_IN_CENTER = [
    ("Basic", {}),
    ("WeightedSum", {}),
    ("Cube", {"width": 5}),
    ("AsFactor", {}),
    ("Plane", {}),
    ("ToPrimary", {}),
    ("Compose", {}),
]


# Same, but meant to add to any other setting
AND_FLAT_IN_CENTER = [
    ("Cube", {"width": 5}),
    ("AsFactor", {}),
    ("Plane", {}),
    ("ToPrimary", {}),
    ("Compose", {}),
]


def main():
    """
    Script entry point for plot/renders of example configurations

    Usage:
    Run the script directly with Python:
        python heightfield_recipes_cfg.py
    Or run it inside Blender in background mode:
        blender --python heightfield_recipes_cfg.py --background

    Notes:
    - Rendering requires Blender and artificial_terrains package
    """
    current_module = globals()
    configs = {
        name: value
        for name, value in current_module.items()
        if name.isupper() and isinstance(value, list) and not name.startswith("AND_")
    }

    for name, config in configs.items():
        print(f"\n=== Running config: {name} ===")
        import artificial_terrains as at

        base_cfg = [
            ("Size", [30, 30]),
            ("GridSize", [300, 300]),
        ]

        plot_cfg = [
            ("Plot", {"filename_base": f"{name}", "folder": "example_plots"}),
        ]

        render_cfg = [
            ("BasicSetup", None),
            ("Holdout", None),
            ("Ground", {}),
            ("Camera", 45),
            ("Render", {"folder": "example_renders", "filename": f"{name}.png"}),
            ("ClearScene", None),
        ]

        # Run script for plots
        at.run(base_cfg + config + plot_cfg, verbose=True)

        # Try to run as blender script
        try:
            at.run(base_cfg + config + render_cfg, verbose=True)
        except ModuleNotFoundError:
            pass


if __name__ == "__main__":
    main()
