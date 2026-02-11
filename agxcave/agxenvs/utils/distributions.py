import numpy as np

# Distributions are mappings from random values in [0, 1) to desired ranges


def color_distribution(
    mean_color=(0.5, 0.5, 0.5),
    variation=0.1,
    random_list=None,
) -> tuple[float, float, float]:
    """Return distribution of colors

    Args:
      mean_color: [r, g, b]: Mean color, in rgb with values in [0, 1) range
      variation: (float): variation for each color, as +/-variation/2
      random_list (None) set random values explicitly as [r1, r2, r3] list

    Return:
      Tuple (r, g, b)
    """
    mean_color = np.array(mean_color, dtype=float)

    # TODO Handle mean color, e.g. range. Accept agx..Color?
    if random_list is None:
        random_list = np.random.rand(3)
    else:
        random_list = np.array(random_list, dtype=float)
        if random_list.shape != (3,):
            raise ValueError(f"random_list must be length 3, got shape {random_list.shape}")

    color = mean_color + variation * (random_list - 0.5)
    color = np.clip(color, 0.0, 1.0)

    return tuple(*color.tolist())
