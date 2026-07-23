"""Causal helpers for inspecting WD2's active minimap route cue."""

from __future__ import annotations

import numpy as np
from PIL import Image


MINIMAP_BOX = (0.0, 0.67, 0.16, 1.0)


def route_colour_mask(image: Image.Image) -> np.ndarray:
    """Return a conservative fixed mask for the cyan WD2 navigation cue."""
    values = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = (values[..., index] for index in range(3))
    return (
        (blue >= 130)
        & (green >= 100)
        & (red <= 120)
        & (blue - red >= 55)
        & (green - red >= 25)
    )


def route_colour_likelihood(image: Image.Image) -> np.ndarray:
    """Return a soft, bounded likelihood for the cyan navigation cue.

    JPEG compression makes a single RGB cut-off unnecessarily brittle.  This
    deliberately remains a transparent colour heuristic (not a learned
    detector): cyan-like pixels receive a value near one, while red/yellow HUD
    pixels and dark map background are driven towards zero.
    """
    values = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    red, green, blue = (values[..., index] for index in range(3))
    # The active route is both bright and cyan: blue and green dominate red.
    chroma = np.minimum(blue - red, green - red)
    brightness = np.minimum(blue, green)
    return np.clip((chroma - 0.10) / 0.38, 0.0, 1.0) * np.clip((brightness - 0.30) / 0.50, 0.0, 1.0)


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Return 8-connected components as ``[row, column]`` coordinate arrays."""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    components: list[np.ndarray] = []
    for y, x in np.argwhere(mask):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        coordinates: list[tuple[int, int]] = []
        while stack:
            current_y, current_x = stack.pop()
            coordinates.append((current_y, current_x))
            for delta_y in (-1, 0, 1):
                for delta_x in (-1, 0, 1):
                    if not delta_y and not delta_x:
                        continue
                    next_y, next_x = current_y + delta_y, current_x + delta_x
                    if (
                        0 <= next_y < height
                        and 0 <= next_x < width
                        and mask[next_y, next_x]
                        and not seen[next_y, next_x]
                    ):
                        seen[next_y, next_x] = True
                        stack.append((next_y, next_x))
        components.append(np.asarray(coordinates, dtype=np.int32))
    return components


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask containing only the largest connected component."""
    components = connected_components(mask)
    result = np.zeros_like(mask, dtype=bool)
    if not components:
        return result
    selected = max(components, key=len)
    result[selected[:, 0], selected[:, 1]] = True
    return result
