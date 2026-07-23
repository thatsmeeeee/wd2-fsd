from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_minimap_route_observability.py"
SPEC = importlib.util.spec_from_file_location("minimap_route_observability", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_route_colour_mask_is_selective_for_cyan_navigation_colours() -> None:
    image = Image.fromarray(
        np.array([[[80, 160, 210], [110, 110, 110], [160, 90, 80]]], dtype=np.uint8)
    )
    assert MODULE.route_colour_mask(image).tolist() == [[True, False, False]]


def test_component_sizes_uses_eight_connectivity() -> None:
    mask = np.array([[True, False, False], [False, True, False], [False, False, True]])
    assert MODULE.component_sizes(mask) == [3]
