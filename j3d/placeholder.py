"""Shared placeholder texture used everywhere a texture has no pixels.

The canonical placeholder is TPHD's own 8x8 two-colour R5G6B5 checkerboard.
It is used for GTX/TPHD slots without a source texture, for missing external
BTI textures of GC BMDs and for image slots whose Blender image was removed.
"""

from __future__ import annotations

import numpy as np

PLACEHOLDER_SIZE = 8
PLACEHOLDER_LIGHT_RGB565 = 0xBBEF
PLACEHOLDER_DARK_RGB565 = 0xBDF7


def placeholder_rgb565_values():
    """8x8 array of the canonical placeholder's 16-bit R5G6B5 values."""
    xs, ys = np.meshgrid(np.arange(PLACEHOLDER_SIZE, dtype=np.int64),
                         np.arange(PLACEHOLDER_SIZE, dtype=np.int64))
    light = (((xs // 2) + (ys // 2)) & 1) == 0
    return np.where(light, np.uint16(PLACEHOLDER_LIGHT_RGB565),
                    np.uint16(PLACEHOLDER_DARK_RGB565))


def placeholder_rgba():
    """Return a fresh ``(8, 8, 4)`` uint8 RGBA copy of the placeholder."""
    values = placeholder_rgb565_values().astype(np.uint32)
    r = ((values >> 11) & 0x1F).astype(np.uint8)
    g = ((values >> 5) & 0x3F).astype(np.uint8)
    b = (values & 0x1F).astype(np.uint8)
    rgba = np.empty((PLACEHOLDER_SIZE, PLACEHOLDER_SIZE, 4), np.uint8)
    rgba[..., 0] = (r << 3) | (r >> 2)
    rgba[..., 1] = (g << 2) | (g >> 4)
    rgba[..., 2] = (b << 3) | (b >> 2)
    rgba[..., 3] = 255
    return rgba
