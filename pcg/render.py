"""Render a tile grid to an RGB image for figures."""
import numpy as np
from . import tiles as T

_ZELDA_COLORS = {
    T.Z_SOLID:  (20, 33, 61),     # wall  - dark navy
    T.Z_FLOOR:  (232, 224, 207),  # floor - cream
    T.Z_PLAYER: (58, 134, 255),   # player - blue
    T.Z_KEY:    (255, 214, 10),   # key   - gold
    T.Z_DOOR:   (82, 183, 136),   # door  - green
    T.Z_ENEMY:  (230, 57, 70),    # enemy - red
}
_MAZE_COLORS = {
    T.M_WALL:  (20, 33, 61),
    T.M_FLOOR: (232, 224, 207),
}


def to_rgb(grid, domain="zelda"):
    """Return an (H, W, 3) uint8 image for a tile grid."""
    palette = _ZELDA_COLORS if domain == "zelda" else _MAZE_COLORS
    H, W = grid.shape
    img = np.zeros((H, W, 3), dtype=np.uint8)
    for tid, col in palette.items():
        img[grid == tid] = col
    return img
