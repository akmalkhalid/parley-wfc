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
# lock-and-key domain (pcg/lockkey.py): extra keys, doors and the goal
_LOCKKEY_COLORS = dict(_ZELDA_COLORS)
_LOCKKEY_COLORS.update({
    6:  (255, 159, 28),    # key 2  - orange
    7:  (0, 180, 216),     # door 2 - cyan
    8:  (255, 143, 171),   # key 3  - pink
    9:  (170, 220, 90),    # door 3 - lime
    10: (157, 78, 221),    # goal   - purple
})
# Sokoban (pcg/sokoban.py)
_SOKOBAN_COLORS = {
    0: (20, 33, 61),       # wall
    1: (233, 224, 205),    # floor
    2: (58, 134, 255),     # player
    3: (166, 99, 47),      # box
    4: (82, 183, 136),     # goal
    5: (45, 106, 79),      # box on goal
    6: (0, 180, 216),      # player on goal
}
# platformer (pcg/platformer.py), side view
_PLATFORMER_COLORS = {
    0: (94, 60, 42),       # solid
    1: (202, 233, 255),    # air
    2: (58, 134, 255),     # start
    3: (45, 106, 79),      # goal
    4: (255, 190, 11),     # coin
}
_MAZE_COLORS = {
    T.M_WALL:  (20, 33, 61),
    T.M_FLOOR: (232, 224, 207),
}


def to_rgb(grid, domain="zelda"):
    """Return an (H, W, 3) uint8 image for a tile grid."""
    palette = {"zelda": _ZELDA_COLORS, "lockkey": _LOCKKEY_COLORS,
               "sokoban": _SOKOBAN_COLORS,
               "platformer": _PLATFORMER_COLORS}.get(domain, _MAZE_COLORS)
    H, W = grid.shape
    img = np.zeros((H, W, 3), dtype=np.uint8)
    for tid, col in palette.items():
        img[grid == tid] = col
    return img
