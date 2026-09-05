"""Tile definitions and the designed input examples used across the paper.

Two domains are used:
  * Zelda  -- dungeon layouts with a unique player/key/door and enemies. The
             interesting properties (playability) are *global*.
  * Maze   -- connectivity maps whose desired property (a single traversable
             region) emerges from *local* adjacency, so plain WFC already
             does well. Used as a control.
"""
import numpy as np

# ----------------------------------------------------------------------------
# Zelda tile ids
# ----------------------------------------------------------------------------
Z_SOLID = 0    # wall  (rendered dark)
Z_FLOOR = 1    # floor (rendered light)
Z_PLAYER = 2   # player (blue)
Z_KEY = 3      # key    (gold)
Z_DOOR = 4     # door   (green)
Z_ENEMY = 5    # enemy  (red)

ZELDA_TILES = (Z_SOLID, Z_FLOOR, Z_PLAYER, Z_KEY, Z_DOOR, Z_ENEMY)
# Tiles the player can stand on / traverse.
ZELDA_PASSABLE = (Z_FLOOR, Z_PLAYER, Z_KEY, Z_DOOR, Z_ENEMY)
# The three unique gameplay entities that must appear exactly once.
ZELDA_UNIQUE = (Z_PLAYER, Z_KEY, Z_DOOR)
ZELDA_MAX_ENEMIES = 25

# A small designed dungeon example. WFC learns 2x2 adjacency patterns from it.
ZELDA_CANONICAL = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 2, 1, 1, 0, 1, 1, 0],
    [0, 1, 0, 1, 0, 1, 5, 0],
    [0, 1, 0, 1, 1, 1, 4, 0],
    [0, 1, 1, 0, 0, 0, 1, 0],
    [0, 3, 1, 1, 1, 0, 1, 0],
    [0, 1, 0, 0, 1, 5, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
], dtype=np.int64)

# A second, structurally different dungeon example (rooms + corridors), used
# for the input-robustness study.
ZELDA_CANONICAL_2 = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 1, 0],
    [0, 0, 0, 1, 1, 1, 1, 0],
    [0, 1, 1, 1, 0, 0, 3, 0],
    [0, 5, 1, 0, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
], dtype=np.int64)

# ----------------------------------------------------------------------------
# Maze tile ids
# ----------------------------------------------------------------------------
M_WALL = 0
M_FLOOR = 1
MAZE_PASSABLE = (M_FLOOR,)

MAZE_CANONICAL = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 1, 0, 1, 0, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 1, 0, 1, 0, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 1, 0, 1, 0, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
], dtype=np.int64)
