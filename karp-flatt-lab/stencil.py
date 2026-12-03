"""Stencil kernel shared by Task 2 and Task 3: 5-point average on a torus of bytes."""
import hashlib

from kf_common import machine_seed

WIDTH = 1024
STEPS = 500


def initial_grid(height):
    return hashlib.shake_256(machine_seed().encode()).digest(WIDTH * height)


def relax(block, rows):
    """`block` holds one ghost row, `rows` real rows, then one ghost row."""
    w = WIDTH
    out = bytearray()
    for r in range(1, rows + 1):
        up = block[(r - 1) * w:r * w]
        mid = block[r * w:(r + 1) * w]
        down = block[(r + 1) * w:(r + 2) * w]
        left = mid[-1:] + mid[:-1]
        right = mid[1:] + mid[:1]
        out += bytes([(a + b + c + d + f) // 5
                      for a, b, c, d, f in zip(up, down, mid, left, right)])
    return bytes(out)


def bounds(height, p):
    return [(height * i // p, height * (i + 1) // p) for i in range(p)]


def with_ghosts(grid, a, b, height):
    w = WIDTH
    top = (a - 1) % height
    bottom = b % height
    return b"".join((grid[top * w:(top + 1) * w], grid[a * w:b * w],
                     grid[bottom * w:(bottom + 1) * w]))
