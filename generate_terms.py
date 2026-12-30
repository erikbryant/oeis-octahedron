#!/usr/bin/env python3
"""Count the walks of a rolling octahedron directly.

    python3 generate_terms.py 20        print n and a(n) for n = 0 to 20

a(n) is the number of ways to roll a regular octahedron 2n times over its edges
on the triangular grid so that it ends on its starting cell exactly as it began.
Needs only Python 3.

How the octahedron is tracked. Color the grid points 1, 2, 3 so that every
triangle has one of each. Two opposite corners of the octahedron only ever touch
points of one color. A roll away from the point of color k keeps the other two
corners on the ground and replaces the third by its opposite. So "as it began"
means: each color was rolled away from an even number of times.

A cell is (x, y, kind, c): kind is 0 for a triangle pointing up and 1 for one
pointing down, and c is the color of its left (kind 0) or bottom (kind 1) point.
"""
import sys
from collections import defaultdict


def rolls(cell):
    """The three (color rolled away from, next cell) pairs of a cell."""
    x, y, kind, c = cell
    if kind == 0:
        return (((c + 1) % 3, (x - 1, y, 1, c)),            # over the left edge
                (c, (x, y, 1, (c + 1) % 3)),                # over the right edge
                ((c + 2) % 3, (x, y - 1, 1, (c + 2) % 3)))  # over the bottom edge
    return (((c + 1) % 3, (x + 1, y, 0, c)),
            ((c + 2) % 3, (x, y, 0, (c + 2) % 3)),
            (c, (x, y + 1, 0, (c + 1) % 3)))


START = (0, 0, 0, 0)


def states(n_max):
    """Yield, for n = 0..n_max, a dict (cell, parities) -> number of n-roll walks."""
    count = {(START, 0): 1}
    yield count
    for _ in range(n_max):
        new = defaultdict(int)
        for (cell, flips), c in count.items():
            for color, nxt in rolls(cell):
                new[nxt, flips ^ (1 << color)] += c
        count = new
        yield count


def terms(n_max):
    """Yield a(0), ..., a(n_max).

    Undoing a walk is again a walk, so a restoring walk of 2n rolls is two walks
    of n rolls that lead from the start to the same state."""
    for count in states(n_max):
        yield sum(c * c for c in count.values())


if __name__ == "__main__":
    for n, a in enumerate(terms(int(sys.argv[1]) if len(sys.argv) > 1 else 20)):
        print(n, a, flush=True)
