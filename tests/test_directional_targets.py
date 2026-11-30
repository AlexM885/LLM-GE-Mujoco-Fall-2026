"""Directional emitter target cells (run_improved.directional_targets)."""
import math
import sys

import numpy as np

sys.path.append('./')
import run_improved as rim  # noqa: E402


def _archive(monkeypatch, cells, max_gap):
    monkeypatch.setattr(rim, "MAP_ELITES_ARCHIVE", {cell: object() for cell in cells})
    monkeypatch.setattr(rim, "DIRECTIONAL_TARGET_MAX_GAP", max_gap)
    np.random.seed(0)


def _gap(cell, cells):
    return min(math.dist(cell, c) for c in cells)


# a 4 x 4 block of elites near the middle of the grid, with one hole
BLOCK = [(x, y) for x in range(10, 14) for y in range(10, 14) if (x, y) != (11, 12)]


def test_frontier_targets_are_distinct_empty_cells_next_to_the_archive(monkeypatch):
    _archive(monkeypatch, BLOCK, 3.0)
    targets = rim.directional_targets(8)
    assert len(targets) == len(set(targets)) == 8
    assert all(t not in rim.MAP_ELITES_ARCHIVE for t in targets)
    assert all(_gap(t, BLOCK) <= 3.0 for t in targets)


def test_frontier_targets_favour_cells_with_occupied_neighbours(monkeypatch):
    # the hole has 8 occupied neighbours (weight 9), each of the ~60 other frontier cells far fewer
    hits = 0
    for seed in range(200):
        _archive(monkeypatch, BLOCK, 3.0)
        np.random.seed(seed)
        hits += (11, 12) in rim.directional_targets(1)
    assert hits > 200 / 60 * 2


def test_max_gap_zero_keeps_the_furthest_cells(monkeypatch):
    _archive(monkeypatch, BLOCK, 0)
    targets = rim.directional_targets(4)
    gaps = sorted((_gap((x, y), BLOCK) for x in range(rim.MAP_BINS) for y in range(rim.MAP_BINS)), reverse=True)
    assert sorted((_gap(t, BLOCK) for t in targets), reverse=True) == gaps[:4]


def test_no_empty_cell_that_close_falls_back_to_the_furthest_cells(monkeypatch):
    _archive(monkeypatch, BLOCK, 0.5)  # every empty cell is at least 1 cell away
    targets = rim.directional_targets(2)
    assert len(targets) == 2 and all(_gap(t, BLOCK) > 10 for t in targets)
