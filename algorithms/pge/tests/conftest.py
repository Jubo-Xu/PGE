"""Shared fixtures: repo paths, the stored DEM instances, and pge_jit (the golden
model, bare-name imports) on sys.path; nothing else in the pge package adds it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ALGORITHMS = Path(__file__).resolve().parents[2]
REPO = ALGORITHMS.parent
PGE_JIT = ALGORITHMS / "pge_jit"
PROTOCOLS = REPO / "protocols"

for p in (str(ALGORITHMS), str(PGE_JIT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def stored_dems() -> list[Path]:
    """Every stored instance DEM under protocols/*/stim_dem."""
    return sorted(PROTOCOLS.glob("*/stim_dem/*.dem"))


def small_dems() -> list[Path]:
    """The instances the slow comparisons run on (one per protocol family)."""
    names = {
        "surface_d3r3p0.001", "surface_d5r5p0.001", "color_d3r3p0.001",
        "bb_n72d6r6p0.001", "cultivation_d3d9p0.001", "fold_f3p0.001",
    }
    return [p for p in stored_dems() if p.stem in names]


@pytest.fixture(scope="session")
def stim():
    return pytest.importorskip("stim")
