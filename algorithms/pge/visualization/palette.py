"""Colours of the visualisation; ``app/app.js`` holds the same constants (tests compare them).

One colour per cluster (``PALETTE``, no reds / purples), a lighter shade for the
over-grow additions, fired detectors red, null vectors purple, frontier blue.
"""

from __future__ import annotations

import math

PALETTE = ['#2a78d6', '#eb6834', '#2e9e8f', '#c9a227', '#3949ab', '#00897b', '#6d4c41',
           '#7cb342', '#00acc1', '#fb8c00', '#43a047', '#1e88e5', '#8d6e63', '#c0ca33',
           '#039be5', '#5d4037', '#26a69a', '#f9a825']
PHASE_COLOUR = {"growing": '#eb6834', "overgrow": '#c9a227', "done": '#2e7d32', "paused": '#607d8b'}
COLOUR = {"fired": '#e8262b', "firedRim": '#5a0e10', "idle": '#9a9a94', "future": '#d8d8d2',
          "background": '#b4b4ae', "backgroundFuture": '#d4d4ce', "nullvec": '#7b1fa2', "frontier": '#3b8beb'}
VERDICT_COLOUR = {"reject": '#c62828', "flagged": '#ef6c00', "accept": '#2e7d32'}
OVERGROW_LIGHT = 0.45   # over-grow parts: the cluster colour mixed with this much white
BACKGROUND = '#f6f6f4'


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    v = int(hex_colour[1:], 16)
    return v >> 16, (v >> 8) & 255, v & 255


def _hex(r: float, g: float, b: float) -> str:
    # round half up, as JavaScript's Math.round does (Python's round is half-even)
    return '#%02x%02x%02x' % tuple(int(math.floor(v + 0.5)) for v in (r, g, b))


def cluster_colour(cluster_id: int) -> str:
    return PALETTE[cluster_id % len(PALETTE)]


def mix_white(hex_colour: str, t: float) -> str:
    r, g, b = _rgb(hex_colour)
    return _hex(r + (255 - r) * t, g + (255 - g) * t, b + (255 - b) * t)


def lighter(hex_colour: str) -> str:
    return mix_white(hex_colour, OVERGROW_LIGHT)


def shade(hex_colour: str, f: float) -> str:
    """Scale every channel by ``f`` (< 1 darkens)."""
    r, g, b = _rgb(hex_colour)
    return _hex(r * f, g * f, b * f)


def darker(hex_colour: str) -> str:
    return shade(hex_colour, 0.65)


def with_alpha(hex_colour: str, alpha: float) -> tuple[float, float, float, float]:
    r, g, b = _rgb(hex_colour)
    return r / 255, g / 255, b / 255, alpha
