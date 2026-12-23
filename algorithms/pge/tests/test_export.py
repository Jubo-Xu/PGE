"""The matplotlib exporter: slice / 3D frames, round panels, timeline, videos, CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

import pge
from pge.visualization import geometry as G, record

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402

from pge.visualization import export as X  # noqa: E402

SURFACE = Path(__file__).resolve().parents[3] / "protocols/surface_code_memory/stim_dem/surface_d3r3p0.001.dem"


@pytest.fixture(scope="module")
def trace():
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel.from_file(SURFACE)
    est = pge.PGE(dem, over_grow_step=5, bits_per_step=4)
    dets = dem.compile_sampler(seed=3).sample(300)[0]
    flagged = est.decode_batch(dets).logical_error
    sel = list(flagged.nonzero()[0][:2]) + list((~flagged).nonzero()[0][:1])
    return record(est, dets[sel], dem=dem, name="export test")


def _last_step(shot):
    return max(e for e, ev in enumerate(shot["events"]) if ev["kind"] == "step")


def test_frame_slice_follows_the_event(trace):
    shot = trace.shots[0]
    e = _last_step(shot)
    ax = X.frame_slice(trace, 0, e)
    sc = X.prepare(trace, 0, e)
    r = G.follow_round(sc.L, shot["events"][e])
    assert ax.get_title(loc="left").startswith(f"round {r + 1}/")
    assert len(ax.collections) > 0
    # every detector of that round is drawn (one scatter holds the discs)
    sd = G.slice_data(trace.model, sc.L, r)
    sizes = [len(c.get_offsets()) for c in ax.collections]
    assert len(sd.dets) in sizes
    plt.close("all")
    # an explicit round and every option variant render
    for opt in (X.Options(envelope="rounds"), X.Options(envelope="none", background="none", labels=False),
                X.Options(colour="phase", keep_null=True, boundary=False, future=False)):
        X.frame_slice(trace, 0, e, 0, opt=opt)
    plt.close("all")


def test_frames_slice_panels(trace):
    R = trace.model["total_rounds"]
    fig = X.frames_slice(trace, 0, _last_step(trace.shots[0]), "all")
    assert sum(ax.get_visible() for ax in fig.axes) == R
    fig2 = X.frames_slice(trace, 0, 1, "fed", ncols=2)
    assert sum(ax.get_visible() for ax in fig2.axes) == trace.shots[0]["events"][1]["round"] + 1
    plt.close("all")


def test_frame_3d(trace):
    for opt in (X.Options(), X.Options(envelope="rounds", background="arrived"), X.Options(envelope="none", frontier=False)):
        ax = X.frame_3d(trace, 0, _last_step(trace.shots[0]), opt=opt)
        assert ax.name == "3d" and len(ax.collections) > 0
    plt.close("all")


def test_timeline(trace):
    ax = X.timeline(trace, current=(1, 3))
    assert len(ax.get_yticks()) == len(trace.shots)
    assert ax.get_xlim() == (0, trace.model["total_rounds"])
    plt.close("all")


def test_video(trace, tmp_path):
    gif = X.video(trace, 0, tmp_path / "s.gif", view="slice", every="round", fps=2, dpi=60)
    assert gif.exists() and gif.stat().st_size > 0
    if animation.FFMpegWriter.isAvailable():
        mp4 = X.video(trace, 1, tmp_path / "s.mp4", view="3d", every="step", fps=3, dpi=60)
        assert mp4.exists() and mp4.stat().st_size > 0
    else:
        with pytest.raises(RuntimeError):
            X.video(trace, 1, tmp_path / "s.mp4", every="round")


def test_cli(trace, tmp_path):
    trace.save(tmp_path / "t.json")
    for view in ("3d", "slice", "slices", "timeline"):
        out = tmp_path / f"{view}.png"
        assert X.main([str(tmp_path / "t.json"), "--view", view, "--shot", "1", "--out", str(out), "--dpi", "50"]) == 0
        assert out.stat().st_size > 0
    assert X.main([str(tmp_path / "t.json"), "--view", "slice", "--round", "2", "--rounds", "1,2",
                   "--out", str(tmp_path / "r.png"), "--dpi", "50", "--envelope", "rounds", "--no-labels"]) == 0
    with pytest.raises(SystemExit):
        X.main([str(tmp_path / "t.json")])
