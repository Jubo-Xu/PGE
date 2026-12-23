"""pge.visualization.geometry / palette equal the web app's data layer (app.js) on one trace; needs node."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import pge
from pge.visualization import geometry as G, palette as P, record
from pge.visualization.html import APP_DIR

SURFACE = Path(__file__).resolve().parents[3] / "protocols/surface_code_memory/stim_dem/surface_d3r3p0.001.dem"

DUMP = r"""
const viz = require(process.argv[2]);
const trace = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));
const D = viz.data, L = D.layout(trace.model, 1.0), out = {};
out.layout = { pos: Array.from(L.pos), segA: Array.from(L.segA), segB: Array.from(L.segB), segFault: Array.from(L.segFault),
               segPtr: Array.from(L.segPtr), hub: Array.from(L.hub), hasHub: Array.from(L.hasHub),
               faultRound: Array.from(L.faultRound), nnDist: L.nnDist };
out.palette = { PALETTE: D.PALETTE, PHASE_COLOUR: D.PHASE_COLOUR, COLOUR: D.COLOUR,
                lighter: D.PALETTE.map(D.lighter), shade: D.PALETTE.map(c => D.shade(c, 0.8)), darker: D.PALETTE.map(D.darker) };
out.slices = [];
for (let r = 0; r < trace.model.total_rounds; r++) {
  const sd = D.sliceData(trace.model, L, r);
  out.slices.push({ dets: sd.dets, segs: sd.segs, cross: sd.cross.map(m => [m.j, m.d, m.below, m.above]) });
}
out.shots = trace.shots.map(shot => {
  const xs = Array.from(D.eventX(shot));
  const events = shot.events.map((ev, e) => {
    const rp = D.replay(trace, shot, e, false);
    const clusters = ev.state.clusters;
    const margin = 0.42 * L.nnDist;
    const outlines = D.validOutlines(trace.model, L, rp, clusters, margin).map(o => ({ cluster: o.cluster, round: o.round, poly: o.poly }));
    const envs = D.validEnvelopes(L, rp, clusters, margin, Math.min(margin, 0.35), 30).map(en => {
      let volume = 0;   // signed tetrahedra from the origin
      for (const [a, b, c] of en.faces) {
        const A = en.points[a], B = en.points[b], C = en.points[c];
        volume += (A[0] * (B[1] * C[2] - B[2] * C[1]) - A[1] * (B[0] * C[2] - B[2] * C[0]) + A[2] * (B[0] * C[1] - B[1] * C[0])) / 6;
      }
      const sections = [];
      for (let r = 0; r < trace.model.total_rounds; r++) {
        const s = D.envelopeSection(en, r * L.roundSpacing);
        sections.push(s ? s : null);
      }
      return { cluster: en.cluster, nPoints: en.points.length, volume, sections, nEdges: en.edges.length };
    });
    return { phase: Array.from(rp.phase), step: Array.from(rp.step), cluster: Array.from(rp.cluster), detPhase: Array.from(rp.detPhase),
             nullFaults: Array.from(rp.nullFaults).sort((a, b) => a - b), abortedFrom: rp.abortedFrom, outlines, envs };
  });
  return { xs, events };
});
out.rows = D.timelineRows(trace).map(r => ({ verdict: r.verdict, roundsFed: r.roundsFed, kinds: r.ticks.map(t => t.kind) }));
process.stdout.write(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    if shutil.which("node") is None:
        pytest.skip("node not available")
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel.from_file(SURFACE)
    est = pge.PGE(dem, over_grow_step=5, bits_per_step=4)
    dets = dem.compile_sampler(seed=3).sample(300)[0]
    flagged = est.decode_batch(dets).logical_error
    sel = list(flagged.nonzero()[0][:3]) + list((~flagged).nonzero()[0][:2])
    trace = record(est, dets[sel], dem=dem, name="geometry test")
    tmp = tmp_path_factory.mktemp("geom")
    (tmp / "t.json").write_text(trace.to_json())
    (tmp / "dump.js").write_text(DUMP)
    out = subprocess.run(["node", str(tmp / "dump.js"), str(APP_DIR / "app.js"), str(tmp / "t.json")],
                         check=True, capture_output=True, text=True)
    return trace.data, json.loads(out.stdout)


def _poly_area(poly):
    a = 0.0
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        a += p[0] * q[1] - q[0] * p[1]
    return abs(a) / 2


def test_palette(pair):
    js = pair[1]["palette"]
    assert js["PALETTE"] == P.PALETTE
    assert js["PHASE_COLOUR"] == P.PHASE_COLOUR
    assert js["COLOUR"] == P.COLOUR
    assert js["lighter"] == [P.lighter(c) for c in P.PALETTE]
    assert js["shade"] == [P.shade(c, 0.8) for c in P.PALETTE]
    assert js["darker"] == [P.darker(c) for c in P.PALETTE]


def test_layout(pair):
    trace, js = pair
    L = G.layout(trace["model"], 1.0)
    jl = js["layout"]
    np.testing.assert_allclose(L.pos.ravel(), jl["pos"], atol=1e-5)
    np.testing.assert_allclose(L.seg_a.ravel(), jl["segA"], atol=1e-5)
    np.testing.assert_allclose(L.seg_b.ravel(), jl["segB"], atol=1e-5)
    assert L.seg_fault.tolist() == jl["segFault"]
    assert L.seg_ptr.tolist() == jl["segPtr"]
    np.testing.assert_allclose(L.hub.ravel(), jl["hub"], atol=1e-5)
    assert L.has_hub.astype(int).tolist() == jl["hasHub"]
    assert L.fault_round.tolist() == jl["faultRound"]
    assert abs(L.nn_dist - jl["nnDist"]) < 1e-5


def test_slices(pair):
    trace, js = pair
    L = G.layout(trace["model"], 1.0)
    for r, jsd in enumerate(js["slices"]):
        sd = G.slice_data(trace["model"], L, r)
        assert sd.dets == jsd["dets"]
        assert sd.segs == jsd["segs"]
        assert [list(m) for m in sd.cross] == jsd["cross"]


def test_replay_outlines_envelopes(pair):
    trace, js = pair
    L = G.layout(trace["model"], 1.0)
    margin = 0.42 * L.nn_dist
    n_env = 0
    for shot, jshot in zip(trace["shots"], js["shots"]):
        for e, jev in enumerate(jshot["events"]):
            rp = G.replay(trace, shot, e)
            assert rp.phase.tolist() == jev["phase"]
            assert rp.step.tolist() == jev["step"]
            assert rp.cluster.tolist() == jev["cluster"]
            assert rp.det_phase.tolist() == jev["detPhase"]
            assert sorted(rp.null_faults) == jev["nullFaults"]
            assert rp.aborted_from == jev["abortedFrom"]
            clusters = shot["events"][e]["state"]["clusters"]
            outlines = G.valid_outlines(trace["model"], L, rp, clusters, margin)
            assert len(outlines) == len(jev["outlines"])
            for o, jo in zip(outlines, jev["outlines"]):
                assert (o.cluster, o.round) == (jo["cluster"], jo["round"])
                np.testing.assert_allclose(np.asarray(o.poly), np.asarray(jo["poly"]), atol=1e-5)
            envs = G.valid_envelopes(L, rp, clusters, margin, min(margin, 0.35), 30)
            assert len(envs) == len(jev["envs"])
            for en, jen in zip(envs, jev["envs"]):
                n_env += 1
                assert en.cluster == jen["cluster"] and len(en.points) == jen["nPoints"]
                # the two hull algorithms triangulate differently; compare volume and sections
                assert abs(en.volume - jen["volume"]) < 1e-6 * max(1.0, en.volume)
                for r, jsec in enumerate(jen["sections"]):
                    sec = G.envelope_section(en, r * L.round_spacing)
                    if jsec is None:
                        assert sec is None
                    else:
                        assert sec is not None
                        assert abs(_poly_area(sec) - _poly_area(jsec)) < 1e-6
    assert n_env > 0


def test_timeline(pair):
    trace, js = pair
    rows = G.timeline_rows(trace)
    for row, jrow, jshot in zip(rows, js["rows"], js["shots"]):
        np.testing.assert_allclose(row.xs, jshot["xs"])
        assert row.verdict == jrow["verdict"] and row.rounds_fed == jrow["roundsFed"]
        assert [t[2] for t in row.ticks] == jrow["kinds"]
