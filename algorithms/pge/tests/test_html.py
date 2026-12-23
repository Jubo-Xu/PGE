"""pge.visualization.write_html: self-contained file, embedded trace round trip,
and the app's data layer (node) replays every event."""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

import pge
from pge.visualization import Trace, record, render_html, write_html
from pge.visualization.html import APP_DIR

from conftest import PROTOCOLS

SURFACE = PROTOCOLS / "surface_code_memory" / "stim_dem" / "surface_d3r3p0.001.dem"

NODE_CHECK = r"""
const viz = require(process.argv[2]);
const trace = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));
const L = viz.data.layout(trace.model, 1.0);
if (L.segFault.length === 0) throw new Error('no segments');
let events = 0;
for (const shot of trace.shots) {
  for (let e = 0; e < shot.events.length; e++) {
    const rp = viz.data.replay(trace, shot, e, e % 2 === 1);
    const absorbed = Array.from(rp.cluster).filter(c => c >= 0).length;
    const live = shot.events[e].state.clusters.reduce((a, c) => a + c.faults.length, 0);
    if (absorbed !== live) throw new Error(`shot ${shot.index} event ${e}: ${absorbed} != ${live}`);
    if (typeof viz.data.describe(trace, shot, e) !== 'string') throw new Error('describe');
    events++;
  }
  viz.data.verdictText(trace, shot);
}
// 3D hull of a cube: 8 corners, 12 triangles, every face normal pointing outwards
const cube = [];
for (const x of [0, 1]) for (const y of [0, 1]) for (const z of [0, 1]) cube.push([x, y, z]);
const faces = viz.data.convexHull3(cube);
if (faces.length !== 12) throw new Error('cube hull ' + faces.length);
for (const [a, b, c] of faces) {
  const A = cube[a], B = cube[b], C = cube[c];
  const u = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], v = [C[0] - A[0], C[1] - A[1], C[2] - A[2]];
  const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const out = n[0] * (A[0] - 0.5) + n[1] * (A[1] - 0.5) + n[2] * (A[2] - 0.5);
  if (out <= 0) throw new Error('inward face');
}
// every valid cluster of the last event has a closed envelope (each edge in two faces)
const last = trace.shots[0].events[trace.shots[0].events.length - 1];
const rpl = viz.data.replay(trace, trace.shots[0], trace.shots[0].events.length - 1, false);
for (const en of viz.data.validEnvelopes(L, rpl, last.state.clusters, 0.4 * L.nnDist, 0.3, 30)) {
  const cnt = new Map();
  for (const f of en.faces) for (let k = 0; k < 3; k++) {
    const key = Math.min(f[k], f[(k + 1) % 3]) + ',' + Math.max(f[k], f[(k + 1) % 3]);
    cnt.set(key, (cnt.get(key) || 0) + 1);
  }
  for (const [k, v] of cnt) if (v !== 2) throw new Error('open envelope edge ' + k);
}
// slice data: every detector in exactly one round's slice, every hyperedge
// either entirely in one round (segments) or marked on each of its detectors
let nDets = 0, nSegs = 0, nCross = 0;
for (let r = 0; r < trace.model.total_rounds; r++) {
  const sd = viz.data.sliceData(trace.model, L, r);
  nDets += sd.dets.length; nSegs += sd.segs.length; nCross += sd.cross.length;
  for (const d of sd.dets) if (trace.model.det.round[d] !== r) throw new Error('slice det round');
}
if (nDets !== trace.model.n_det) throw new Error('slice dets ' + nDets);
if (nSegs + nCross === 0) throw new Error('empty slices');
// section of the unit cube's hull at y = 0.5: a square of area 1
const sec = viz.data.envelopeSection({ points: cube, faces }, 0.5);
if (!sec || sec.length !== 4) throw new Error('section ' + (sec && sec.length));
let area = 0;
for (let i = 0; i < sec.length; i++) { const p = sec[i], q = sec[(i + 1) % sec.length]; area += p[0] * q[1] - q[0] * p[1]; }
if (Math.abs(Math.abs(area) / 2 - 1) > 1e-9) throw new Error('section area ' + area / 2);
// timeline: one row per shot, x non-decreasing, arrivals at integer rounds
const rows = viz.data.timelineRows(trace);
if (rows.length !== trace.shots.length) throw new Error('rows');
for (const row of rows) {
  for (let i = 1; i < row.xs.length; i++) if (row.xs[i] < row.xs[i - 1]) throw new Error('timeline x order');
  row.ticks.forEach((t, e) => { if (t.kind === 'round' && t.x !== trace.shots[row.shot].events[e].round) throw new Error('arrival x'); });
}
console.log(events);
"""


@pytest.fixture(scope="module")
def trace():
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel.from_file(SURFACE)
    est = pge.PGE(dem, over_grow_step=5, bits_per_step=4)
    dets = dem.compile_sampler(seed=3).sample(200)[0]
    flagged = est.decode_batch(dets).logical_error
    sel = list(flagged.nonzero()[0][:2]) + list((~flagged).nonzero()[0][:2])
    return record(est, dets[sel], dem=dem, name="surface d3 test")


def test_file_is_self_contained(tmp_path, trace):
    path = write_html(trace, tmp_path / "view.html")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>")
    assert "<title>PGE growth: surface d3 test</title>" in text
    for name in ("three.min.js", "OrbitControls.js", "app.js", "style.css"):
        assert "__" not in name and name not in text.split("<body")[0][:0]  # placeholder sanity
    # vendored libraries and the app are inline, nothing is loaded from the network
    assert "THREE.OrbitControls" in text and "REVISION" in text
    assert "PGEViz" in text
    assert not re.search(r"<script[^>]*\bsrc=", text)
    assert "<link" not in text
    for key in ("__TITLE__", "__TRACE_JSON__", "/*__CSS__*/", "/*__THREE__*/", "/*__ORBIT__*/", "/*__APP__*/"):
        assert key not in text


def test_embedded_trace_round_trips(trace):
    text = render_html(trace, title="t")
    m = re.search(r'<script id="trace" type="application/json">(.*?)</script>', text, re.S)
    assert m
    embedded = json.loads(m.group(1).replace("<\\/script", "</script"))
    assert embedded == json.loads(trace.to_json())


def test_script_close_is_escaped(trace):
    tr = Trace(json.loads(trace.to_json()))
    tr.data["name"] = "evil </script><script>alert(1)"
    text = render_html(tr)
    assert "</script><script>alert" not in text
    assert "PGE growth: evil" in text and "<script>alert" not in text.split("<title>")[1].split("</title>")[0]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_app_data_layer_replays_trace(tmp_path, trace):
    subprocess.run(["node", "--check", str(APP_DIR / "app.js")], check=True)
    trace.save(tmp_path / "t.json")
    (tmp_path / "check.js").write_text(NODE_CHECK)
    out = subprocess.run(["node", str(tmp_path / "check.js"), str(APP_DIR / "app.js"), str(tmp_path / "t.json")],
                         check=True, capture_output=True, text=True)
    assert int(out.stdout.strip()) == sum(len(s["events"]) for s in trace.shots)
