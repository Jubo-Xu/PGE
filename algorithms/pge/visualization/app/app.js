/* PGE growth visualiser: renders a trace (pge/visualization/trace.py) as a 3D
 * hypergraph over (x, y, round) that grows event by event.  PGEViz.data = pure
 * data functions (no DOM / three.js, testable with node; Python twin in
 * geometry.py); PGEViz.App = the three.js scene, the slice view and the panel.
 */
(function (root) {
  'use strict';

  // ------------------------------------------------------------ data layer
  // Cluster colours: no red (fired detectors) and no purple (null vectors).
  const PALETTE = ['#2a78d6', '#eb6834', '#2e9e8f', '#c9a227', '#3949ab', '#00897b', '#6d4c41',
                   '#7cb342', '#00acc1', '#fb8c00', '#43a047', '#1e88e5', '#8d6e63', '#c0ca33',
                   '#039be5', '#5d4037', '#26a69a', '#f9a825'];
  const PHASE_COLOUR = { growing: '#eb6834', overgrow: '#c9a227', done: '#2e7d32', paused: '#607d8b' };
  const COLOUR = { fired: '#e8262b', firedRim: '#5a0e10', idle: '#9a9a94', future: '#d8d8d2', background: '#b4b4ae',
                   backgroundFuture: '#d4d4ce', nullvec: '#7b1fa2', frontier: '#3b8beb' };
  const OVERGROW_LIGHT = 0.45;   // over-grow parts: the cluster colour mixed with this much white

  function gapValue(x) {
    if (typeof x === 'string') return x === '-inf' ? -Infinity : Infinity;
    return x == null ? Infinity : x;
  }
  function fmtGap(x) {
    const v = gapValue(x);
    if (v === Infinity) return '\u221e';
    if (v === -Infinity) return '\u2212\u221e';
    return v.toFixed(2);
  }
  function clusterColour(id) { return PALETTE[((id % PALETTE.length) + PALETTE.length) % PALETTE.length]; }
  function mixWhite(hex, t) {
    const v = parseInt(hex.slice(1), 16);
    const ch = (x) => Math.round(x + (255 - x) * t).toString(16).padStart(2, '0');
    return '#' + ch(v >> 16) + ch((v >> 8) & 255) + ch(v & 255);
  }
  function lighter(hex) { return mixWhite(hex, OVERGROW_LIGHT); }
  function shade(hex, f) {   // scale every channel by f < 1
    const v = parseInt(hex.slice(1), 16);
    const ch = (x) => Math.round(x * f).toString(16).padStart(2, '0');
    return '#' + ch(v >> 16) + ch((v >> 8) & 255) + ch(v & 255);
  }
  function darker(hex) { return shade(hex, 0.65); }

  // 2D convex hull (monotone chain) of [x, z] points, counter-clockwise, no repeats.
  function convexHull(points) {
    const pts = points.slice().sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    if (pts.length <= 2) return pts;
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lower = [];
    for (const p of pts) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop(); lower.push(p); }
    const upper = [];
    for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop(); upper.push(p); }
    lower.pop(); upper.pop();
    return lower.concat(upper);
  }

  // Per valid cluster and round: convex hull of its growth-phase detectors,
  // each padded by a 16-point ring of radius `margin`.
  function validOutlines(model, L, rp, clusters, margin) {
    const out = [];
    for (const c of clusters) {
      if (c.phase === 'growing') continue;
      const byRound = new Map();
      for (const d of c.dets) {
        if (rp.detPhase[d] !== 1) continue;
        const r = model.det.round[d];
        if (!byRound.has(r)) byRound.set(r, []);
        byRound.get(r).push(d);
      }
      for (const [r, ds] of byRound) {
        const pts = [];
        for (const d of ds) for (let k = 0; k < 16; k++) {
          const ang = 2 * Math.PI * k / 16;
          pts.push([L.pos[3 * d] + margin * Math.cos(ang), L.pos[3 * d + 2] + margin * Math.sin(ang)]);
        }
        out.push({ cluster: c.id, round: r, y: r * L.roundSpacing, poly: convexHull(pts) });
      }
    }
    return out;
  }
  // 3D convex hull (quickhull): triangles as index triples, counter-clockwise
  // seen from outside; [] when the points are degenerate.
  function convexHull3(pts, eps) {
    const n = pts.length;
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const norm = (v) => Math.hypot(v[0], v[1], v[2]);
    if (n < 4) return [];
    let i0 = 0, i1 = 0;
    for (let i = 1; i < n; i++) { if (pts[i][0] < pts[i0][0]) i0 = i; if (pts[i][0] > pts[i1][0]) i1 = i; }
    if (i0 === i1) return [];
    const scale = norm(sub(pts[i1], pts[i0]));
    eps = (eps === undefined ? 1e-9 : eps) * scale;
    const d01 = sub(pts[i1], pts[i0]);
    let i2 = -1, best = eps * scale;
    for (let i = 0; i < n; i++) { const d = norm(cross(d01, sub(pts[i], pts[i0]))); if (d > best) { best = d; i2 = i; } }
    if (i2 < 0) return [];
    const nrm = cross(d01, sub(pts[i2], pts[i0]));
    const nl = norm(nrm);
    let i3 = -1; best = eps * nl;
    for (let i = 0; i < n; i++) { const d = Math.abs(dot(nrm, sub(pts[i], pts[i0]))); if (d > best) { best = d; i3 = i; } }
    if (i3 < 0) return [];
    const makeFace = (a, b, c) => {
      const v = cross(sub(pts[b], pts[a]), sub(pts[c], pts[a]));
      const l = norm(v) || 1;
      const u = [v[0] / l, v[1] / l, v[2] / l];
      return { v: [a, b, c], n: u, off: dot(u, pts[a]), out: [] };
    };
    const dist = (f, p) => dot(f.n, p) - f.off;
    let faces = [[i0, i1, i2, i3], [i0, i1, i3, i2], [i0, i2, i3, i1], [i1, i2, i3, i0]].map(([a, b, c, d]) => {
      let f = makeFace(a, b, c);
      if (dist(f, pts[d]) > 0) f = makeFace(a, c, b);
      return f;
    });
    const assign = (idx, fs) => {
      for (const i of idx) {
        let bf = null, bd = eps;
        for (const f of fs) { const d = dist(f, pts[i]); if (d > bd) { bd = d; bf = f; } }
        if (bf) bf.out.push(i);
      }
    };
    const rest = [];
    for (let i = 0; i < n; i++) if (i !== i0 && i !== i1 && i !== i2 && i !== i3) rest.push(i);
    assign(rest, faces);
    for (let guard = 0; guard < 4 * n + 16; guard++) {
      let f = null;
      for (const g of faces) if (g.out.length) { f = g; break; }
      if (!f) break;
      let p = -1, bd = -1;
      for (const i of f.out) { const d = dist(f, pts[i]); if (d > bd) { bd = d; p = i; } }
      const visible = new Set();
      for (const g of faces) if (dist(g, pts[p]) > eps) visible.add(g);
      const owner = new Map();
      for (const g of faces) for (let k = 0; k < 3; k++) owner.set(g.v[k] + ',' + g.v[(k + 1) % 3], g);
      const fresh = [], orphans = [];
      for (const g of visible) {
        for (const i of g.out) if (i !== p) orphans.push(i);
        for (let k = 0; k < 3; k++) {
          const u = g.v[k], w = g.v[(k + 1) % 3];
          const twin = owner.get(w + ',' + u);
          if (twin && !visible.has(twin)) fresh.push(makeFace(u, w, p));
        }
      }
      faces = faces.filter(g => !visible.has(g)).concat(fresh);
      assign(orphans, fresh);
    }
    return faces.map(f => f.v);
  }

  // Per valid cluster: one 3D hull over its growth-phase detectors, each padded
  // by a 14-point polyhedron (`margin` in x / z, `yMargin` along the round
  // axis); returns points, faces and feature edges (faces bending > `angleDeg`).
  function validEnvelopes(L, rp, clusters, margin, yMargin, angleDeg) {
    const out = [];
    const s = 1 / Math.sqrt(3);
    const offs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
      [s, s, s], [s, s, -s], [s, -s, s], [s, -s, -s], [-s, s, s], [-s, s, -s], [-s, -s, s], [-s, -s, -s]];
    const cosMin = Math.cos(angleDeg * Math.PI / 180);
    for (const c of clusters) {
      if (c.phase === 'growing') continue;
      const pts = [];
      for (const d of c.dets) {
        if (rp.detPhase[d] !== 1) continue;
        const x = L.pos[3 * d], y = L.pos[3 * d + 1], z = L.pos[3 * d + 2];
        for (const o of offs) pts.push([x + margin * o[0], y + yMargin * o[1], z + margin * o[2]]);
      }
      const faces = convexHull3(pts);
      if (!faces.length) continue;
      const normals = faces.map((f) => {
        const a = pts[f[0]], b = pts[f[1]], q = pts[f[2]];
        const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], v = [q[0] - a[0], q[1] - a[1], q[2] - a[2]];
        const nv = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        const l = Math.hypot(nv[0], nv[1], nv[2]) || 1;
        return [nv[0] / l, nv[1] / l, nv[2] / l];
      });
      const owner = new Map();
      faces.forEach((f, fi) => { for (let k = 0; k < 3; k++) owner.set(f[k] + ',' + f[(k + 1) % 3], fi); });
      const edges = [];
      faces.forEach((f, fi) => {
        for (let k = 0; k < 3; k++) {
          const u = f[k], w = f[(k + 1) % 3];
          if (u > w) continue;
          const tw = owner.get(w + ',' + u);
          if (tw === undefined) continue;
          const na = normals[fi], nb = normals[tw];
          if (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] < cosMin) edges.push([u, w]);
        }
      });
      out.push({ cluster: c.id, points: pts, faces, edges });
    }
    return out;
  }
  function obsList(mask) {
    const out = [];
    for (let l = 0; l < 64 && mask; l++, mask = Math.floor(mask / 2)) if (mask % 2 === 1) out.push('L' + l);
    return out;
  }

  // Scene geometry of the hypergraph.  World axes: X = detector x, Z =
  // detector y, Y (up) = round * spacing.  xy is centred and scaled to 10 units.
  function layout(model, roundSpacing) {
    const n = model.n_det, xs = model.det.x, ys = model.det.y, rs = model.det.round;
    let minx = Infinity, maxx = -Infinity, miny = Infinity, maxy = -Infinity;
    for (let d = 0; d < n; d++) {
      minx = Math.min(minx, xs[d]); maxx = Math.max(maxx, xs[d]);
      miny = Math.min(miny, ys[d]); maxy = Math.max(maxy, ys[d]);
    }
    const extent = Math.max(maxx - minx, maxy - miny, 1e-9);
    const scale = 10 / extent, cx = (minx + maxx) / 2, cy = (miny + maxy) / 2;
    const pos = new Float32Array(3 * n);
    for (let d = 0; d < n; d++) {
      pos[3 * d] = (xs[d] - cx) * scale;
      pos[3 * d + 1] = rs[d] * roundSpacing;
      pos[3 * d + 2] = (ys[d] - cy) * scale;
    }
    // Hyperedge segments: 1 detector -> a stub pointing away from the centre,
    // 2 -> the segment, >= 3 -> hub at the centroid plus spokes.
    const ptr = model.fault.det_ptr, fdet = model.fault.det, nf = model.n_faults;
    const segA = [], segB = [], segFault = [], hub = new Float32Array(3 * nf), hasHub = new Uint8Array(nf);
    const faultRound = new Int32Array(nf);
    for (let j = 0; j < nf; j++) {
      const a = ptr[j], b = ptr[j + 1], k = b - a;
      let hx = 0, hy = 0, hz = 0, rmax = -1;
      for (let p = a; p < b; p++) {
        const d = fdet[p];
        hx += pos[3 * d]; hy += pos[3 * d + 1]; hz += pos[3 * d + 2];
        rmax = Math.max(rmax, rs[d]);
      }
      faultRound[j] = rmax;
      if (k === 0) continue;
      hx /= k; hy /= k; hz /= k;
      if (k === 1) {
        const d = fdet[a];
        let dx = pos[3 * d], dz = pos[3 * d + 2];
        const len = Math.hypot(dx, dz) || 1;
        dx /= len; dz /= len;
        segA.push(pos[3 * d], pos[3 * d + 1], pos[3 * d + 2]);
        segB.push(pos[3 * d] + 0.45 * dx, pos[3 * d + 1] - 0.15 * roundSpacing, pos[3 * d + 2] + 0.45 * dz);
        segFault.push(j);
      } else if (k === 2) {
        const d0 = fdet[a], d1 = fdet[a + 1];
        segA.push(pos[3 * d0], pos[3 * d0 + 1], pos[3 * d0 + 2]);
        segB.push(pos[3 * d1], pos[3 * d1 + 1], pos[3 * d1 + 2]);
        segFault.push(j);
      } else {
        hub[3 * j] = hx; hub[3 * j + 1] = hy; hub[3 * j + 2] = hz; hasHub[j] = 1;
        for (let p = a; p < b; p++) {
          const d = fdet[p];
          segA.push(hx, hy, hz);
          segB.push(pos[3 * d], pos[3 * d + 1], pos[3 * d + 2]);
          segFault.push(j);
        }
      }
    }
    // segments of each fault: CSR
    const segPtr = new Int32Array(nf + 1);
    for (const j of segFault) segPtr[j + 1]++;
    for (let j = 0; j < nf; j++) segPtr[j + 1] += segPtr[j];
    // median nearest-neighbour distance: padding radius of the outlines
    const nn = [];
    for (let d = 0; d < n; d++) {
      let best = Infinity;
      for (let e = 0; e < n; e++) {
        if (e === d) continue;
        const dd = Math.hypot(pos[3 * d] - pos[3 * e], pos[3 * d + 1] - pos[3 * e + 1], pos[3 * d + 2] - pos[3 * e + 2]);
        if (dd < best) best = dd;
      }
      if (best < Infinity) nn.push(best);
    }
    nn.sort((a, b) => a - b);
    const nnDist = nn.length ? nn[nn.length >> 1] : 1;
    return {
      pos, segA: new Float32Array(segA), segB: new Float32Array(segB), segFault: new Int32Array(segFault),
      segPtr, hub, hasHub, faultRound, roundSpacing, nnDist,
      bounds: { minx: -5, maxx: 5, minz: -5, maxz: 5, miny: 0, maxy: (model.total_rounds - 1) * roundSpacing },
    };
  }

  // Events replayed up to e: fault phase (0 free, 1 absorbed while growing,
  // 2 while over-growing), absorbing step / cluster, highlighted null vectors.
  function replay(trace, shot, e, keepNull) {
    const nf = trace.model.n_faults, events = shot.events;
    const phase = new Uint8Array(nf), step = new Int32Array(nf).fill(-1), absorbedBy = new Int32Array(nf).fill(-1);
    const nullFaults = new Set(), allNull = [];
    for (let i = 0; i <= e; i++) {
      const ev = events[i];
      if (ev.kind !== 'step') continue;
      const pre = ev.explained || (ev.cluster != null && ev.state.clusters.some(c => c.id === ev.cluster && c.phase === 'growing'));
      for (const j of ev.faults) { phase[j] = pre ? 1 : 2; step[j] = ev.step; absorbedBy[j] = ev.cluster; }
      for (const nv of ev.null_vectors) allNull.push(nv);
    }
    const ev = events[e];
    let highlighted = [];
    if (ev.kind === 'step') highlighted = ev.null_vectors;
    else if (ev.kind === 'decision' && ev.null_vector) highlighted = [ev.null_vector];
    if (keepNull) highlighted = allNull;
    for (const nv of highlighted) for (const j of nv.faults) nullFaults.add(j);
    // current cluster of each fault from the state (merges relabel)
    const cluster = new Int32Array(nf).fill(-1);
    for (const c of ev.state.clusters) for (const j of c.faults) cluster[j] = c.id;
    // detector phase: 1 reached while growing (or fired and owned), 2 by over-grow only
    const nd = trace.model.n_det, ptr = trace.model.fault.det_ptr, fdet = trace.model.fault.det;
    const detPhase = new Uint8Array(nd);
    for (let j = 0; j < nf; j++) {
      const p = phase[j];
      if (!p) continue;
      for (let q = ptr[j]; q < ptr[j + 1]; q++) { const d = fdet[q]; if (p === 1 || detPhase[d] === 0) detPhase[d] = p; }
    }
    for (const d of shot.fired) if (ev.state.owner[d] >= 0) detPhase[d] = 1;
    const decidedHere = ev.kind === 'decision';
    return { phase, step, absorbedBy, cluster, detPhase, nullFaults, highlighted, allNull, round: ev.round,
             abortedFrom: decidedHere ? shot.rounds_fed : trace.model.total_rounds };
  }

  function describe(trace, shot, e) {
    const ev = shot.events[e], R = trace.model.total_rounds, ogs = trace.params.over_grow_step;
    const lines = [];
    const where = `round ${ev.round < 0 ? '-' : ev.round + 1 + '/' + R}, step ${ev.step}`;
    if (ev.kind === 'begin') {
      lines.push(`<span class="kind">Shot ${shot.index} begins</span>`, `${shot.fired.length} detectors will fire`);
    } else if (ev.kind === 'round') {
      lines.push(`<span class="kind">Round ${ev.round + 1}/${R} arrived</span> (${ev.dets.length} detectors)`);
      lines.push(`fired: ${ev.fired.length ? ev.fired.join(', ') : 'none'}`);
      if (ev.seeded.length) lines.push(`seeded clusters: ${ev.seeded.map(c => 'C' + c).join(', ')}`);
      if (ev.woken.length) lines.push(`woken (awaited round arrived): ${ev.woken.map(c => 'C' + c).join(', ')}`);
    } else if (ev.kind === 'step') {
      const c = ev.state.clusters.find(c => c.id === ev.cluster);
      lines.push(`<span class="kind">Step ${ev.step}</span>: C${ev.cluster} absorbed ${ev.faults.length} hyperedge${ev.faults.length === 1 ? '' : 's'}`
                 + (ev.faults.length ? ` [${ev.faults.join(', ')}]` : ''));
      if (ev.merged.length) lines.push(`merged ${ev.merged.map(c => 'C' + c).join(', ')} into C${ev.cluster}`);
      if (ev.explained) lines.push(`syndrome explained: over-grow of ${ogs} step${ogs === 1 ? '' : 's'} starts`);
      else if (c && c.phase === 'overgrow') lines.push(`over-grow ${c.overgrow_used}/${ogs}`);
      if (ev.finished) lines.push(`over-grow finished: cluster done, gap ${fmtGap(c ? c.gap : null)}`);
      if (ev.paused) lines.push(`paused: next candidate needs round ${ev.unblock_round + 1}`);
      for (const nv of ev.null_vectors)
        lines.push(`<span class="reject">logical null vector</span>: ${nv.faults.length} faults, weight ${nv.weight.toFixed(2)}, flips ${obsList(nv.flip).join(' ') || '-'}`);
    } else if (ev.kind === 'decision') {
      const what = ev.stuck ? 'STUCK (inconsistent syndrome)' : (ev.rejected ? 'REJECTED' : 'DECIDED');
      lines.push(`<span class="reject">${what}</span> at ${where}`);
      if (ev.null_vector) lines.push(`by a null vector of ${ev.null_vector.faults.length} faults, weight ${ev.null_vector.weight.toFixed(2)}, flips ${obsList(ev.null_vector.flip).join(' ')}`);
      if (shot.rounds_fed < R) lines.push(`${R - shot.rounds_fed} round${R - shot.rounds_fed === 1 ? '' : 's'} never fed (early rejection)`);
    } else if (ev.kind === 'end') {
      lines.push(`<span class="accept">All rounds fed, nothing left to grow</span>`);
      lines.push(shot.rejected ? `logical error flagged, gap ${fmtGap(shot.gap)}` : `accepted, gap ${fmtGap(shot.gap)}`);
    }
    lines.push(`<span class="small">${where}; block gap ${fmtGap(ev.gap)}</span>`);
    return lines.join('\n');
  }

  function verdictText(trace, shot) {
    const R = trace.model.total_rounds;
    if (shot.decided) {
      const what = shot.stuck ? 'stuck' : 'rejected';
      return `<span class="reject">${what}</span> at round ${shot.decision_round + 1}/${R}, step ${shot.decision_step}`
             + (shot.rounds_fed < R ? ` (${R - shot.rounds_fed} rounds saved)` : '');
    }
    if (shot.rejected) return `<span class="reject">logical error flagged</span>, gap ${fmtGap(shot.gap)}, ${shot.n_steps} steps`;
    return `<span class="accept">accepted</span>, gap ${fmtGap(shot.gap)}, ${shot.n_steps} steps`;
  }

  // ---- slice view and timeline (pure helpers)

  // Slice of round r: its detectors, in-round hyperedges (layout segment
  // indices) and a marker per detector for hyperedges continuing below / above.
  function sliceData(model, L, r) {
    const rs = model.det.round, ptr = model.fault.det_ptr, fdet = model.fault.det;
    const dets = [];
    for (let d = 0; d < model.n_det; d++) if (rs[d] === r) dets.push(d);
    const segs = [], cross = [];
    for (let j = 0; j < model.n_faults; j++) {
      let here = false, below = false, above = false;
      for (let p = ptr[j]; p < ptr[j + 1]; p++) {
        const q = rs[fdet[p]];
        if (q === r) here = true; else if (q < r) below = true; else above = true;
      }
      if (!here) continue;
      if (!below && !above) { for (let s = L.segPtr[j]; s < L.segPtr[j + 1]; s++) segs.push(s); }
      else for (let p = ptr[j]; p < ptr[j + 1]; p++) if (rs[fdet[p]] === r) cross.push({ j, d: fdet[p], below, above });
    }
    return { round: r, dets, segs, cross };
  }

  // Section of a 3D envelope by the plane y = const: a convex polygon of
  // [x, z] vertices (counter-clockwise) or null when the plane misses it.
  function envelopeSection(en, y) {
    const P = en.points, pts = [];
    for (const f of en.faces) for (let k = 0; k < 3; k++) {
      const a = P[f[k]], b = P[f[(k + 1) % 3]];
      if ((a[1] - y) * (b[1] - y) < 0) {
        const t = (y - a[1]) / (b[1] - a[1]);
        pts.push([a[0] + t * (b[0] - a[0]), a[2] + t * (b[2] - a[2])]);
      } else if (a[1] === y) pts.push([a[0], a[2]]);
    }
    if (pts.length < 3) return null;
    const poly = convexHull(pts);
    return poly.length >= 3 ? poly : null;
  }

  // Timeline x per event: round r arrives at x = r, its events spread over (r, r + 1).
  function eventX(shot) {
    const ev = shot.events, xs = new Float64Array(ev.length);
    let i = 0;
    while (i < ev.length) {
      const r = ev[i].round;
      let k = i;
      while (k < ev.length && ev[k].round === r) k++;
      for (let q = i; q < k; q++) xs[q] = r < 0 ? 0 : r + (q - i) / (k - i);
      i = k;
    }
    return xs;
  }

  // One row per shot: verdict, rounds fed, one tick (x, kind) per event.
  function timelineRows(trace) {
    const R = trace.model.total_rounds;
    return trace.shots.map((s, i) => {
      const xs = eventX(s);
      const ticks = s.events.map((ev, e) => {
        let kind = ev.kind;
        if (ev.kind === 'step') kind = ev.null_vectors.length ? 'null' : (ev.merged.length ? 'merge' : 'step');
        return { e, x: xs[e], kind };
      });
      return { shot: i, index: s.index, roundsFed: s.rounds_fed, R, xs, ticks,
               verdict: s.decided ? 'reject' : (s.rejected ? 'flagged' : 'accept') };
    });
  }

  const data = { PALETTE, PHASE_COLOUR, COLOUR, gapValue, fmtGap, clusterColour, mixWhite, lighter, darker, shade, convexHull, validOutlines,
                 convexHull3, validEnvelopes, obsList, layout, replay, describe, verdictText, sliceData, envelopeSection, eventX, timelineRows };

  // ------------------------------------------------------------ three.js app
  function App(trace, elements) {
    const self = this;
    this.el = elements;
    this.options = { future: true, boundary: true, labels: true, nullvec: true, keepNull: false, frontier: true, envelope: '3d',
                     background: 'all', colour: 'cluster', roundSpacing: 1, size: 1, sliceFollow: true };
    this.playing = false;
    this.timer = null;
    this.view = '3d';   // '3d' | 'slice'

    const vp = elements.viewport;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    this.renderer.setClearColor(0xf6f6f4, 1);
    vp.insertBefore(this.renderer.domElement, vp.firstChild);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.05, 500);
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x9a9a94, 0.95));
    const dir = new THREE.DirectionalLight(0xffffff, 0.55);
    dir.position.set(6, 12, 8);
    this.scene.add(dir);
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-2, -2);
    this.tmpObj = new THREE.Object3D();
    this.tmpColour = new THREE.Color();
    this.tmpColour2 = new THREE.Color();
    this.up = new THREE.Vector3(0, 1, 0);

    this.group = null;
    this.slice = new SliceView(this, elements.sliceCanvas);
    this.timeline = new Timeline(this, elements.timeline);
    this.load(trace);
    this.bindUI();
    window.addEventListener('resize', () => self.resize());
    this.renderer.domElement.addEventListener('pointermove', ev => {
      const r = self.renderer.domElement.getBoundingClientRect();
      self.pointer.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
      self.hoverXY = [ev.clientX - r.left, ev.clientY - r.top];
    });
    this.renderer.domElement.addEventListener('pointerleave', () => { self.pointer.set(-2, -2); });
    this.resize();
    this.setView('iso');
    this.animate();
  }

  App.prototype.load = function (trace) {
    if (trace.version !== 1) throw new Error('unsupported trace version ' + trace.version);
    this.trace = trace;
    this.shotIndex = 0;
    this.eventIndex = 0;
    this.buildScene();
    this.slice.reset();
    this.timeline.reset();
    this.fillShots();
    this.fillTraceInfo();
    this.fillLegend();
    this.setEvent(0);
    this.el.traceName.textContent = trace.name || '';
  };

  // colour of a cluster under the current colour option
  App.prototype.colourOf = function (c) {
    return this.options.colour === 'phase' ? (c.paused ? PHASE_COLOUR.paused : PHASE_COLOUR[c.phase]) : clusterColour(c.id);
  };

  App.prototype.clusterLabelText = function (c) {
    let text = 'C' + c.id;
    if (c.phase === 'growing') text += ' growing';
    else if (c.phase === 'overgrow') text += ` \u2713 valid \u00b7 over-grow ${c.overgrow_used}/${this.trace.params.over_grow_step}`;
    else if (c.phase === 'done') text += ' \u2713 valid \u00b7 done';
    if (c.paused) text += ` \u00b7 waiting round ${c.unblock_round + 1}`;
    if (gapValue(c.gap) !== Infinity) text += ` \u00b7 gap ${fmtGap(c.gap)}`;
    return text;
  };

  // hover texts, shared by the 3D view and the slice
  App.prototype.detectorText = function (d) {
    const model = this.trace.model, shot = this.currentShot(), ev = shot.events[this.eventIndex], owner = ev.state.owner[d];
    let text = `detector ${d}\nx ${model.det.x[d]}, y ${model.det.y[d]}, round ${model.det.round[d] + 1}`
             + `\n${shot.fired.indexOf(d) >= 0 ? 'fired' : 'not fired'}` + (owner >= 0 ? `\ncluster C${owner}` : '');
    const c = ev.state.clusters.find(c => c.id === owner);
    if (c && c.boundary.indexOf(d) >= 0) text += ' (boundary)';
    return text;
  };
  App.prototype.faultText = function (j) {
    const model = this.trace.model, rp = this.replayed;
    const dets = model.fault.det.slice(model.fault.det_ptr[j], model.fault.det_ptr[j + 1]);
    const w = model.fault.weight[j];
    let text = `hyperedge ${j}\ndetectors ${dets.join(', ')}\nweight ${w == null ? '\u221e' : w.toFixed(3)} nats`
             + `\nflips ${obsList(model.fault.obs[j]).join(' ') || 'none'}`;
    if (rp.cluster[j] >= 0) text += `\ncluster C${rp.cluster[j]}, absorbed at step ${rp.step[j]} (${rp.phase[j] === 2 ? 'over-grow' : 'growth'})`;
    if (rp.nullFaults.has(j)) text += '\nin a logical null vector';
    return text;
  };
  App.prototype.showHover = function (text, x, y) {
    const el = this.el.hover;
    if (!text) { el.style.display = 'none'; return; }
    el.textContent = text;
    el.style.display = 'block';
    el.style.left = (x + 14) + 'px';
    el.style.top = (y + 14) + 'px';
  };

  // the round a slice should show for an event: the newest round touched by
  // the hyperedges a step absorbed, else the event's round
  App.prototype.followRound = function (ev) {
    if (ev.kind === 'step' && ev.faults.length) {
      let r = -1;
      for (const j of ev.faults) r = Math.max(r, this.layout.faultRound[j]);
      return r;
    }
    return Math.max(0, ev.round);
  };

  App.prototype.setViewMode = function (mode) {
    this.view = mode;
    const slice = mode === 'slice';
    this.renderer.domElement.style.display = slice ? 'none' : '';
    this.el.labels.style.display = slice ? 'none' : '';
    this.el.sliceCanvas.style.display = slice ? '' : 'none';
    this.el.sliceBar.style.display = slice ? '' : 'none';
    this.el.view3d.classList.toggle('on', !slice);
    this.el.viewSlice.classList.toggle('on', slice);
    this.el.hover.style.display = 'none';
    this.resize();
  };

  App.prototype.buildScene = function () {
    const trace = this.trace, model = trace.model;
    if (this.group) { this.scene.remove(this.group); this.group.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }); }
    const spacing = (10 / Math.max(model.total_rounds - 1, 1)) * 0.8 * this.options.roundSpacing;
    this.layout = layout(model, spacing);
    const L = this.layout, n = model.n_det, nseg = L.segFault.length;
    const g = this.group = new THREE.Group();

    // three.js r146 compiles the shader on the first frame and ignores a colour
    // buffer created later (instances would stay white): create it at once.
    const mk = (geom, mat, cap, name) => {
      const m = new THREE.InstancedMesh(geom, mat, cap);
      m.name = name;
      m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * cap).fill(1), 3);
      return m;
    };

    // detectors
    const sphere = new THREE.SphereGeometry(0.16, 14, 10);
    this.detMesh = mk(sphere, new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0.05 }), n, 'detectors');
    this.haloMesh = mk(new THREE.SphereGeometry(0.16, 12, 8),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.28, depthWrite: false }), n, 'halos');
    // rim around fired detectors: a larger back-face sphere in the cluster colour
    this.rimMesh = mk(new THREE.SphereGeometry(0.16, 14, 10), new THREE.MeshBasicMaterial({ side: THREE.BackSide }), n, 'rims');
    g.add(this.detMesh, this.rimMesh, this.haloMesh);

    // boundary of valid clusters: translucent fill, envelope feature edges as
    // thin lines, per-round outlines as tubes (capacity grows on demand)
    this.cyl = new THREE.CylinderGeometry(1, 1, 1, 8, 1);
    this.outlineMesh = mk(this.cyl, new THREE.MeshBasicMaterial(), 4096, 'outline');
    this.outlineMesh.count = 0;
    this.fillMesh = new THREE.Mesh(new THREE.BufferGeometry(),
      new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.24, side: THREE.DoubleSide, depthWrite: false }));
    this.fillMesh.name = 'outline-fill';
    this.fillMesh.renderOrder = 2;
    this.envLines = new THREE.LineSegments(new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.5, depthWrite: false }));
    this.envLines.name = 'envelope-edges';
    this.envLines.renderOrder = 2;
    g.add(this.outlineMesh, this.fillMesh, this.envLines);

    // the whole hypergraph as thin lines: one position buffer, two index lists
    const bgPos = new Float32Array(6 * nseg);
    for (let s = 0; s < nseg; s++) {
      bgPos.set([L.segA[3 * s], L.segA[3 * s + 1], L.segA[3 * s + 2]], 6 * s);
      bgPos.set([L.segB[3 * s], L.segB[3 * s + 1], L.segB[3 * s + 2]], 6 * s + 3);
    }
    const posAttr = new THREE.BufferAttribute(bgPos, 3);
    const mkLines = (colour, opacity, name) => {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', posAttr);
      geom.setIndex(new THREE.BufferAttribute(new Uint32Array(2 * nseg), 1));
      const lines = new THREE.LineSegments(geom, new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity }));
      lines.name = name;
      return lines;
    };
    this.bgLines = mkLines(COLOUR.background, 0.55, 'background');
    this.bgFuture = mkLines(COLOUR.backgroundFuture, 0.3, 'background-future');
    g.add(this.bgLines, this.bgFuture);

    // absorbed hyperedges as tubes (cluster colour, lighter for over-grow), null vectors purple
    const cyl = this.cyl;
    this.cylPre = mk(cyl, new THREE.MeshStandardMaterial({ roughness: 0.7 }), nseg, 'absorbed');
    this.cylOver = mk(cyl, new THREE.MeshStandardMaterial({ roughness: 0.7 }), nseg, 'overgrow');
    this.cylNull = mk(cyl, new THREE.MeshStandardMaterial({ color: COLOUR.nullvec, roughness: 0.5 }), nseg, 'nullvector');
    this.hubMesh = mk(new THREE.SphereGeometry(0.09, 8, 6), new THREE.MeshStandardMaterial({ roughness: 0.7 }), model.n_faults, 'hubs');
    for (const m of [this.cylPre, this.cylOver, this.cylNull, this.hubMesh]) m.count = 0;
    g.add(this.cylPre, this.cylOver, this.cylNull, this.hubMesh);
    this.cylPreFault = new Int32Array(nseg); this.cylOverFault = new Int32Array(nseg); this.cylNullFault = new Int32Array(nseg);

    // syndrome frontier: a translucent plane just above the last arrived round
    const planeGeom = new THREE.PlaneGeometry(12.4, 12.4);
    this.plane = new THREE.Mesh(planeGeom, new THREE.MeshBasicMaterial({ color: COLOUR.frontier, transparent: true, opacity: 0.16,
                                                                          side: THREE.DoubleSide, depthWrite: false }));
    this.plane.rotation.x = -Math.PI / 2;
    this.plane.renderOrder = 1;
    this.planeEdge = new THREE.LineSegments(new THREE.EdgesGeometry(planeGeom), new THREE.LineBasicMaterial({ color: COLOUR.frontier }));
    this.planeEdge.rotation.x = -Math.PI / 2;
    g.add(this.plane, this.planeEdge);

    // round frames
    const frames = new THREE.Group();
    for (let r = 0; r < model.total_rounds; r++) {
      const y = r * spacing;
      const pts = [new THREE.Vector3(-5.6, y, -5.6), new THREE.Vector3(5.6, y, -5.6), new THREE.Vector3(5.6, y, 5.6), new THREE.Vector3(-5.6, y, 5.6)];
      const geom = new THREE.BufferGeometry().setFromPoints(pts);
      frames.add(new THREE.LineLoop(geom, new THREE.LineBasicMaterial({ color: 0xd0d0ca })));
    }
    g.add(frames);
    this.scene.add(g);
    this.el.labels.innerHTML = '';
    this.roundLabels = [];
    for (let r = 0; r < model.total_rounds; r++) {
      const div = document.createElement('div');
      div.className = 'label round';
      this.el.labels.appendChild(div);
      this.roundLabels.push(div);
    }
    this.frontierLabel = document.createElement('div');
    this.frontierLabel.className = 'label frontier';
    this.el.labels.appendChild(this.frontierLabel);
    this.clusterLabels = new Map();
  };

  App.prototype.currentShot = function () { return this.trace.shots[this.shotIndex]; };

  App.prototype.setShot = function (i, e) {
    this.shotIndex = Math.max(0, Math.min(this.trace.shots.length - 1, i));
    this.fillShots();
    this.setEvent(e || 0);
  };

  App.prototype.setEvent = function (e) {
    const shot = this.currentShot();
    this.eventIndex = Math.max(0, Math.min(shot.events.length - 1, e));
    this.el.timeSlider.max = shot.events.length - 1;
    this.el.timeSlider.value = this.eventIndex;
    this.updateScene();
    if (this.options.sliceFollow) this.slice.round = this.followRound(shot.events[this.eventIndex]);
    this.slice.draw();
    this.timeline.draw();
    this.fillEvent();
    this.fillClusters();
  };

  App.prototype.updateScene = function () {
    const trace = this.trace, model = trace.model, shot = this.currentShot(), ev = shot.events[this.eventIndex];
    const L = this.layout, n = model.n_det, o = this.options;
    const rp = replay(trace, shot, this.eventIndex, o.keepNull);
    this.replayed = rp;
    const fired = new Uint8Array(n);
    for (const d of shot.fired) fired[d] = 1;
    const owner = ev.state.owner;
    const byId = new Map();
    for (const c of ev.state.clusters) byId.set(c.id, c);
    const colourOf = (c) => this.colourOf(c);

    // detectors: fired red with a rim in the cluster colour; arrived grey or
    // cluster colour; not yet arrived small and pale
    const dm = this.detMesh, rm = this.rimMesh, hm = this.haloMesh, obj = this.tmpObj, col = this.tmpColour;
    for (let d = 0; d < n; d++) {
      const r = model.det.round[d], arrived = r <= ev.round;
      let s = 1, c = COLOUR.idle, rim = 0, rimColour = COLOUR.firedRim;
      if (!arrived) { s = o.future ? 0.55 : 0; c = COLOUR.future; }
      else if (fired[d]) {
        s = 1.15; c = COLOUR.fired; rim = s * 1.35;
        if (owner[d] >= 0) rimColour = colourOf(byId.get(owner[d]));
      } else if (owner[d] >= 0) {
        const base = colourOf(byId.get(owner[d]));
        if (rp.detPhase[d] === 2) { s = 1.0; c = lighter(base); } else { s = 1.15; c = base; }
      }
      obj.position.set(L.pos[3 * d], L.pos[3 * d + 1], L.pos[3 * d + 2]);
      obj.scale.setScalar(s * o.size);
      obj.quaternion.identity();
      obj.updateMatrix();
      dm.setMatrixAt(d, obj.matrix);
      dm.setColorAt(d, col.set(c));
      obj.scale.setScalar(rim * o.size);
      obj.updateMatrix();
      rm.setMatrixAt(d, obj.matrix);
      rm.setColorAt(d, col.set(rimColour));
      // halo on boundary detectors
      let hs = 0;
      if (o.boundary && owner[d] >= 0) {
        const cl = byId.get(owner[d]);
        if (cl && cl.boundary.indexOf(d) >= 0) hs = 2.2 * o.size;
      }
      obj.scale.setScalar(hs);
      obj.updateMatrix();
      hm.setMatrixAt(d, obj.matrix);
      hm.setColorAt(d, col.set(owner[d] >= 0 ? colourOf(byId.get(owner[d])) : COLOUR.idle));
    }
    dm.instanceMatrix.needsUpdate = true; dm.instanceColor.needsUpdate = true;
    rm.instanceMatrix.needsUpdate = true; rm.instanceColor.needsUpdate = true;
    hm.instanceMatrix.needsUpdate = true; hm.instanceColor.needsUpdate = true;

    // the hypergraph: segments below the frontier (all detectors arrived) and above it
    const idx = this.bgLines.geometry.index.array, idxF = this.bgFuture.geometry.index.array;
    let k = 0, kf = 0;
    if (o.background !== 'none') {
      for (let s = 0; s < L.segFault.length; s++) {
        const j = L.segFault[s];
        if (rp.cluster[j] >= 0) continue;
        if (L.faultRound[j] > ev.round) {
          if (o.background === 'all') { idxF[kf++] = 2 * s; idxF[kf++] = 2 * s + 1; }
        } else { idx[k++] = 2 * s; idx[k++] = 2 * s + 1; }
      }
    }
    this.bgLines.geometry.setDrawRange(0, k);
    this.bgLines.geometry.index.needsUpdate = true;
    this.bgFuture.geometry.setDrawRange(0, kf);
    this.bgFuture.geometry.index.needsUpdate = true;

    // syndrome frontier plane: between the last arrived round and the next
    const fy = (ev.round + 0.5) * L.roundSpacing;
    this.plane.visible = this.planeEdge.visible = o.frontier;
    this.plane.position.y = this.planeEdge.position.y = fy;
    this.frontierLabel.style.display = o.frontier ? '' : 'none';
    this.frontierLabel.textContent = ev.round < 0 ? 'no round arrived yet'
      : `syndrome frontier: rounds 1\u2013${ev.round + 1} of ${model.total_rounds} arrived`;
    this.frontierLabel._pos = new THREE.Vector3(-6.2, fy, 6.2);

    // absorbed hyperedges
    let nPre = 0, nOver = 0, nNull = 0, nHub = 0;
    const a = new THREE.Vector3(), b = new THREE.Vector3(), dirv = new THREE.Vector3();
    const place = (mesh, i, s, radius) => {
      a.set(L.segA[3 * s], L.segA[3 * s + 1], L.segA[3 * s + 2]);
      b.set(L.segB[3 * s], L.segB[3 * s + 1], L.segB[3 * s + 2]);
      dirv.subVectors(b, a);
      const len = dirv.length() || 1e-6;
      obj.position.copy(a).add(b).multiplyScalar(0.5);
      obj.quaternion.setFromUnitVectors(this.up, dirv.normalize());
      obj.scale.set(radius, len, radius);
      obj.updateMatrix();
      mesh.setMatrixAt(i, obj.matrix);
    };
    for (let j = 0; j < model.n_faults; j++) {
      const cid = rp.cluster[j];
      const isNull = o.nullvec && rp.nullFaults.has(j);
      if (cid < 0 && !isNull) continue;
      const c = cid >= 0 ? byId.get(cid) : null;
      const colour = c ? colourOf(c) : COLOUR.nullvec;
      const s0 = L.segPtr[j], s1 = L.segPtr[j + 1];
      if (cid >= 0) {
        const over = rp.phase[j] === 2;
        const mesh = over ? this.cylOver : this.cylPre;
        const edgeColour = over ? lighter(colour) : colour;
        for (let s = s0; s < s1; s++) {
          const i = over ? nOver++ : nPre++;
          place(mesh, i, s, (over ? 0.075 : 0.1) * o.size);
          mesh.setColorAt(i, col.set(edgeColour));
          (over ? this.cylOverFault : this.cylPreFault)[i] = j;
        }
        if (L.hasHub[j]) {
          obj.position.set(L.hub[3 * j], L.hub[3 * j + 1], L.hub[3 * j + 2]);
          obj.quaternion.identity();
          obj.scale.setScalar((over ? 0.85 : 1) * o.size);
          obj.updateMatrix();
          this.hubMesh.setMatrixAt(nHub, obj.matrix);
          this.hubMesh.setColorAt(nHub, col.set(edgeColour));
          nHub++;
        }
      }
      if (isNull) {
        for (let s = s0; s < s1; s++) {
          place(this.cylNull, nNull, s, 0.13 * o.size);
          this.cylNullFault[nNull] = j;
          nNull++;
        }
      }
    }
    for (const [mesh, cnt] of [[this.cylPre, nPre], [this.cylOver, nOver], [this.cylNull, nNull], [this.hubMesh, nHub]]) {
      mesh.count = cnt;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }

    // boundary of every valid cluster: 3D envelope or outline per round
    const margin = 0.42 * L.nnDist;
    const outlines = o.envelope === 'rounds' ? validOutlines(model, L, rp, ev.state.clusters, margin) : [];
    const envelopes = o.envelope === '3d'
      ? validEnvelopes(L, rp, ev.state.clusters, margin, Math.min(margin, 0.35 * L.roundSpacing), 30) : [];
    this.outlines = outlines;     // the slice view sections them
    this.envelopes = envelopes;
    let nSeg = 0;
    for (const ol of outlines) nSeg += ol.poly.length;
    if (nSeg > this.outlineMesh.instanceMatrix.count) {
      this.group.remove(this.outlineMesh);
      this.outlineMesh.dispose();
      const cap = Math.max(2 * nSeg, 2 * this.outlineMesh.instanceMatrix.count);
      this.outlineMesh = new THREE.InstancedMesh(this.cyl, this.outlineMesh.material, cap);
      this.outlineMesh.name = 'outline';
      this.outlineMesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * cap).fill(1), 3);
      this.group.add(this.outlineMesh);
    }
    const fillPos = [], fillCol = [], edgePos = [], edgeCol = [];
    let nOut = 0;
    const tube = (edgeColour, radius) => {   // a tube from `a` to `b` on the outline mesh
      dirv.subVectors(b, a);
      const len = dirv.length() || 1e-6;
      obj.position.copy(a).add(b).multiplyScalar(0.5);
      obj.quaternion.setFromUnitVectors(this.up, dirv.normalize());
      obj.scale.set(radius * o.size, len + 0.05, radius * o.size);
      obj.updateMatrix();
      this.outlineMesh.setMatrixAt(nOut, obj.matrix);
      this.outlineMesh.setColorAt(nOut, this.tmpColour2.set(edgeColour));
      nOut++;
    };
    for (const ol of outlines) {
      const c = byId.get(ol.cluster), base = colourOf(c), edge = darker(base), P = ol.poly, m = P.length;
      col.set(base);
      for (let i = 0; i < m; i++) {
        const p = P[i], q = P[(i + 1) % m];
        a.set(p[0], ol.y, p[1]);
        b.set(q[0], ol.y, q[1]);
        tube(edge, 0.055);
        if (i >= 1 && i < m - 1) {   // fan triangulation of the convex polygon
          fillPos.push(P[0][0], ol.y, P[0][1], p[0], ol.y, p[1], q[0], ol.y, q[1]);
          for (let t = 0; t < 3; t++) fillCol.push(col.r, col.g, col.b);
        }
      }
    }
    for (const en of envelopes) {
      const c = byId.get(en.cluster), base = colourOf(c), P = en.points;
      col.set(base);
      this.tmpColour2.set(shade(base, 0.8));   // edges: a little darker than the fill
      const er = this.tmpColour2.r, eg = this.tmpColour2.g, eb = this.tmpColour2.b;
      for (const f of en.faces) {
        for (let k = 0; k < 3; k++) {
          const p = P[f[k]];
          fillPos.push(p[0], p[1], p[2]);
          fillCol.push(col.r, col.g, col.b);
        }
      }
      for (const [u, w] of en.edges) {   // feature edges only, all drawn alike
        const p = P[u], q = P[w];
        edgePos.push(p[0], p[1], p[2], q[0], q[1], q[2]);
        edgeCol.push(er, eg, eb, er, eg, eb);
      }
    }
    this.outlineMesh.count = nOut;
    this.outlineMesh.instanceMatrix.needsUpdate = true;
    this.outlineMesh.instanceColor.needsUpdate = true;
    const fg = this.fillMesh.geometry;
    fg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(fillPos), 3));
    fg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(fillCol), 3));
    fg.computeBoundingSphere();
    const eg2 = this.envLines.geometry;
    eg2.setAttribute('position', new THREE.BufferAttribute(new Float32Array(edgePos), 3));
    eg2.setAttribute('color', new THREE.BufferAttribute(new Float32Array(edgeCol), 3));
    eg2.computeBoundingSphere();

    // labels: rounds
    for (let r = 0; r < model.total_rounds; r++) {
      const div = this.roundLabels[r];
      let cls = 'label round', text = 'round ' + (r + 1);
      if (r > ev.round) {
        if (r >= rp.abortedFrom) { cls += ' aborted'; text += ' (not fed)'; } else { cls += ' future'; }
      } else if (ev.kind === 'round' && ev.round === r) text += ' \u2190 arrived';
      div.className = cls;
      div.textContent = text;
    }
    // labels: clusters (positions updated every frame)
    const seen = new Set();
    for (const c of ev.state.clusters) {
      seen.add(c.id);
      let div = this.clusterLabels.get(c.id);
      if (!div) { div = document.createElement('div'); this.el.labels.appendChild(div); this.clusterLabels.set(c.id, div); }
      div.textContent = this.clusterLabelText(c);
      div.className = 'label cluster ' + (c.paused ? 'paused' : c.phase);
      div.style.borderColor = colourOf(c);
      div.style.display = o.labels ? '' : 'none';
      let x = 0, y = 0, z = 0;
      for (const d of c.dets) { x += L.pos[3 * d]; y += L.pos[3 * d + 1]; z += L.pos[3 * d + 2]; }
      div._pos = new THREE.Vector3(x / c.dets.length, y / c.dets.length + 0.3, z / c.dets.length);
    }
    for (const [id, div] of this.clusterLabels) if (!seen.has(id)) { div.remove(); this.clusterLabels.delete(id); }
  };

  App.prototype.projectLabels = function () {
    const w = this.renderer.domElement.clientWidth, h = this.renderer.domElement.clientHeight;
    const v = new THREE.Vector3();
    const put = (div, p) => {
      v.copy(p).project(this.camera);
      div.style.display = v.z < 1 ? '' : 'none';
      div.style.left = ((v.x + 1) / 2 * w) + 'px';
      div.style.top = ((1 - v.y) / 2 * h) + 'px';
    };
    const L = this.layout;
    for (let r = 0; r < this.roundLabels.length; r++) put(this.roundLabels[r], v.set(5.8, r * L.roundSpacing, -5.6));
    if (this.options.labels) for (const div of this.clusterLabels.values()) put(div, div._pos);
    if (this.options.frontier && this.frontierLabel._pos) put(this.frontierLabel, this.frontierLabel._pos);
  };

  App.prototype.hover = function () {
    if (this.view !== '3d') return;
    if (this.pointer.x < -1) { this.showHover(null); return; }
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects([this.detMesh, this.cylPre, this.cylOver, this.cylNull], false);
    if (!hits.length) { this.showHover(null); return; }
    const hit = hits[0];
    let text;
    if (hit.object === this.detMesh) text = this.detectorText(hit.instanceId);
    else {
      const map = hit.object === this.cylPre ? this.cylPreFault : (hit.object === this.cylOver ? this.cylOverFault : this.cylNullFault);
      text = this.faultText(map[hit.instanceId]);
    }
    this.showHover(text, this.hoverXY[0], this.hoverXY[1]);
  };

  App.prototype.animate = function () {
    const self = this;
    requestAnimationFrame(() => self.animate());
    if (this.view !== '3d') return;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.projectLabels();
    this.hover();
  };

  App.prototype.resize = function () {
    const w = this.el.viewport.clientWidth, h = this.el.viewport.clientHeight;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
    this.slice.resize();
    this.slice.draw();
    this.timeline.resize();
    this.timeline.draw();
  };

  App.prototype.setView = function (which) {
    const B = this.layout.bounds, c = new THREE.Vector3(0, B.maxy / 2, 0);
    const dist = Math.max(14, B.maxy * 1.6);
    if (which === 'top') this.camera.position.set(c.x, c.y + dist * 1.1, c.z + 0.01);
    else if (which === 'side') this.camera.position.set(c.x + dist * 1.2, c.y + dist * 0.25, c.z);
    else this.camera.position.set(c.x + dist * 0.8, c.y + dist * 0.65, c.z + dist * 0.8);
    this.camera.near = 0.05; this.camera.far = dist * 20;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(c);
    this.controls.update();
  };

  // ---------------------------------------------------------------- panel
  App.prototype.fillShots = function () {
    const trace = this.trace, el = this.el.shots, R = trace.model.total_rounds;
    el.innerHTML = '';
    trace.shots.forEach((s, i) => {
      const row = document.createElement('div');
      row.className = i === this.shotIndex ? 'current' : '';
      const cls = s.decided ? 'reject' : (s.rejected ? 'flagged' : 'accept');
      row.innerHTML = `<span style="min-width:48px">shot ${s.index}</span><span class="bar"><span class="${cls}" style="width:${100 * s.rounds_fed / R}%"></span></span>`
                    + `<span class="small" style="min-width:52px;text-align:right">${s.rounds_fed}/${R} r</span>`;
      row.title = `${s.fired.length} fired, ${s.n_steps} steps`;
      row.addEventListener('click', () => this.setShot(i));
      el.appendChild(row);
    });
    this.el.verdict.innerHTML = verdictText(trace, this.currentShot());
  };

  App.prototype.fillEvent = function () {
    const shot = this.currentShot(), ev = shot.events[this.eventIndex];
    this.el.event.innerHTML = describe(this.trace, shot, this.eventIndex);
    this.el.timePos.textContent = `event ${this.eventIndex + 1}/${shot.events.length} \u00b7 round ${ev.round < 0 ? '-' : ev.round + 1} \u00b7 step ${ev.step}`;
  };

  App.prototype.fillClusters = function () {
    const ev = this.currentShot().events[this.eventIndex], el = this.el.clusters, o = this.options;
    el.innerHTML = '';
    if (!ev.state.clusters.length) { el.innerHTML = '<span class="small">none</span>'; return; }
    for (const c of ev.state.clusters) {
      const row = document.createElement('div');
      const colour = o.colour === 'phase' ? (c.paused ? PHASE_COLOUR.paused : PHASE_COLOUR[c.phase]) : clusterColour(c.id);
      let text = `${c.dets.length} det, ${c.faults.length} edges, ${c.phase}`;
      if (c.phase === 'overgrow') text += ` ${c.overgrow_used}/${this.trace.params.over_grow_step}`;
      if (c.paused) text += `, waiting r${c.unblock_round + 1}`;
      if (c.n_null_logical) text += `, gap ${fmtGap(c.gap)}`;
      row.innerHTML = `<span class="sw" style="background:${colour}"></span><b>C${c.id}</b><span class="small">${text}</span>`;
      row.addEventListener('click', () => this.focusCluster(c));
      el.appendChild(row);
    }
  };

  App.prototype.focusCluster = function (c) {
    const L = this.layout, model = this.trace.model;
    let x = 0, y = 0, z = 0, r = 0;
    for (const d of c.dets) { x += L.pos[3 * d]; y += L.pos[3 * d + 1]; z += L.pos[3 * d + 2]; r = Math.max(r, model.det.round[d]); }
    this.controls.target.set(x / c.dets.length, y / c.dets.length, z / c.dets.length);
    this.controls.update();
    if (this.view === 'slice') { this.slice.round = r; this.slice.draw(); }
  };

  App.prototype.fillLegend = function () {
    const o = this.options, base = PALETTE[0];
    const sw = (style, text) => `<span class="sw" style="${style}"></span><span>${text}</span>`;
    let html = '';
    if (o.colour === 'phase') {
      html += sw(`background:${PHASE_COLOUR.growing}`, 'cluster growing (syndrome not yet explained)');
      html += sw(`background:${PHASE_COLOUR.overgrow}`, 'cluster over-growing');
      html += sw(`background:${PHASE_COLOUR.done}`, 'cluster done');
      html += sw(`background:${PHASE_COLOUR.paused}`, 'cluster paused: waits for a later round');
    }
    html += sw(`background:${COLOUR.fired};box-shadow:0 0 0 2px ${base}`, 'fired detector (red, large; rim = its cluster colour)');
    html += sw(`background:${base}`, 'detector / hyperedge of a cluster (one colour per cluster)');
    html += sw(`background:${lighter(base)}`, 'added by the over-grow: same colour, lighter');
    if (o.envelope !== 'none') {
      html += sw(`background:${mixWhite(base, 0.78)};border:2px solid ${darker(base)};border-radius:${o.envelope === '3d' ? '50%' : '3px'}`,
        (o.envelope === '3d' ? '3D envelope' : 'outline per round') + ': the cluster\u2019s boundary when it became valid (over-grow continues outside it)');
    }
    html += sw(`background:${COLOUR.idle}`, 'arrived, not fired');
    html += sw(`background:${COLOUR.future};transform:scale(0.6)`, 'above the syndrome frontier: round not yet arrived');
    html += `<span class="sw line" style="background:${base};height:5px"></span><span>hyperedge absorbed while growing to a valid cluster</span>`;
    html += `<span class="sw line" style="background:${lighter(base)}"></span><span>hyperedge absorbed during over-grow</span>`;
    html += `<span class="sw line" style="background:${COLOUR.nullvec};height:6px"></span><span>logical-flipping null vector</span>`;
    html += `<span class="sw line" style="background:${COLOUR.background}"></span><span>hyperedge of the model (known from the start)</span>`;
    html += sw(`background:${COLOUR.frontier};opacity:0.35;border-radius:2px`, 'syndrome frontier plane: everything below has arrived');
    html += sw(`background:transparent;border:2px solid ${base}`, 'halo: boundary detector of a cluster');
    if (this.view === 'slice') {
      html += `<span class="sw tri" style="border-bottom-color:${COLOUR.background}"></span><span>slice: hyperedge continuing into a later round (\u25bd: an earlier round)</span>`;
    }
    this.el.legend.innerHTML = html;
  };

  // ------------------------------------------------------------ slice view
  // 2D canvas view of one round, same encoding as the 3D view, with envelope
  // sections and markers for hyperedges continuing into other rounds.
  function SliceView(app, canvas) {
    const self = this;
    this.app = app;
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.round = 0;
    this.w = 0; this.h = 0;
    this.hitDets = []; this.hitSegs = [];
    canvas.addEventListener('pointermove', ev => {
      const r = canvas.getBoundingClientRect();
      self.hoverAt(ev.clientX - r.left, ev.clientY - r.top);
    });
    canvas.addEventListener('pointerleave', () => app.showHover(null));
    canvas.addEventListener('wheel', ev => { self.setRound(self.round + (ev.deltaY > 0 ? 1 : -1)); ev.preventDefault(); }, { passive: false });
  }

  SliceView.prototype.reset = function () { this.round = 0; this.cache = new Map(); };

  SliceView.prototype.setRound = function (r) {
    const R = this.app.trace.model.total_rounds;
    this.round = Math.max(0, Math.min(R - 1, r));
    this.app.options.sliceFollow = false;
    this.app.el.optSliceFollow.checked = false;
    this.draw();
  };

  SliceView.prototype.resize = function () {
    const vp = this.canvas.parentElement, dpr = window.devicePixelRatio || 1;
    this.w = vp.clientWidth; this.h = vp.clientHeight;
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.canvas.style.width = this.w + 'px';
    this.canvas.style.height = this.h + 'px';
    this.dpr = dpr;
  };

  SliceView.prototype.draw = function () {
    const app = this.app;
    if (app.view !== 'slice' || !app.layout || !this.w) return;
    const trace = app.trace, model = trace.model, L = app.layout, o = app.options;
    const shot = app.currentShot(), ev = shot.events[app.eventIndex], rp = app.replayed;
    const r = this.round, R = model.total_rounds, ctx = this.ctx, w = this.w, h = this.h;
    if (!this.cache.has(r)) this.cache.set(r, sliceData(model, L, r));
    const sd = this.cache.get(r);
    const byId = new Map();
    for (const c of ev.state.clusters) byId.set(c.id, c);
    const owner = ev.state.owner;
    const fired = new Set(shot.fired);
    const arrived = r <= ev.round;
    const size = o.size;

    // world xz -> canvas: the 11.2-unit frame fits the shorter side
    const side = Math.min(w, h) - 70, sc = side / 11.2, ox = w / 2, oy = h / 2 + 12;
    const X = (x) => ox + x * sc, Y = (z) => oy + z * sc;
    const rgba = (hex, a) => { const v = parseInt(hex.slice(1), 16); return `rgba(${v >> 16},${(v >> 8) & 255},${v & 255},${a})`; };

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#f6f6f4';
    ctx.fillRect(0, 0, w, h);

    // round frame + title
    ctx.strokeStyle = '#d0d0ca'; ctx.lineWidth = 1;
    ctx.strokeRect(X(-5.6), Y(-5.6), 11.2 * sc, 11.2 * sc);
    let status;
    if (r === ev.round) status = 'last arrived \u00b7 syndrome frontier';
    else if (arrived) status = 'arrived';
    else if (r >= rp.abortedFrom) status = 'never fed (early rejection)';
    else status = 'not yet arrived';
    ctx.fillStyle = arrived ? '#1f1f1f' : (r >= rp.abortedFrom ? '#c62828' : '#9a9a94');
    ctx.font = '600 13px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif';
    ctx.fillText(`round ${r + 1} / ${R} \u00b7 ${status}`, X(-5.6), Y(-5.6) - 10);
    ctx.font = '11px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif';
    ctx.fillStyle = '#6b6b66';
    ctx.textAlign = 'right';
    ctx.fillText('[ ] or wheel: other rounds', X(5.6), Y(-5.6) - 10);
    ctx.textAlign = 'left';

    const line = (ax, az, bx, bz, colour, width) => {
      ctx.strokeStyle = colour; ctx.lineWidth = width;
      ctx.beginPath(); ctx.moveTo(X(ax), Y(az)); ctx.lineTo(X(bx), Y(bz)); ctx.stroke();
    };
    const segEnds = (s) => [L.segA[3 * s], L.segA[3 * s + 2], L.segB[3 * s], L.segB[3 * s + 2]];
    this.hitSegs = [];

    // hyperedges of the model inside this round (not absorbed)
    const showBg = o.background === 'all' || (o.background === 'arrived' && arrived);
    if (showBg) {
      ctx.lineCap = 'round';
      for (const s of sd.segs) {
        const j = L.segFault[s];
        if (rp.cluster[j] >= 0) continue;
        const [ax, az, bx, bz] = segEnds(s);
        line(ax, az, bx, bz, arrived ? rgba(COLOUR.background, 0.75) : rgba(COLOUR.backgroundFuture, 0.6), 1);
      }
    }

    // markers for hyperedges continuing into other rounds (null > absorbed > model)
    const marks = new Map();
    for (const m of sd.cross) {
      const j = m.j;
      let colour = null, pri = 0;
      if (o.nullvec && rp.nullFaults.has(j)) { colour = COLOUR.nullvec; pri = 3; }
      else if (rp.cluster[j] >= 0) { const base = app.colourOf(byId.get(rp.cluster[j])); colour = rp.phase[j] === 2 ? lighter(base) : base; pri = 2; }
      else if (showBg) { colour = arrived ? COLOUR.background : COLOUR.backgroundFuture; pri = 1; }
      if (!colour) continue;
      let e = marks.get(m.d);
      if (!e) { e = { up: null, upPri: 0, down: null, downPri: 0 }; marks.set(m.d, e); }
      if (m.above && pri > e.upPri) { e.up = colour; e.upPri = pri; }
      if (m.below && pri > e.downPri) { e.down = colour; e.downPri = pri; }
    }
    const tri = (px, py, dir, colour, pri) => {
      const sz = (pri >= 2 ? 5.5 : 4) * size;
      ctx.fillStyle = colour;
      ctx.beginPath();
      ctx.moveTo(px - sz, py); ctx.lineTo(px + sz, py); ctx.lineTo(px, py + dir * sz * 1.5); ctx.closePath(); ctx.fill();
    };
    for (const [d, e] of marks) {
      const px = X(L.pos[3 * d]), py = Y(L.pos[3 * d + 2]), off = 9 * size;
      if (e.up) tri(px, py - off, -1, e.up, e.upPri);
      if (e.down) tri(px, py + off, 1, e.down, e.downPri);
    }

    // absorbed hyperedges inside this round, then null vectors on top
    ctx.lineCap = 'round';
    for (const s of sd.segs) {
      const j = L.segFault[s], cid = rp.cluster[j];
      if (cid < 0) continue;
      const base = app.colourOf(byId.get(cid)), over = rp.phase[j] === 2;
      const [ax, az, bx, bz] = segEnds(s);
      line(ax, az, bx, bz, over ? lighter(base) : base, (over ? 3 : 4) * size);
      this.hitSegs.push({ ax: X(ax), ay: Y(az), bx: X(bx), by: Y(bz), j });
    }
    if (o.nullvec) for (const s of sd.segs) {
      const j = L.segFault[s];
      if (!rp.nullFaults.has(j)) continue;
      const [ax, az, bx, bz] = segEnds(s);
      line(ax, az, bx, bz, COLOUR.nullvec, 5 * size);
      this.hitSegs.push({ ax: X(ax), ay: Y(az), bx: X(bx), by: Y(bz), j });
    }
    // hubs of absorbed hyperedges with >= 3 detectors in this round
    const seenHub = new Set();
    for (const s of sd.segs) {
      const j = L.segFault[s];
      if (!L.hasHub[j] || seenHub.has(j)) continue;
      seenHub.add(j);
      const cid = rp.cluster[j], isNull = o.nullvec && rp.nullFaults.has(j);
      if (cid < 0 && !isNull) continue;
      const base = cid >= 0 ? app.colourOf(byId.get(cid)) : COLOUR.nullvec;
      ctx.fillStyle = isNull ? COLOUR.nullvec : (rp.phase[j] === 2 ? lighter(base) : base);
      ctx.beginPath(); ctx.arc(X(L.hub[3 * j]), Y(L.hub[3 * j + 2]), 3.2 * size, 0, 2 * Math.PI); ctx.fill();
    }

    // sections of the envelopes (or this round's outlines)
    const polys = [];
    if (o.envelope === '3d') for (const en of app.envelopes || []) {
      const poly = envelopeSection(en, r * L.roundSpacing);
      if (poly) polys.push({ poly, base: app.colourOf(byId.get(en.cluster)) });
    } else if (o.envelope === 'rounds') for (const ol of app.outlines || []) {
      if (ol.round === r) polys.push({ poly: ol.poly, base: app.colourOf(byId.get(ol.cluster)) });
    }
    for (const { poly, base } of polys) {
      ctx.beginPath();
      poly.forEach((p, i) => { if (i) ctx.lineTo(X(p[0]), Y(p[1])); else ctx.moveTo(X(p[0]), Y(p[1])); });
      ctx.closePath();
      ctx.fillStyle = rgba(base, 0.24); ctx.fill();
      ctx.strokeStyle = rgba(shade(base, 0.8), 0.8); ctx.lineWidth = o.envelope === '3d' ? 1.2 : 2; ctx.stroke();
    }

    // detectors: halos, then the discs
    const rad = 6 * size;
    this.hitDets = [];
    for (const d of sd.dets) {
      const px = X(L.pos[3 * d]), py = Y(L.pos[3 * d + 2]);
      this.hitDets.push({ px, py, d });
      if (o.boundary && owner[d] >= 0) {
        const cl = byId.get(owner[d]);
        if (cl && cl.boundary.indexOf(d) >= 0) {
          ctx.fillStyle = rgba(app.colourOf(cl), 0.28);
          ctx.beginPath(); ctx.arc(px, py, 2.1 * rad, 0, 2 * Math.PI); ctx.fill();
        }
      }
    }
    for (const d of sd.dets) {
      const px = X(L.pos[3 * d]), py = Y(L.pos[3 * d + 2]);
      let s = 1, c = COLOUR.idle, rim = null;
      if (!arrived) { if (!o.future) continue; s = 0.55; c = COLOUR.future; }
      else if (fired.has(d)) { s = 1.15; c = COLOUR.fired; rim = owner[d] >= 0 ? app.colourOf(byId.get(owner[d])) : COLOUR.firedRim; }
      else if (owner[d] >= 0) { const base = app.colourOf(byId.get(owner[d])); if (rp.detPhase[d] === 2) { c = lighter(base); } else { s = 1.15; c = base; } }
      if (rim) { ctx.fillStyle = rim; ctx.beginPath(); ctx.arc(px, py, s * rad * 1.35, 0, 2 * Math.PI); ctx.fill(); }
      ctx.fillStyle = c;
      ctx.beginPath(); ctx.arc(px, py, s * rad, 0, 2 * Math.PI); ctx.fill();
    }

    // cluster labels at the centroid of the cluster's detectors in this round
    if (o.labels) {
      ctx.font = '11px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif';
      for (const c of ev.state.clusters) {
        let x = 0, z = 0, n = 0;
        for (const d of c.dets) if (model.det.round[d] === r) { x += L.pos[3 * d]; z += L.pos[3 * d + 2]; n++; }
        if (!n) continue;
        const text = app.clusterLabelText(c), tw = ctx.measureText(text).width + 10;
        const px = X(x / n) - tw / 2, py = Y(z / n) - 2.6 * rad - 16;
        ctx.fillStyle = 'rgba(255,255,255,0.88)';
        ctx.fillRect(px, py, tw, 16);
        ctx.strokeStyle = app.colourOf(c); ctx.lineWidth = 1;
        ctx.strokeRect(px + 0.5, py + 0.5, tw - 1, 15);
        ctx.fillStyle = '#1f1f1f';
        ctx.fillText(text, px + 5, py + 12);
      }
    }
    // round strip in the bar
    const bar = app.el.sliceRounds;
    if (bar.childElementCount !== R) {
      bar.innerHTML = '';
      for (let k = 0; k < R; k++) {
        const b = document.createElement('button');
        b.textContent = k + 1;
        b.addEventListener('click', () => this.setRound(k));
        bar.appendChild(b);
      }
    }
    for (let k = 0; k < R; k++) {
      const b = bar.children[k];
      b.className = (k === r ? 'on ' : '') + (k <= ev.round ? 'arrived' : (k >= rp.abortedFrom ? 'aborted' : 'future'));
    }
  };

  SliceView.prototype.hoverAt = function (x, y) {
    const app = this.app;
    let best = null, bd = 11 * app.options.size;
    for (const t of this.hitDets) { const dd = Math.hypot(t.px - x, t.py - y); if (dd < bd) { bd = dd; best = app.detectorText(t.d); } }
    if (!best) {
      bd = 5;
      for (const sg of this.hitSegs) {
        const vx = sg.bx - sg.ax, vy = sg.by - sg.ay, l2 = vx * vx + vy * vy || 1e-9;
        const t = Math.max(0, Math.min(1, ((x - sg.ax) * vx + (y - sg.ay) * vy) / l2));
        const dd = Math.hypot(sg.ax + t * vx - x, sg.ay + t * vy - y);
        if (dd < bd) { bd = dd; best = app.faultText(sg.j); }
      }
    }
    app.showHover(best, x, y);
  };

  // ------------------------------------------------------------ timeline
  // One row per shot on a round axis: rounds consumed, a tick per event, the
  // current event as a cursor; click = jump to that shot and event.
  function Timeline(app, canvas) {
    const self = this;
    this.app = app;
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.rowH = 16; this.top = 16; this.left = 46; this.right = 8;
    canvas.addEventListener('click', ev => {
      const r = canvas.getBoundingClientRect();
      self.clickAt(ev.clientX - r.left, ev.clientY - r.top);
    });
  }

  Timeline.prototype.reset = function () { this.rows = timelineRows(this.app.trace); this.resize(); };

  Timeline.prototype.resize = function () {
    const dpr = window.devicePixelRatio || 1, box = this.canvas.parentElement;
    this.w = Math.max(box.clientWidth, 120);
    this.h = this.top + this.rowH * (this.rows ? this.rows.length : 0) + 4;
    this.canvas.width = Math.round(this.w * dpr); this.canvas.height = Math.round(this.h * dpr);
    this.canvas.style.width = this.w + 'px'; this.canvas.style.height = this.h + 'px';
    this.dpr = dpr;
  };

  Timeline.prototype.xOf = function (x, R) { return this.left + (this.w - this.left - this.right) * x / R; };

  Timeline.prototype.draw = function () {
    const app = this.app, rows = this.rows;
    if (!rows || !this.w) return;
    const ctx = this.ctx, R = app.trace.model.total_rounds, rowH = this.rowH;
    const VERDICT = { reject: '#c62828', flagged: '#ef6c00', accept: '#2e7d32' };
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    ctx.font = '10px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif';
    // round grid + numbers
    for (let r = 0; r <= R; r++) {
      const x = this.xOf(r, R);
      ctx.strokeStyle = '#e4e4df'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, this.top - 3); ctx.lineTo(x, this.h - 2); ctx.stroke();
      if (r < R) { ctx.fillStyle = '#6b6b66'; ctx.textAlign = 'center'; ctx.fillText(r + 1, (this.xOf(r, R) + this.xOf(r + 1, R)) / 2, 10); }
    }
    ctx.textAlign = 'left';
    rows.forEach((row, i) => {
      const y0 = this.top + i * rowH, ym = y0 + rowH / 2;
      if (i === app.shotIndex) { ctx.fillStyle = '#e8f0fb'; ctx.fillRect(0, y0, this.w, rowH); }
      ctx.fillStyle = '#1f1f1f';
      ctx.fillText('shot ' + row.index, 3, ym + 3.5);
      const col = VERDICT[row.verdict];
      ctx.fillStyle = '#e6e6e2';
      ctx.fillRect(this.xOf(0, R), ym - 3, this.xOf(R, R) - this.xOf(0, R), 6);
      ctx.fillStyle = col; ctx.globalAlpha = 0.35;
      ctx.fillRect(this.xOf(0, R), ym - 3, this.xOf(row.roundsFed, R) - this.xOf(0, R), 6);
      ctx.globalAlpha = 1;
      for (const t of row.ticks) {
        const x = this.xOf(t.x, R);
        if (t.kind === 'decision') {
          ctx.fillStyle = col;
          ctx.beginPath(); ctx.moveTo(x, ym - 6); ctx.lineTo(x + 4.5, ym); ctx.lineTo(x, ym + 6); ctx.lineTo(x - 4.5, ym); ctx.closePath(); ctx.fill();
        } else if (t.kind === 'step' || t.kind === 'merge' || t.kind === 'null') {
          ctx.strokeStyle = t.kind === 'null' ? COLOUR.nullvec : col;
          ctx.lineWidth = t.kind === 'step' ? 1 : 2.5;
          const hh = t.kind === 'step' ? 3.5 : 5;
          ctx.beginPath(); ctx.moveTo(x, ym - hh); ctx.lineTo(x, ym + hh); ctx.stroke();
        }
      }
      if (i === app.shotIndex) {
        const x = this.xOf(row.xs[app.eventIndex], R);
        ctx.strokeStyle = '#2a78d6'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(x, y0 + 1); ctx.lineTo(x, y0 + rowH - 1); ctx.stroke();
      }
    });
  };

  Timeline.prototype.clickAt = function (x, y) {
    const i = Math.floor((y - this.top) / this.rowH);
    if (!this.rows || i < 0 || i >= this.rows.length) return;
    const row = this.rows[i], R = row.R;
    let best = 0, bd = Infinity;
    row.ticks.forEach(t => { const dd = Math.abs(this.xOf(t.x, R) - x); if (dd < bd) { bd = dd; best = t.e; } });
    this.app.play(false);
    this.app.setShot(i, best);
  };

  App.prototype.fillTraceInfo = function () {
    const t = this.trace, m = t.model, p = t.params;
    this.el.traceInfo.textContent = `${m.n_det} detectors, ${m.n_faults} hyperedges, ${m.total_rounds} rounds, ${m.n_obs} observables; `
      + `over-grow ${p.over_grow_step}, ${p.bits_per_step} bits/step, gap ${p.gap_type} (${p.aggregate}${p.normalize ? ', normalised' : ''}), `
      + `threshold ${p.threshold == null ? 'none' : p.threshold}, ${p.quant}; ${t.shots.length} shot${t.shots.length === 1 ? '' : 's'}; recorded ${t.created || ''}`;
  };

  App.prototype.stepRound = function (dir) {
    const events = this.currentShot().events;
    let e = this.eventIndex;
    if (dir > 0) { for (e = e + 1; e < events.length && events[e].kind !== 'round'; e++) {} if (e >= events.length) e = events.length - 1; }
    else { for (e = e - 1; e > 0 && events[e].kind !== 'round'; e--) {} if (e < 0) e = 0; }
    this.setEvent(e);
  };

  App.prototype.play = function (on) {
    const self = this;
    this.playing = on;
    this.el.playPause.textContent = on ? 'Pause' : 'Play';
    if (this.timer) { clearInterval(this.timer); this.timer = null; }
    if (!on) return;
    const tick = () => {
      const shot = self.currentShot();
      if (self.eventIndex >= shot.events.length - 1) { self.play(false); return; }
      self.setEvent(self.eventIndex + 1);
    };
    this.timer = setInterval(tick, 450 * parseFloat(this.el.speed.value));
  };

  App.prototype.bindUI = function () {
    const self = this, el = this.el;
    el.timeSlider.addEventListener('input', () => self.setEvent(parseInt(el.timeSlider.value, 10)));
    el.prevEvent.addEventListener('click', () => self.setEvent(self.eventIndex - 1));
    el.nextEvent.addEventListener('click', () => self.setEvent(self.eventIndex + 1));
    el.prevRound.addEventListener('click', () => self.stepRound(-1));
    el.nextRound.addEventListener('click', () => self.stepRound(1));
    el.playPause.addEventListener('click', () => self.play(!self.playing));
    el.speed.addEventListener('change', () => { if (self.playing) self.play(true); });
    el.viewIso.addEventListener('click', () => self.setView('iso'));
    el.viewTop.addEventListener('click', () => self.setView('top'));
    el.viewSide.addEventListener('click', () => self.setView('side'));
    el.viewFit.addEventListener('click', () => self.setView('iso'));
    el.view3d.addEventListener('click', () => { self.setViewMode('3d'); self.fillLegend(); });
    el.viewSlice.addEventListener('click', () => { self.setViewMode('slice'); self.fillLegend(); });
    el.slicePrev.addEventListener('click', () => self.slice.setRound(self.slice.round - 1));
    el.sliceNext.addEventListener('click', () => self.slice.setRound(self.slice.round + 1));
    el.optSliceFollow.addEventListener('change', () => {
      self.options.sliceFollow = el.optSliceFollow.checked;
      if (self.options.sliceFollow) { self.slice.round = self.followRound(self.currentShot().events[self.eventIndex]); self.slice.draw(); }
    });
    const opt = (id, key, parse) => el[id].addEventListener('change', () => { self.options[key] = parse(el[id]); self.refresh(); });
    opt('optFuture', 'future', x => x.checked);
    opt('optBoundary', 'boundary', x => x.checked);
    opt('optLabels', 'labels', x => x.checked);
    opt('optNull', 'nullvec', x => x.checked);
    opt('optKeepNull', 'keepNull', x => x.checked);
    opt('optFrontier', 'frontier', x => x.checked);
    opt('optEnvelope', 'envelope', x => x.value);
    opt('optBackground', 'background', x => x.value);
    opt('optColour', 'colour', x => x.value);
    el.optSize.addEventListener('input', () => { self.options.size = parseFloat(el.optSize.value); self.refresh(); });
    el.optZ.addEventListener('input', () => { self.options.roundSpacing = parseFloat(el.optZ.value); self.buildScene(); self.refresh(); });
    el.exportPng.addEventListener('click', () => {
      const a = document.createElement('a');
      const slice = self.view === 'slice';
      a.download = `pge_${(self.trace.name || 'trace').replace(/[^\w.-]+/g, '_')}_shot${self.currentShot().index}_event${self.eventIndex}`
                 + (slice ? `_round${self.slice.round + 1}` : '') + '.png';
      a.href = (slice ? self.slice.canvas : self.renderer.domElement).toDataURL('image/png');
      a.click();
    });
    el.openTrace.addEventListener('change', () => {
      const f = el.openTrace.files[0];
      if (!f) return;
      f.text().then(text => { self.play(false); self.load(JSON.parse(text)); }).catch(err => alert('cannot read trace: ' + err));
      el.openTrace.value = '';
    });
    document.addEventListener('keydown', ev => {
      if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT') return;
      if (ev.key === 'ArrowRight') self.setEvent(self.eventIndex + 1);
      else if (ev.key === 'ArrowLeft') self.setEvent(self.eventIndex - 1);
      else if (ev.key === 'ArrowUp') self.stepRound(1);
      else if (ev.key === 'ArrowDown') self.stepRound(-1);
      else if (ev.key === ' ') { self.play(!self.playing); ev.preventDefault(); }
      else if (ev.key === ']') self.slice.setRound(self.slice.round + 1);
      else if (ev.key === '[') self.slice.setRound(self.slice.round - 1);
      else if (ev.key === 's' || ev.key === 'S') { self.setViewMode(self.view === '3d' ? 'slice' : '3d'); self.fillLegend(); }
      else return;
      ev.preventDefault();
    });
    el.viewport.addEventListener('dragover', ev => ev.preventDefault());
    el.viewport.addEventListener('drop', ev => {
      ev.preventDefault();
      const f = ev.dataTransfer.files[0];
      if (f) f.text().then(text => { self.play(false); self.load(JSON.parse(text)); });
    });
  };

  App.prototype.refresh = function () { this.updateScene(); this.slice.draw(); this.fillClusters(); this.fillLegend(); };

  function start() {
    const ids = ['viewport', 'labels', 'hover', 'traceName', 'shots', 'verdict', 'event', 'clusters', 'legend', 'traceInfo',
                 'timeSlider', 'timePos', 'playPause', 'speed', 'prevEvent', 'nextEvent', 'prevRound', 'nextRound',
                 'viewIso', 'viewTop', 'viewSide', 'viewFit', 'optFuture', 'optBoundary', 'optLabels', 'optNull', 'optKeepNull',
                 'optFrontier', 'optEnvelope', 'optBackground', 'optColour', 'optZ', 'optSize', 'exportPng', 'openTrace',
                 'view3d', 'viewSlice', 'sliceCanvas', 'sliceBar', 'sliceRounds', 'slicePrev', 'sliceNext', 'optSliceFollow', 'timeline'];
    const el = {};
    for (const id of ids) el[id] = document.getElementById(id);
    const trace = JSON.parse(document.getElementById('trace').textContent);
    root.pgeApp = new App(trace, el);
  }

  root.PGEViz = { data, App, SliceView, Timeline, start };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.PGEViz;
  if (typeof document !== 'undefined' && document.getElementById('trace')) {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
  }
})(typeof window !== 'undefined' ? window : globalThis);
