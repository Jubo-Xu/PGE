#!/usr/bin/env python
"""Layer 2 of the analysis: flat CSV tables from the batch sweeps.

    collect.py [--runs-root RUNS] [--data-root DATA] [--out result/tables]
               [--targets 0.99,0.95,0.9,0.8] [--curve-points 20]

Reads every `runs/<protocol>/<cell>/sweep/<sample key>/*.json` of batch_sweep.py
(plus the PGE run configs for cost.csv) and writes, raw counts in every row:
    cells.csv         one row per cell: code parameters, shots, decoders, over-grow values
    case_a.csv        per (cell, decoder, mask, over-grow): accept-all / strict points,
                      catch rate, termination, the reference gap at the same keep
    case_a_cells.csv  the same at cell level (shots x observables), block vs per-observable
    ref_curves.csv    the full gap-alone curve per (cell, gap decoder, mask)
    pge_curves.csv    the within-run threshold curve, subsampled to --curve-points rows
    case_b.csv        per (cell, rule): just-in-time, each mask, PGE strict per over-grow
    case_c.csv        per (cell, over-grow, keep target): gap alone, matched keep, same threshold
    cost.csv          per (cell, over-grow): core seconds per shot, flagged fraction, cluster size
    README.md         column definitions (the README string below)
Every table carries protocol, cell, family, n, d, d1, rounds and p parsed from the name.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from lib import paths                                    # noqa: E402
from lib.pge_runner import PGERun                        # noqa: E402
from lib.decoders import DecodeRun                       # noqa: E402
from acceptance_sweep import gap_column                  # noqa: E402

INF = float("inf")
NAME = re.compile(r"^(?P<family>[a-z]+)_(?:n(?P<n>\d+))?d(?P<d>\d+)(?:d(?P<d2>\d+))?r(?P<r>\d+)p(?P<p>[0-9.]+)$")
FOLD = re.compile(r"^fold_f(?P<f>\d+)p(?P<p>[0-9.]+)$")


# ---------------------------------------------------------------- helpers
def parse_cell(name: str) -> dict:
    """family, n, d, d1, rounds, p from the instance name (naming rule in protocols/)."""
    m = FOLD.match(name)
    if m:   # imported circuits: only the fault distance and p are in the name
        return {"family": "fold", "n": "", "d": "", "d1": int(m["f"]), "rounds": "",
                "p": float(m["p"])}
    m = NAME.match(name)
    if m is None:
        raise ValueError(f"instance name {name!r} does not follow the naming rule")
    g = m.groupdict()
    cultivation = g["d2"] is not None
    return {"family": g["family"], "n": int(g["n"]) if g["n"] else "",
            "d": int(g["d2"]) if cultivation else int(g["d"]),
            "d1": int(g["d"]) if cultivation else "", "rounds": int(g["r"]), "p": float(g["p"])}


def parse_stem(stem: str) -> dict:
    """case, decoder, mask, ogs from '<case>_<decoder>__mask<m>[__ogs<k>]'."""
    m = re.match(r"^(?P<case>A|B|C|ref)_(?P<decoder>.+?)__mask(?P<mask>[a-z_]+)(?:__ogs(?P<ogs>\d+))?$", stem)
    if m is None:
        raise ValueError(f"sweep file {stem!r} does not follow the batch_sweep naming")
    g = m.groupdict()
    return {"case": g["case"], "decoder": g["decoder"], "mask": g["mask"],
            "ogs": int(g["ogs"]) if g["ogs"] else None}


def loosest(rows: list[dict]) -> dict:
    return max(rows, key=lambda r: r["accepted"])


def strictest(rows: list[dict]) -> dict:
    return min(rows, key=lambda r: r["accepted"])


def at_least(rows: list[dict], accepted: int) -> dict | None:
    """The strictest row keeping at least `accepted`."""
    cand = [r for r in rows if r["accepted"] >= accepted]
    return min(cand, key=lambda r: r["accepted"]) if cand else None


def ratio(a, b):
    return a / b if b else ""


def ler(errors: int, accepted: int):
    return errors / accepted if accepted else ""


def subsample(rows: list[dict], k: int) -> list[dict]:
    """k rows evenly spaced by accepted count, first and last always included."""
    rows = sorted(rows, key=lambda r: -r["accepted"])
    if len(rows) <= k:
        return rows
    idx = sorted(set(np.linspace(0, len(rows) - 1, k).round().astype(int).tolist()))
    return [rows[i] for i in idx]


def sort_key(row: dict):
    """Order: code (family, n, d, d1), p, decoder / rule, mask, over-grow, target, keep."""
    def num(v, default=-1):
        try:
            return float(v)
        except (TypeError, ValueError):      # empty, or a ";" list
            return default
    return (row.get("protocol", ""), row.get("family", ""), num(row.get("n")), num(row.get("d")),
            num(row.get("d1")), num(row.get("p")), row.get("decoder", ""), row.get("rule", ""),
            row.get("case", ""), row.get("mask", ""), num(row.get("ogs")), -num(row.get("target"), 0),
            -num(row.get("accepted"), 0))


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols = list(rows[0].keys())
    for r in rows[1:]:
        for c in r:
            if c not in cols:
                cols.append(c)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- per cell
class Cell:
    def __init__(self, sweep_dir: pathlib.Path, data_root: pathlib.Path, runs_root: pathlib.Path):
        self.key = sweep_dir.name                                   # s<seed>_n<shots>
        self.seed, self.shots = (int(x) for x in self.key[1:].split("_n"))
        self.name = sweep_dir.parent.parent.name
        self.protocol = sweep_dir.parent.parent.parent.name
        self.runs_root = runs_root
        self.meta = json.loads((data_root / self.protocol / self.name / "meta.json").read_text())
        self.id = {"protocol": self.protocol, "cell": self.name, **parse_cell(self.name)}
        self.sweeps = {}
        for f in sorted(sweep_dir.glob("*.json")):
            self.sweeps[f.stem] = (parse_stem(f.stem), f)

    def load(self, stem: str) -> dict:
        return json.loads(self.sweeps[stem][1].read_text())

    def stems(self, case: str) -> list[str]:
        return [s for s, (info, _) in self.sweeps.items() if info["case"] == case]

    def ref_for(self, mask: str) -> dict | None:
        """The single gap-alone sweep under this mask, if there is exactly one."""
        hits = [s for s in self.stems("ref") if self.sweeps[s][0]["mask"] == mask]
        return self.load(hits[0]) if len(hits) == 1 else None

    def pge_run(self, pge_run: str) -> PGERun:
        """The PGE run named in a sweep, viewed as this cell's shots."""
        return PGERun(self.runs_root / self.protocol / self.name / "pge" / f"{pge_run}__s{self.seed}",
                      self.shots)

    def decode_run(self, decode_run: str) -> DecodeRun:
        return DecodeRun(self.runs_root / self.protocol / self.name / "decode"
                         / f"{decode_run}__s{self.seed}", self.shots)


def collect_cells(cell: Cell) -> dict:
    ogs = sorted({i["ogs"] for i, _ in cell.sweeps.values() if i["ogs"] is not None})
    decoders = sorted({i["decoder"] + "__mask" + i["mask"] for i, _ in cell.sweeps.values()})
    raw = cell.meta["dems"]["raw"]
    return {**cell.id, "sample": cell.key, "shots": int(cell.key.split("_n")[1]),
            "n_qubits": cell.meta["circuit"]["n_qubits"], "n_detectors": raw["n_detectors"],
            "n_faults": raw["n_faults"], "n_rounds": raw["total_rounds"],
            "n_observables": raw["n_observables"],
            "masks": "" if cell.meta.get("postselect") is None else "yes",
            "decoders": ";".join(decoders), "ogs": ";".join(map(str, ogs))}


def collect_case_a(cell: Cell, curve_points: int):
    a_rows, cell_rows, curve_rows = [], [], []
    for stem in cell.stems("A") + cell.stems("B"):
        info = cell.sweeps[stem][0]
        out = cell.load(stem)
        rows = out["block_shots"]
        base, strict = loosest(rows), strictest(rows)
        common = {**cell.id, "case": info["case"], "decoder": info["decoder"], "mask": info["mask"],
                  "ogs": info["ogs"], "pge_run": out["pge_run"], "decode_run": out["decode_run"],
                  "shots": out["shots"], "n_candidates": out["n_candidates"], "n_rounds": out["n_rounds"]}
        if info["case"] == "A":
            ref = cell.ref_for(info["mask"])
            ref_row = at_least(ref["block_shots"], strict["accepted"]) if ref else None
            a_rows.append({**common,
                           "base_accepted": base["accepted"], "base_errors": base["errors"],
                           "base_ler": ler(base["errors"], base["accepted"]),
                           "strict_accepted": strict["accepted"],
                           "strict_keep": ratio(strict["accepted"], out["n_candidates"]),
                           "strict_errors": strict["errors"],
                           "strict_ler": ler(strict["errors"], strict["accepted"]),
                           "catch_rate": 1 - ratio(strict["errors"], base["errors"]) if base["errors"] else "",
                           "mean_term_round": strict.get("mean_term_round", ""),
                           "ref_decoder": ref["decode_run"].split("__")[0] if ref else "",
                           "ref_accepted": ref_row["accepted"] if ref_row else "",
                           "ref_errors": ref_row["errors"] if ref_row else "",
                           "ref_ler": ler(ref_row["errors"], ref_row["accepted"]) if ref_row else ""})
            if out["per_obs_cells"] is not None and out["n_observables"] > 1:
                bc, pc = out["block_cells"], out["per_obs_cells"]
                b0, bs, ps_ = loosest(bc), strictest(bc), strictest(pc)
                cell_rows.append({**common, "n_observables": out["n_observables"],
                                  "base_cells": b0["accepted"], "base_errors": b0["errors"],
                                  "base_ler": ler(b0["errors"], b0["accepted"]),
                                  "block_cells": bs["accepted"],
                                  "block_keep": ratio(bs["accepted"], b0["accepted"]),
                                  "block_errors": bs["errors"], "block_ler": ler(bs["errors"], bs["accepted"]),
                                  "per_obs_cells": ps_["accepted"],
                                  "per_obs_keep": ratio(ps_["accepted"], b0["accepted"]),
                                  "per_obs_errors": ps_["errors"],
                                  "per_obs_ler": ler(ps_["errors"], ps_["accepted"])})
        for r in subsample(rows, curve_points):
            curve_rows.append({**common, "threshold": r["threshold"], "accepted": r["accepted"],
                               "keep": ratio(r["accepted"], out["n_candidates"]),
                               "errors": r["errors"], "ler": ler(r["errors"], r["accepted"]),
                               "mean_term_round": r.get("mean_term_round", "")})
    return a_rows, cell_rows, curve_rows


def collect_ref_curves(cell: Cell) -> list[dict]:
    rows = []
    for stem in cell.stems("ref"):
        info = cell.sweeps[stem][0]
        out = cell.load(stem)
        for r in sorted(out["block_shots"], key=lambda r: -r["accepted"]):
            rows.append({**cell.id, "decoder": info["decoder"], "mask": info["mask"],
                         "decode_run": out["decode_run"], "accept_rule": out["accept_rule"],
                         "n_candidates": out["n_candidates"], "threshold": r["threshold"],
                         "accepted": r["accepted"], "keep": ratio(r["accepted"], out["n_candidates"]),
                         "errors": r["errors"], "ler": ler(r["errors"], r["accepted"])})
    return rows


def collect_case_b(cell: Cell) -> list[dict]:
    rows, fixed_done = [], False
    for stem in cell.stems("B"):
        info = cell.sweeps[stem][0]
        out = cell.load(stem)
        refs = out["references"]
        jit = refs["none"]
        common = {**cell.id, "decoder": info["decoder"], "decode_run": out["decode_run"],
                  "shots": out["shots"], "n_rounds": out["n_rounds"]}
        if not fixed_done:          # the mask points do not depend on the over-grow value
            rows.append({**common, "rule": "jit", "ogs": "", "accepted": jit["accepted"],
                         "keep": jit["accepted_of_all"], "errors": jit["errors_shots"],
                         "ler": jit["ler_shots"], "catch_rate": 0.0, "mean_term_round": ""})
            for name, p in refs.items():
                if name != "none":
                    rows.append({**common, "rule": f"mask_{name}", "ogs": "", "accepted": p["accepted"],
                                 "keep": p["accepted_of_all"], "errors": p["errors_shots"],
                                 "ler": p["ler_shots"],
                                 "catch_rate": 1 - ratio(p["errors_shots"], jit["errors_shots"]) if jit["errors_shots"] else "",
                                 "mean_term_round": ""})
            fixed_done = True
        s = strictest(out["block_shots"])
        rows.append({**common, "rule": "pge_strict", "ogs": info["ogs"], "accepted": s["accepted"],
                     "keep": s["accepted_of_all"], "errors": s["errors"],
                     "ler": ler(s["errors"], s["accepted"]),
                     "catch_rate": 1 - ratio(s["errors"], jit["errors_shots"]) if jit["errors_shots"] else "",
                     "mean_term_round": s.get("mean_term_round", "")})
    return rows


def collect_case_c(cell: Cell, targets: list[float]) -> list[dict]:
    """Computed exactly from the stored arrays (the sweep's grid is too coarse near
    full acceptance); candidates = the tier-2 decode run's own mask."""
    rows = []
    for stem in cell.stems("C"):
        info = cell.sweeps[stem][0]
        out = cell.load(stem)
        decode = cell.decode_run(out["decode_run"])
        assert decode.config["mask"] == out["mask"], (stem, decode.config["mask"], out["mask"])
        cand = ~decode.reject
        err = decode.error.any(axis=1)[cand]
        soft, sign = gap_column(decode)
        soft = sign * soft[cand]                                  # higher = better
        final = cell.pge_run(out["pge_run"]).final_gap.astype(np.float64)[cand]
        passed = np.isinf(final)                                  # PGE strict as tier 1
        n = len(err)
        early = int((~passed).sum())
        assert n == out["n_candidates"] and early == max(out["tier2"]["grid"], key=lambda e: e["threshold"])["early_rejected"]
        order = np.sort(soft)[::-1]                               # gap alone: accept the top k
        order_p = np.sort(soft[passed])[::-1]                     # after PGE: the top k of the rest
        for tgt in targets:
            k = int(np.ceil(tgt * n - 1e-9))
            if k < 1 or k > n:
                continue
            t = order[k - 1]
            acc0 = soft >= t                                      # ties included: keep >= target
            ka, ea = int(acc0.sum()), int(err[acc0].sum())
            acc_same = acc0 & passed
            kc, ec = int(acc_same.sum()), int(err[acc_same].sum())
            if len(order_p) >= ka:
                tm = order_p[ka - 1]
                acc_m = passed & (soft >= tm)
                km, em, reach = int(acc_m.sum()), int(err[acc_m].sum()), True
            else:
                km = em = ""
                reach = False
            rows.append({**cell.id, "decoder": info["decoder"], "mask": info["mask"], "ogs": info["ogs"],
                         "pge_run": out["pge_run"], "tier2_run": out["tier2"]["run"],
                         "soft_name": out["tier2"]["soft_name"], "accept_rule": out["tier2"]["accept_rule"],
                         "n_candidates": n, "early_rejected": early, "r": early / n,
                         "target": tgt, "tier2_threshold": float(sign * t),
                         "gap_accepted": ka, "gap_keep": ka / n, "gap_errors": ea, "gap_ler": ler(ea, ka),
                         "matched_reachable": reach,
                         "matched_accepted": km, "matched_keep": km / n if reach else "",
                         "matched_errors": em, "matched_ler": ler(em, km) if reach else "",
                         "same_thr_accepted": kc, "same_thr_keep": kc / n, "same_thr_errors": ec,
                         "same_thr_ler": ler(ec, kc),
                         "overlap": 1 - (ka - kc) / early if early else ""})
    return rows


def collect_cost(cell: Cell) -> list[dict]:
    rows, seen = [], set()
    for stem in cell.stems("A") + cell.stems("B"):
        info = cell.sweeps[stem][0]
        out = cell.load(stem)
        if out["pge_run"] in seen:
            continue
        seen.add(out["pge_run"])
        run = cell.pge_run(out["pge_run"])
        final = run.final_gap
        mcc = run.arrays.get("max_cluster_check_nodes")
        s = strictest(out["block_shots"])
        metas = [run.chunk_meta(k) for k, _, _ in run.chunks()]      # whole chunks of the view
        seconds = sum(m["seconds"] for m in metas)
        core = sum(m["seconds"] * m["workers"] for m in metas)
        rows.append({**cell.id, "ogs": info["ogs"], "pge_run": out["pge_run"], "shots": run.shots,
                     "workers": ";".join(str(m["workers"]) for m in metas), "seconds": seconds,
                     "core_seconds_per_shot": core / (len(metas) * run.chunk_shots),
                     "flagged_fraction": float(np.isfinite(final).mean()),
                     "mean_term_round_strict": s.get("mean_term_round", ""),
                     "term_mask": info["mask"], "n_rounds": out["n_rounds"],
                     "max_cluster_check_nodes_max": int(mcc.max()) if mcc is not None else "",
                     "max_cluster_check_nodes_mean": float(mcc.mean()) if mcc is not None else ""})
    return rows


README = """# result/tables

Flat tables computed by `experiments/analyze/collect.py` from the batch sweeps under
`runs/<protocol>/<cell>/sweep/<sample key>/` (see `experiments/README.md`).  Every
row carries raw counts (`accepted`, `errors`) so confidence intervals can be computed
later; `ler` columns are `errors / accepted`.  Common columns: `protocol`, `cell`
(instance name), `family` (surface, color, bb, cultivation), `n` (BB block length),
`d` (code distance; cultivation: d2), `d1` (cultivation only), `rounds`, `p`.

- `cells.csv`: one row per cell. `shots`, `n_qubits`, `n_detectors`, `n_faults`,
  `n_rounds` (streaming rounds), `n_observables`, `masks` (yes when the instance has
  postselection masks), `decoders` (decode runs present as `<decoder>__mask<m>`),
  `ogs` (over-grow values with a sweep).
- `case_a.csv`: one row per (cell, decoder, mask, over-grow) from the `A_` sweeps.
  `base_*`: PGE accept-all (= the decoder alone under the mask). `strict_*`: PGE rejects
  every flagged shot; `strict_keep` is of the mask's candidates. `catch_rate` = 1 -
  strict_errors / base_errors. `mean_term_round` over candidates at the strict point.
  `ref_*`: the gap-alone sweep under the same mask (the `ref_decoder`'s own verdicts),
  at the strictest threshold keeping at least `strict_accepted` shots; empty when the
  cell has no gap decoder.
- `case_a_cells.csv`: cells = shots x observables, instances with several observables
  only. `block_*`: block gating (one verdict per shot), `per_obs_*`: per-observable
  gating, both at the strict point; `*_keep` is of `base_cells`.
- `ref_curves.csv`: every threshold row of each gap-alone sweep (`accept_rule` tells
  whether higher or lower values are accepted).
- `pge_curves.csv`: the prior-weight threshold curve within one PGE run (`A_` and `B_`
  sweeps), subsampled to about 20 rows per run, loosest first.
- `case_b.csv`: cultivation, decoder with every shot decoded. `rule`: `jit` (accept
  all), `mask_<name>` (direct postselection), `pge_strict` (one row per `ogs`).
  `keep` is of all shots. `catch_rate` is against the `jit` errors.
- `case_c.csv`: one row per (cell, over-grow, keep `target`). `r` = early-rejected
  fraction. `gap_*`: the tier-2 gap alone at the strictest threshold keeping >= target.
  `matched_*`: PGE strict then the gap, at the strictest tier-2 threshold keeping at
  least `gap_accepted` shots (`matched_reachable` false when PGE alone keeps fewer).
  `same_thr_*`: PGE strict in front of the gap at `tier2_threshold` (the gap's own
  point); `overlap` = fraction of PGE's rejects the gap would also have rejected.
- `cost.csv`: one row per (cell, over-grow) from the PGE run config and result:
  `core_seconds_per_shot` = sum over the view's chunks of seconds x workers, per shot (`workers` lists the chunks' pool sizes), `flagged_fraction` over all
  shots, `mean_term_round_strict` from the sweep under `term_mask`, cluster size
  columns from `max_cluster_check_nodes`.  The seconds are wall time of a pool on a
  shared machine (the over-grow 15 runs shared it with tesseract), so they are a
  rough cost indication, not a measurement; cluster size and termination are exact.
"""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--out", type=pathlib.Path, default=paths.RESULT / "tables")
    ap.add_argument("--targets", default="0.99,0.95,0.9,0.8")
    ap.add_argument("--curve-points", type=int, default=20)
    a = ap.parse_args(argv)
    targets = [float(x) for x in a.targets.split(",")]

    tables = {k: [] for k in ("cells", "case_a", "case_a_cells", "ref_curves", "pge_curves",
                              "case_b", "case_c", "cost")}
    sweep_dirs = sorted(a.runs_root.glob("*/*/sweep/*"))
    for sd in sweep_dirs:
        cell = Cell(sd, a.data_root, a.runs_root)
        tables["cells"].append(collect_cells(cell))
        rows_a, rows_cells, rows_curves = collect_case_a(cell, a.curve_points)
        tables["case_a"] += rows_a
        tables["case_a_cells"] += rows_cells
        tables["pge_curves"] += rows_curves
        tables["ref_curves"] += collect_ref_curves(cell)
        tables["case_b"] += collect_case_b(cell)
        tables["case_c"] += collect_case_c(cell, targets)
        tables["cost"] += collect_cost(cell)
        print(f"{cell.protocol}/{cell.name} {cell.key}: {len(cell.sweeps)} sweeps", flush=True)

    for name, rows in tables.items():
        rows.sort(key=sort_key)
        write_csv(a.out / f"{name}.csv", rows)
        print(f"{name}.csv: {len(rows)} rows")
    (a.out / "README.md").write_text(README + f"\nLast collected {datetime.date.today()} from "
                                     f"{len(sweep_dirs)} cells under {a.runs_root}.\n")


if __name__ == "__main__":
    main()
