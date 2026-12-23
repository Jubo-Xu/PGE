#!/usr/bin/env python
"""Hardware number format vs floating point: the rejection-LER tradeoff of PGE's strict
point (reject every shot with a finite prior-weight gap), one point per over-grow value
eta, for one circuit per family.

A pair = two PGE runs differing only in `quant` (None vs the hardware's (4, 8, 16)), on
the same shots of stream s1 (the fixed-point run's view), judged by the same decoder run;
drawn only when both precisions keep at least MIN_ERRORS decoder errors.

Writes result/figures/quant/: quant_ler.{pdf,png}, pairs.csv, omitted.csv, number_format.json.

    python experiments/analyze/plot_quant.py [--runs-root R] [--out D] [--pge-backend B]
    python experiments/analyze/plot_quant.py --from-csv [--out D]    redraw from pairs.csv in D
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lib import paths                                     # noqa: E402
from lib.pge_runner import PGERun                         # noqa: E402
from lib.decoders import DecodeRun                        # noqa: E402
import paper_style as ps                                  # noqa: E402
import matplotlib.pyplot as plt                           # noqa: E402
from matplotlib.lines import Line2D                       # noqa: E402
from matplotlib.ticker import LogLocator, MultipleLocator, NullFormatter  # noqa: E402

MIN_ERRORS = 5                    # per precision; below it the pair is omitted
SEED = 1
QUANT = (4, 8, 16)                # frac, weight, gap bits (vw = gap): hardware 4,8,16,16
BACKEND = "python_sync_hardware"  # run-name prefix; --pge-backend cpp for the C++ core's runs
PGE_RUN = "{backend}__prior_weight_min__ogs{eta}_bps4__{prec}__s{seed}"
ETAS = (1, 2, 3, 5, 8, 10, 15, 20)
CIRCUITS = [   # family, cell, decode run (without the stream), legend label
    ("surface_code_memory", "surface_d7r7p0.002", "pymatching__demraw__masknone",
     r"Surface $d{=}7$, $p{=}0.002$"),
    ("color_code_memory", "color_d3r3p0.001", "chromobius__demraw__masknone", r"Colour $d{=}3$"),
    ("bb_code_memory", "bb_n72d6r6p0.001", "bposd__demraw__masknone", "BB [[72,12,6]]"),
    # case B: raw shots, every shot decoded, PGE replaces direct post-selection
    ("magic_state_cultivation", "cultivation_d3d9r0p0.001", "tesseract__demraw__masknone__all",
     "Cultivation 3/9"),
]
DASH = (0, (3, 1.6))
MS_FLOAT, MS_FIXED = 2.8, 4.6     # the hollow fixed-point ring encloses the float dot
FS_LEGEND, FS_TICK, FS_LABEL = 5, 6, 7


# ---- data ------------------------------------------------------------------------------

def prec_tag(quant) -> str:
    return "float" if quant is None else "q{}.{}.{}".format(*quant)


def check_pair(f: PGERun, q: PGERun) -> None:
    """The two runs differ only in the number format and sit on the same shots."""
    a, b = dict(f.config["pge"]), dict(q.config["pge"])
    if a.pop("quant") is not None or tuple(b.pop("quant")) != QUANT:
        raise ValueError(f"{f.dir.name} / {q.dir.name}: expected float vs {QUANT}")
    if a != b:
        raise ValueError(f"{f.dir.name} / {q.dir.name}: PGE configs differ: {a} vs {b}")
    for key in ("instance", "dem", "seed", "chunk_shots"):
        if f.config[key] != q.config[key]:
            raise ValueError(f"{f.dir.name} / {q.dir.name}: {key} differs")
    if f.config["sample_meta"]["circuit_sha256"] != q.config["sample_meta"]["circuit_sha256"]:
        raise ValueError(f"{f.dir.name} / {q.dir.name}: different circuits")


def strict_pair(gap_f: np.ndarray, gap_q: np.ndarray, cand: np.ndarray,
                err: np.ndarray) -> dict:
    """Strict-point counts of both precisions on the candidate shots (gap finite = rejected)."""
    rej_f, rej_q = np.isfinite(gap_f), np.isfinite(gap_q)
    n = int(cand.sum())
    out = dict(candidates=n, errors_before_pge=int(err[cand].sum()))
    for tag, rej in (("float", rej_f), ("fixed", rej_q)):
        acc = cand & ~rej
        out[f"{tag}_accepted"] = int(acc.sum())
        out[f"{tag}_errors"] = int(err[acc].sum())
        out[f"{tag}_reject_pct"] = 100.0 * (n - acc.sum()) / n
        out[f"{tag}_ler"] = err[acc].sum() / acc.sum() if acc.any() else float("nan")
    out["reject_diff_pp"] = out["fixed_reject_pct"] - out["float_reject_pct"]
    out["rejected_float_only"] = int((rej_f & ~rej_q & cand).sum())
    out["rejected_fixed_only"] = int((rej_q & ~rej_f & cand).sum())
    out["verdict_disagree"] = out["rejected_float_only"] + out["rejected_fixed_only"]
    out["verdict_disagree_pct"] = 100.0 * out["verdict_disagree"] / n
    return out


def load(runs_root: pathlib.Path, backend: str = BACKEND) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for family, cell, decode, label in CIRCUITS:
        base = runs_root / family / cell
        for eta in ETAS:
            name = dict(backend=backend, eta=eta, seed=SEED)
            q = PGERun(base / "pge" / PGE_RUN.format(prec=prec_tag(QUANT), **name))
            n = q.shots
            f = PGERun(base / "pge" / PGE_RUN.format(prec="float", **name), n)
            check_pair(f, q)
            d = DecodeRun(base / "decode" / f"{decode}__s{SEED}", n)
            if d.config["chunk_shots"] != q.config["chunk_shots"] or d.seed != q.seed:
                raise ValueError(f"{d.dir}: not on the PGE runs' shots")
            err = d.arrays["error"].any(axis=1)
            cand = ~d.arrays["reject"]
            rows.append(dict(circuit=label.replace("$", "").replace("{=}", "=").replace("\\", ""),
                             family=family, cell=cell, decoder=decode.split("__")[0],
                             decode_run=d.dir.name, eta=eta, shots=n,
                             float_run=f.dir.name, fixed_run=q.dir.name,
                             **strict_pair(f.final_gap.astype(np.float64),
                                           q.final_gap.astype(np.float64), cand, err)))
    df = pd.DataFrame(rows)
    keep = (df.float_errors >= MIN_ERRORS) & (df.fixed_errors >= MIN_ERRORS)
    return df[keep].reset_index(drop=True), df[~keep].reset_index(drop=True)


def read_pairs(out: pathlib.Path) -> pd.DataFrame:
    """pairs.csv back as the frame `figure` takes (values rounded to %.6g by the writer)."""
    pairs = pd.read_csv(out / "pairs.csv")
    need = {"cell", "eta", "float_reject_pct", "float_ler", "fixed_reject_pct", "fixed_ler"}
    if missing := need - set(pairs.columns):
        raise ValueError(f"{out / 'pairs.csv'}: missing columns {sorted(missing)}")
    if pairs[sorted(need - {"cell"})].isna().any().any():
        raise ValueError(f"{out / 'pairs.csv'}: NaN in a plotted column")
    return pairs


# ---- figure ----------------------------------------------------------------------------

def figure(pairs: pd.DataFrame, out: pathlib.Path) -> pathlib.Path:
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 1.9))
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.17, top=0.97)
    handles = []
    for family, cell, _, label in CIRCUITS:
        col, mk = ps.PROTOCOL[family]
        r = pairs[pairs.cell == cell].sort_values("eta")
        ax.plot(r.float_reject_pct, r.float_ler, color=col, ls="-", lw=0.9, marker=mk,
                ms=MS_FLOAT, mfc=col, mec=col, mew=0.3, zorder=3)
        ax.plot(r.fixed_reject_pct, r.fixed_ler, color=col, ls=DASH, lw=0.9, marker=mk,
                ms=MS_FIXED, mfc="none", mec=col, mew=0.6, zorder=4)
        handles.append(Line2D([], [], color=col, marker=mk, ls="-", lw=0.9, ms=3.2,
                              mfc=col, mec=col, label=label))
    ax.set_yscale("log")
    ax.set_xlim(0, 60)
    ax.set_ylim(7e-6, 1.2e-2)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_minor_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(LogLocator(10))
    ax.yaxis.set_minor_locator(LogLocator(10, subs=np.arange(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", which="major", color=ps.GRID, lw=0.45)
    ax.tick_params(labelsize=FS_TICK, length=2.4, pad=1.5)
    ax.tick_params(which="minor", length=1.3)
    ax.set_xlabel("Rejection rate (%)", fontsize=FS_LABEL, labelpad=1.5)
    ax.set_ylabel("LER on accepted shots", fontsize=FS_LABEL, labelpad=1.5)
    common = dict(fontsize=FS_LEGEND, labelspacing=0.2, borderpad=0.3, borderaxespad=0.3,
                  handletextpad=0.4, framealpha=0.85)
    ax.add_artist(ps.boxed_legend(ax, handles=handles, loc="lower left", handlelength=1.6,
                                  **common))
    ink = ps.INK_SECONDARY
    prec = [Line2D([], [], color=ink, ls="-", lw=0.9, marker="o", ms=MS_FLOAT, mfc=ink, mec=ink,
                   label="Floating point"),
            Line2D([], [], color=ink, ls=DASH, lw=0.9, marker="o", ms=MS_FIXED, mfc="none",
                   mec=ink, mew=0.6, label="Fixed point (hardware)")]
    ps.boxed_legend(ax, handles=prec, loc="upper right", handlelength=2.2, **common)
    return ps.save(fig, out / "quant_ler")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", type=pathlib.Path, default=paths.RUNS)
    ap.add_argument("--out", type=pathlib.Path, default=paths.RESULT / "figures" / "quant")
    ap.add_argument("--pge-backend", default=BACKEND, help=f"PGE run-name prefix (default {BACKEND})")
    ap.add_argument("--from-csv", action="store_true",
                    help="redraw from pairs.csv in --out (no runs/ access, no tables written)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.from_csv:
        print(figure(read_pairs(a.out), a.out))
        return
    pairs, omitted = load(a.runs_root, a.pge_backend)
    print(figure(pairs, a.out))
    pairs.to_csv(a.out / "pairs.csv", index=False, float_format="%.6g")
    omitted.to_csv(a.out / "omitted.csv", index=False, float_format="%.6g")
    (a.out / "number_format.json").write_text(json.dumps(dict(
        quant=dict(frac_bits=QUANT[0], weight_bits=QUANT[1], gap_bits=QUANT[2],
                   vw_bits=QUANT[2]),
        rules="weight w = ln((1-p)/p) rounded to the nearest 2^-frac nat (Python round), "
              "negative -> 0, clamped to the largest finite word; all-ones word = +inf; "
              "finite + finite saturates at all-ones - 1, inf absorbs "
              "(algorithms/pge_jit/quantization_hardware.py)",
        min_errors=MIN_ERRORS, seed=SEED, etas=list(ETAS)), indent=1) + "\n")
    for _, r in omitted.iterrows():
        print(f"omitted {r.cell} eta {r.eta}: errors float {r.float_errors}, "
              f"fixed {r.fixed_errors}")


if __name__ == "__main__":
    main()
