"""plot_case_b: mask rejection rounds, rounds saved, sweep strict points, label placement."""
import json
import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analyze"))
import plot_case_b as pb  # noqa: E402


def test_first_fire_hist_matches_brute_force():
    rng = np.random.default_rng(3)
    n_rounds, n_det = 6, 40
    det_round = np.sort(rng.integers(0, n_rounds, n_det))
    dets = rng.random((500, n_det)) < 0.03
    idx = np.sort(rng.choice(n_det, 12, replace=False))
    hist = pb.first_fire_hist(dets, idx, det_round, n_rounds)
    brute = np.zeros(n_rounds, np.int64)
    for shot in dets:
        fired = [det_round[i] for i in idx if shot[i]]
        if fired:
            brute[min(fired)] += 1
    assert hist.tolist() == brute.tolist()
    assert hist.sum() == int(dets[:, idx].any(axis=1).sum())   # = the mask's rejected shots


def test_rounds_saved():
    assert pb.rounds_saved(np.array([0, 0, 0, 5]), 4) == 0.0            # last round saves 0
    assert pb.rounds_saved(np.array([7, 0, 0, 0]), 4) == pytest.approx(0.75)
    hist = np.array([3, 1, 0, 2, 4])
    mean_round = (np.arange(1, 6) * hist).sum() / hist.sum()
    assert pb.rounds_saved(hist, 5) == pytest.approx(1 - mean_round / 5)


def _sweep(path, ogs, accepted, errors, term, n=100, rounds=4):
    rows = [dict(threshold="-inf", accepted=n, errors=50, term_round_counts=[0, 0, 0, n]),
            dict(threshold="inf", accepted=accepted, errors=errors, term_round_counts=term)]
    path.write_text(json.dumps(dict(n_candidates=n, n_rounds=rounds, block_shots=rows,
                                    references={"none": {}, "protocol": {
                                        "accepted": 60, "errors_shots": 3}})))


def test_strict_points_reads_largest_view_and_rebuilds_reject_histogram(tmp_path):
    for view in ("s1_n50", "s1_n100"):
        d = tmp_path / "fam" / "cell" / "sweep" / view
        d.mkdir(parents=True)
        # 30 rejected: 5 in round 0, 10 in round 1, 0 in round 2, the rest (15) in the last
        # round, whose bin also holds the 70 accepted shots
        _sweep(d / f"B_{pb.DECODE}__ogs1.json", 1, 70, 2, [5, 10, 0, 85])
        _sweep(d / f"B_{pb.DECODE}__ogs5.json", 5, 50, 1, [5, 20, 5, 70])
    out = pb.strict_points(tmp_path, "fam", "cell")
    assert out["view"] == "s1_n100" and out["shots"] == 100 and out["rounds"] == 4
    assert [q["eta"] for q in out["pge"]] == [1, 5]
    assert out["pge"][0]["reject_hist"].tolist() == [5, 10, 0, 15]
    assert out["pge"][1]["reject_hist"].tolist() == [5, 20, 5, 20]
    bad = tmp_path / "fam" / "cell" / "sweep" / "s1_n100" / f"B_{pb.DECODE}__ogs8.json"
    _sweep(bad, 8, 70, 2, [20, 20, 0, 60])                  # 40 decided early, 30 rejected
    with pytest.raises(ValueError, match="inconsistent termination histogram"):
        pb.strict_points(tmp_path, "fam", "cell")


def test_labels_are_clear_and_nearest_their_own_point():
    pb.plt.close("all")
    # two descending curves close together, a star between them
    mk = lambda xs, ys: [dict(eta=e, reject_pct=x, ler=y)                   # noqa: E731
                         for e, x, y in zip((1, 2, 5, 10, 20, 50), xs, ys)]
    data = {"c1": dict(pge=mk([5, 15, 30, 45, 60, 75], [1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4]),
                       ps=dict(reject_pct=40, ler=3e-3)),
            "c2": dict(pge=mk([10, 20, 35, 50, 65, 80], [3e-3, 1.5e-3, 6e-4, 3e-4, 1.5e-4, 6e-5]),
                       ps=dict(reject_pct=55, ler=8e-4))}
    fig, ax = pb.plt.subplots(figsize=(pb.ps.COLUMN_WIDTH / 2, 1.9))
    for cell, col in (("c1", "C0"), ("c2", "C1")):
        pb.draw_curve(ax, data[cell], cell, col, "o")
    pb.style_ler_axes(ax, (2e-5, 4e-2))
    fig.canvas.draw()
    pt = fig.dpi / 72
    scene = pb.Scene(ax, pt)
    for cell in data:
        scene.add_curve(cell, data[cell])
    placed = pb.place_labels(ax, scene, "c1", data["c1"], 250)
    assert [e for e, _ in placed] == list(pb.LABEL_ETAS)
    by_eta = {q["eta"]: q for q in data["c1"]["pge"]}
    for e, bb in placed:
        assert scene.clear(bb)
        ctr = np.array([(bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2])
        own = ax.transData.transform((by_eta[e]["reject_pct"], by_eta[e]["ler"]))
        d_own = np.linalg.norm(ctr - own)
        assert all(np.linalg.norm(ctr - c) > d_own for c, _, key in scene.disc
                   if key != ("c1", e))
        # ink at least MARKER_CLEAR + LABEL_GAP from the marker's edge
        gap = math.hypot(max(bb.x0 - own[0], 0, own[0] - bb.x1),
                         max(bb.y0 - own[1], 0, own[1] - bb.y1)) / pt - pb.MS / 2
        assert gap >= pb.MARKER_CLEAR + pb.LABEL_GAP - 0.06
    for i, (_, b1) in enumerate(placed):
        assert all(not b1.overlaps(b2) for _, b2 in placed[i + 1:])
    pb.plt.close(fig)


def test_from_csv_redraws_figures(tmp_path):
    import shutil
    tracked = pb.paths.RESULT / "figures" / "case_b"
    for name in ("ler_points.csv", "rounds_saved.csv", "direct_ps_reference.csv"):
        shutil.copy(tracked / name, tmp_path / name)
    data = pb.load_csv(tmp_path)
    assert set(data) == {c[1] for c in pb.PANEL_A + pb.PANEL_B}
    for _, cell, *_r in pb.PANEL_B:
        assert all("saved" in q for q in data[cell]["pge"]) and "saved" in data[cell]["ps"]
    pb.main(["--from-csv", "--out", str(tmp_path)])
    for name in ("case_b_ler", "case_b_rounds_saved"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
