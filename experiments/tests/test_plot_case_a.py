"""plot_case_a: redraw the figures from the tracked CSV tables (no runs/ access)."""
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analyze"))
import plot_case_a as pa  # noqa: E402

TRACKED = pa.paths.RESULT / "figures" / "case_a"


def test_from_csv_redraws_figures(tmp_path):
    for name in ("ler_improvement.csv", "rounds_saved.csv"):
        shutil.copy(TRACKED / name, tmp_path / name)
    data = pa.load_csv(tmp_path)
    assert set(data) == {c["cell"] for c in pa.CIRCUITS}
    for d in data.values():
        assert [q["ogs"] for q in d["points"]] == sorted(q["ogs"] for q in d["points"])
        assert all(k in {q["ogs"] for q in d["points"]} for k in pa.OVER_GROW_DOTS)
        assert all(q["errors"] >= pa.MIN_ERRORS for q in pa.improvement_points(d))
    pa.main(["--from-csv", "--out", str(tmp_path)])
    for name in ("ler_improvement", "rounds_saved", "case_a_combined"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
