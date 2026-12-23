"""reproduce.py: the step lists and the figures level (from the tracked CSVs, no runs/)."""

from __future__ import annotations

import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
import reproduce                                               # noqa: E402


def test_full_dry_run_lists_every_stage(capsys):
    reproduce.main(["full", "--dry-run", "--workers", "4"])
    out = capsys.readouterr().out
    for key in ("campaign standard.json", "campaign quant/ogs20.json", "sweeps bb_code_memory",
                "collect", "plot_case_c", "latency ogs 15", "plot_latency"):
        assert key in out
    assert "vivado" not in out
    reproduce.main(["full", "--dry-run", "--with-vivado", "--only", "synth"])
    assert "run_hw_synth.py" in capsys.readouterr().out


def test_figures_level_redraws_from_csv(tmp_path):
    reproduce.main(["figures", "--out", str(tmp_path)])
    for case, name in (("case_a", "case_a_combined"), ("case_b", "case_b_ler"), ("case_c", "case_c_combined"),
                       ("per_obs", "per_obs_flags"), ("quant", "quant_ler"), ("latency", "latency_1us")):
        assert (tmp_path / case / f"{name}.pdf").exists(), case
