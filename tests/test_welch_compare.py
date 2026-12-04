"""Welch analysis must reproduce the worked example in the EMADE stats slides."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

import welch_compare as wc  # noqa: E402

BASE = [100, 110, 95, 80, 115, 105, 99, 101, 102, 90]
ARM = [98, 99, 97, 95, 102, 96, 90]


def test_matches_slide_example():
    # slide: t = 0.8704, v = 12.2683, one-tailed p = 0.2004 for H1: X1 (baseline) > X2
    r = wc.welch(np.array(BASE, float), np.array(ARM, float))
    assert abs(r["t"] - 0.8704) < 1e-3
    assert abs(r["df"] - 12.2683) < 1e-3
    assert abs(r["p_one_tailed"] - 0.2004) < 1e-3


def test_matches_scipy():
    from scipy import stats
    x, y = np.array(BASE, float), np.array(ARM, float)
    ref = stats.ttest_ind(x, y, equal_var=False, alternative="greater")
    r = wc.welch(x, y)
    assert abs(r["t"] - ref.statistic) < 1e-9 and abs(r["p_one_tailed"] - ref.pvalue) < 1e-9


def test_direction_of_alternative():
    hi, lo = np.array([10, 11, 12, 13, 14.]), np.array([1, 2, 3, 4, 5.])
    assert wc.welch(hi, lo)["p_one_tailed"] < 0.01      # arm better -> small p
    assert wc.welch(lo, hi)["p_one_tailed"] > 0.99      # arm worse  -> p near 1


def test_holm():
    adj = wc.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    assert all(a <= 1 for a in adj)


def test_power_table_matches_standard_values():
    assert wc.n_needed(0.8) == 21 and wc.n_needed(0.5) == 51 and wc.n_needed(1.0) == 14
    assert wc.n_needed(-0.2) is None


def test_unit_aggregation(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("unit,value\na,1\na,3\nb,10\n")
    vals, units = wc.read_values(str(p), "value", "unit")
    assert list(vals) == [2.0, 10.0] and units == ["a", "b"]


def test_cli_runs(tmp_path, capsys, monkeypatch):
    for name, vals in (("b", BASE), ("x", [v + 15 for v in BASE])):
        (tmp_path / f"{name}.txt").write_text("\n".join(map(str, vals)))
    monkeypatch.setattr(sys, "argv", ["welch_compare.py", "--baseline", f"base={tmp_path}/b.txt",
                                      "--arm", f"x={tmp_path}/x.txt"])
    wc.main()
    out = capsys.readouterr().out
    assert "| x |" in out and "Holm" in out


def test_constant_arms_do_not_crash():
    import numpy as np
    import welch_compare as wc
    r = wc.welch(np.full(10, 0.5), np.full(10, 0.5))
    assert r["t"] == 0.0 and r["p_one_tailed"] == 1.0
    r = wc.welch(np.full(10, 1.0), np.full(10, 0.5))
    assert r["p_one_tailed"] == 0.0
    p = wc.paired(np.full(10, 0.5), np.full(10, 0.5))
    assert p["p_one_tailed"] == 1.0
