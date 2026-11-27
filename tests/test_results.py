"""Проверки опубликованных результатов: python -m pytest tests"""
import csv
import hashlib
import os

ART = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ART, "results")


def rows(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_recomputation():
    bad = [r for r in rows("check_A.csv") if r["what"] != "margin, raw rank (vs OOF)" and abs(float(r["diff"])) > 1e-6]
    assert not bad


def test_proposition2_bounds():
    # q² ≤ Â ≤ 1 − (1 − q)² на каждой выборке
    for r in rows("theory.csv"):
        q, a = float(r["q"]), float(r["A_hat"])
        assert q * q - 1e-9 <= a <= 1 - (1 - q) ** 2 + 1e-9


def test_swap_share_invariance():
    by = {}
    for r in rows("sweep.csv"):
        by.setdefault((r["sample"], r["cond"], r["signal"]), []).append(float(r["mean"]))
    assert max(max(v) - min(v) for v in by.values()) < 0.005


def test_symmetric_scores_contain_half():
    for r in rows("symmetric.csv"):
        if r["lo"] not in ("", "nan"):
            assert float(r["lo"]) <= 0.5 <= float(r["hi"])


def test_primary_contrast():
    h1 = [r for r in rows("contrasts.csv") if r["family"] == "H1"]
    assert len(h1) == 1 and float(h1[0]["lo"]) > 0


def test_plan_hash():
    with open(os.path.join(ART, "plan", "ANALYSIS_PLAN.md"), "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(ART, "plan", "ANALYSIS_PLAN.md.sha256"), encoding="utf-8") as f:
        assert h in f.read()
