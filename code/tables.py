"""Таблицы 1–4 и S1–S4 из results/*.csv (их пишет code/analyze_pref.py); руками числа не вписываются.
Пишет results/tables/<имя>.md (Markdown, как в статье). Запуск из корня репозитория: python code/tables.py
"""
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
RES = os.path.join(ART, "results")
CSV = {n[:-4]: pd.read_csv(os.path.join(RES, n)) for n in os.listdir(RES) if n.endswith(".csv")}
NAME = {"orca": "orca_dpo_pairs", "uf_gap4": "UltraFeedback, gap ≥ 4", "uf_gap2": "UltraFeedback, gap ≥ 2",
        "hh": "HH-RLHF", "shp": "SHP", "uf_gap0": "UltraFeedback, gap > 0"}
SCN = {"qwen1.5b": "Qwen2.5-1.5B", "qwen0.5b": "Qwen2.5-0.5B", "smollm1.7b": "SmolLM2-1.7B"}
COND = {"none": "all pairs", "filter": "length filter", "covariate": "length covariates"}


def fmt(x, how=None):
    if how == "int":
        return f"{int(round(x)):,}"
    if how == "pct":
        return f"{100 * x:.1f}"
    if how == "cpct0":
        return f"{100 * (1 - x):.0f}"
    if how == "pct0":
        return f"{100 * x:.0f}"
    if how == "d":
        return f"{x:+.3f}".replace("-", "−")
    if how == "o":
        return f"{max(x, 1 - x):.3f}"
    if how == "e":
        m, e = f"{x:.1e}".split("e")
        return f"{m}·10<sup>{int(e)}</sup>".replace("-", "−")
    if how in ("2", "4"):
        return f"{x:.{how}f}"
    s = f"{x:.3f}"
    return s.replace("-", "−") if x < 0 else s


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ci3(lo, hi, how=None):
    return f"[{fmt(lo, how)}, {fmt(hi, how)}]"


def t1():
    th = CSV["theory"]
    rows = []
    for s in ("orca", "uf_gap4", "uf_gap2", "hh", "uf_gap0", "shp"):
        for c in ("none", "filter"):
            r = th[(th["sample"] == s) & (th.cond == c)].iloc[0]
            rows.append([NAME[s], COND[c], f"{int(r.n):,}", f"{int(r.n_swapped):,}", fmt(r.q), fmt(r.A_hat),
                         fmt(r.auc_obs), f"{fmt(r.bound_lo)}–{fmt(r.bound_hi)}", fmt(r.len_A_hat)])
    return ("**Table 1.** Swap detection by the raw likelihood margin. q: share of clean pairs in which the scorer "
            "gives the labelled-better response the higher mean token log-likelihood; Â: pairwise agreement of the "
            "clean margins (eq. (3)), computed without the swap labels; AUC: observed AUC of −m for the swap; "
            "bounds of Proposition 2; last column: Â of the length difference. Values below 0.5 mean that the "
            "signal points the other way; the separation is then 1 − AUC. SHP: presentation order randomized with "
            "ρ = 0.5 instead of swaps.\n\n"
            + md(["Source", "Pairs", "n", "Swapped", "q", "Â", "AUC", "Bounds on A", "Â, length"], rows))


def t2():
    b = CSV["bins"]
    rows = []
    for s in ("uf_gap2", "uf_gap4", "shp"):
        for c in ("none", "filter"):
            for _, r in b[(b["sample"] == s) & (b.cond == c)].sort_values("bin_lo").iterrows():
                lab = f"≥ {r.bin_lo:g}" if r.bin_hi > 50 else (f"{r.bin_lo:g}–{r.bin_hi:g}" if s == "shp" else
                                                               {2.0: "2", 2.5: "2.5–3", 3.5: "3.5–4", 4.5: "4.5–5",
                                                                5.5: "5.5–6"}[r.bin_lo])
                short = {"uf_gap2": "UF ≥ 2", "uf_gap4": "UF ≥ 4", "shp": "SHP"}[s]
                rows.append([short, COND[c], lab, f"{int(r.n):,}", fmt(r.q), f"{fmt(r.A_hat)} {ci3(r.A_lo, r.A_hi)}",
                             f"{fmt(r.auc_obs)} {ci3(r.auc_lo, r.auc_hi)}", fmt(r.len_A_hat)])
    return ("**Table 2.** Label strength within one source: rating gap (UltraFeedback) and vote ratio (SHP). Â and "
            "observed AUC with 95 % bootstrap intervals (pairs resampled within the bin, B = 3000). UF ≥ 2, UF ≥ 4: "
            "the UltraFeedback samples drawn with rating gaps of at least 2 and at least 4.\n\n"
            + md(["Sample", "Pairs", "Gap / ratio", "n", "q", "Â [95 %]", "AUC [95 %]", "Â, length"], rows))


def t3():
    bl = CSV["beyond_length"]
    th = CSV["theory"]
    rows = []
    for _, r in bl.iterrows():
        f = th[(th["sample"] == r["sample"]) & (th.cond == "filter")].iloc[0]
        rows.append([NAME[r["sample"]], f"{int(r.n):,}", fmt(r.auc_length), fmt(r.auc_length_margin),
                     f"{fmt(r.gain, 'd')} {ci3(r.lo, r.hi, 'd')}", f"{fmt(f.auc_obs, 'o')} ({int(f.n):,})"])
    return ("**Table 3.** Value of the margin beyond length. Out-of-fold logistic regression on the length features "
            "(d, |d|) and on (m, d, |d|), all pairs; gain with a paired 95 % bootstrap interval (B = 3000). Last "
            "column: separation max(AUC, 1 − AUC) of the raw margin on length-filtered pairs (n).\n\n"
            + md(["Source", "n", "Length only", "Length + margin", "Gain [95 %]", "Margin, length filter"], rows))


def t4():
    sc = CSV["scorers"]
    rows = []
    for s, lab in (("orca_487", "orca_dpo_pairs (487 drawn)"),
                   ("uf_gap4_2000", "UltraFeedback, gap ≥ 4 (2,000 drawn)")):
        for c in ("none", "filter"):
            d = sc[(sc["sample"] == s) & (sc.cond == c)].set_index("scorer")
            rows.append([lab, COND[c], f"{int(d.n.iloc[0]):,}"]
                        + [f"{fmt(d.loc[k, 'auc_obs'], 'o')} (q {fmt(d.loc[k, 'q'])})" for k in SCN])
    return ("**Table 4.** Three scorer models on the same pairs: separation max(AUC, 1 − AUC) of the raw margin and "
            "agreement q. Pairwise differences with bootstrap intervals are in Table S3.\n\n"
            + md(["Sample", "Pairs", "n"] + list(SCN.values()), rows))


def s1():
    a = CSV["check_A"]
    rows = []
    for _, r in a.iterrows():
        what = r.what
        stored = "logistic OOF" if what == "margin, raw rank (vs OOF)" else "stored report"
        smp = {"orca_487": "orca_dpo_pairs, 487 drawn", "uf_gap4_2000": "UltraFeedback, gap ≥ 4, 2,000 drawn"}.get(
            r["sample"], NAME.get(r["sample"], r["sample"].replace("shp ratio", "SHP, vote ratio")))
        rows.append([smp, SCN.get(r.scorer, r.scorer), COND.get(r.cond, r.cond), f"{int(r.n):,}", what,
                     fmt(r.recomputed, "4"), f"{fmt(r.stored, '4')} ({stored})", f"{r['diff']:.1e}"])
    return ("**Table S1.** Recomputation against the stored reports of the earlier study. Rows marked “raw rank (vs "
            "OOF)” compare the raw AUC of −m with the out-of-fold logistic-regression AUC; they differ in orientation "
            "(raw AUC below 0.5 on orca) and, in small or near-chance samples, by fold-wise sign flips of the fitted "
            "coefficient.\n\n"
            + md(["Sample", "Scorer", "Pairs", "n", "Quantity", "Recomputed", "Compared with", "Difference"], rows))


def s2():
    sw = CSV["sweep"]
    rows = []
    for (s, c, sig), d in sw.groupby(["sample", "cond", "signal"], sort=False):
        d = d.sort_values("rho")
        rows.append([NAME[s], COND[c], sig] + [f"{fmt(r['mean'])} [{fmt(r.q025)}, {fmt(r.q975)}]"
                                               for _, r in d.iterrows()])
    return ("**Table S2.** AUC under new random swaps at share ρ (200 draws each, seed 1337): mean and central 95 % "
            "range. The swap only changes the sign of m and d, so no rescoring is needed.\n\n"
            + md(["Source", "Pairs", "Signal"] + [f"ρ = {r:g}" for r in sorted(sw.rho.unique())], rows))


def s3():
    con = CSV["contrasts"]
    rows = []
    for _, r in con.iterrows():
        nm = r.contrast.replace("orca_487", "orca_dpo_pairs (487 drawn)").replace(
            "uf_gap4_2000", "UltraFeedback, gap ≥ 4 (2,000 drawn)")
        for k, v in SCN.items():
            nm = nm.replace(k, v)
        for k, v in NAME.items():
            nm = re.sub(rf"\b{k}\b", v, nm)
        rows.append([r.family if r.family != "H1" else "C (primary)", nm, fmt(r.delta, "d"),
                     ci3(r.lo, r.hi, "d"), fmt(r.p_two), fmt(r.q_bh)])
    return ("**Table S3.** All planned contrasts: point estimate, 95 % bootstrap interval (B = 3000, seed 1337), "
            "two-sided bootstrap p and Benjamini–Hochberg q over the contrasts of sections C, D and E (the primary "
            "contrast is not corrected). For scorer contrasts the difference is between raw AUCs of −m; on "
            "orca, where AUC < 0.5, a negative value favours the first scorer.\n\n"
            + md(["Family", "Contrast", "Δ", "95 % interval", "p", "q (BH)"], rows))


def s4():
    sym = CSV["symmetric"]
    rows = []
    for _, r in sym.iterrows():
        rows.append([NAME.get(r["sample"], r["sample"]).replace("uf_gap4 first 2000 (DPO)",
                                                                  "UltraFeedback gap ≥ 4, first 2,000 pairs"),
                     r.score, f"{int(r.n):,}", fmt(r.auc), "—" if pd.isna(r.lo) else ci3(r.lo, r.hi),
                     "—" if pd.isna(r.q_bh) else fmt(r.q_bh, "2")])
    return ("**Table S4.** AUC of symmetric scores for the swap (Proposition 1), with 95 % bootstrap intervals and "
            "BH-corrected q for the null value 0.5. The signed margin is shown for reference.\n\n"
            + md(["Sample", "Score", "n", "AUC", "95 % interval", "q (BH)"], rows))


TABLES = dict(t1=t1, t2=t2, t3=t3, t4=t4, s1=s1, s2=s2, s3=s3, s4=s4)


def main():
    d = os.path.join(RES, "tables")
    os.makedirs(d, exist_ok=True)
    for name, f in TABLES.items():
        with open(os.path.join(d, name + ".md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f() + "\n")
    print(f"таблиц записано: {len(TABLES)} в results/tables/")


if __name__ == "__main__":
    main()
