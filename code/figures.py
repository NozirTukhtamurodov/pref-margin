"""Рисунки статьи о данных предпочтений: Fig. 1 (Â по силе метки) и Fig. S1 (AUC при разной доле перестановок).
Только из results/*.csv. Запуск из корня репозитория: python code/figures.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from style import BLUE, GREY, ORANGE, PURPLE, plt  # noqa: E402

plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]

RES = os.path.join(ART, "results")
OUT = os.path.join(ART, "figures")
os.makedirs(OUT, exist_ok=True)
BINS = pd.read_csv(os.path.join(RES, "bins.csv"))
SW = pd.read_csv(os.path.join(RES, "sweep.csv"))
TH = pd.read_csv(os.path.join(RES, "theory.csv"))
NAMES = {"orca": "orca_dpo_pairs", "uf_gap4": "UltraFeedback, gap ≥ 4", "uf_gap2": "UltraFeedback, gap ≥ 2",
         "hh": "HH-RLHF", "shp": "SHP"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("записан рисунок", name)


def label(lo, hi, ratio=False):
    if hi > 50:
        return f"≥ {lo:g}"
    if ratio:
        return f"{lo:g}–{hi:g}"
    return {2.0: "2", 2.5: "2.5–3", 3.5: "3.5–4", 4.5: "4.5–5", 5.5: "5.5–6"}[lo]


def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
    ax = axs[0]
    ticks = sorted(BINS[BINS["sample"] == "uf_gap2"].bin_lo.unique())
    pos = {b: i for i, b in enumerate(ticks)}
    style = {("uf_gap2", "none"): (BLUE, "-", "o", "gap ≥ 2 sample, all pairs"),
             ("uf_gap2", "filter"): (BLUE, "--", "s", "gap ≥ 2 sample, length filter"),
             ("uf_gap4", "none"): (ORANGE, "-", "D", "gap ≥ 4 sample, all pairs"),
             ("uf_gap4", "filter"): (ORANGE, "--", "^", "gap ≥ 4 sample, length filter")}
    off = {("uf_gap2", "none"): -0.12, ("uf_gap2", "filter"): -0.04, ("uf_gap4", "none"): 0.04,
           ("uf_gap4", "filter"): 0.12}
    for (s, c), (col, ls, mk, lab) in style.items():
        d = BINS[(BINS["sample"] == s) & (BINS.cond == c)].sort_values("bin_lo")
        x = np.array([pos[b] for b in d.bin_lo]) + off[(s, c)]
        ax.errorbar(x, d.A_hat, yerr=[d.A_hat - d.A_lo, d.A_hi - d.A_hat], color=col, ls=ls, marker=mk, ms=4,
                    lw=1.2, capsize=2, elinewidth=0.8, label=lab)
    d2 = BINS[(BINS["sample"] == "uf_gap2") & (BINS.cond == "none")].sort_values("bin_lo")
    ax.set_xticks(range(len(ticks)), [label(a, b) for a, b in zip(d2.bin_lo, d2.bin_hi, strict=True)])
    ax.set_xlabel("UltraFeedback rating gap of the pair")
    ax.set_ylabel("detection AUC (Â, 95 % interval)")
    ax.set_title("(a) UltraFeedback", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax = axs[1]
    for c, ls, mk, lab in (("none", "-", "o", "all pairs"), ("filter", "--", "s", "length filter")):
        d = BINS[(BINS["sample"] == "shp") & (BINS.cond == c)].sort_values("bin_lo")
        x = np.arange(len(d)) + (-0.06 if c == "none" else 0.06)
        ax.errorbar(x, d.A_hat, yerr=[d.A_hat - d.A_lo, d.A_hi - d.A_hat], color=PURPLE, ls=ls, marker=mk, ms=4,
                    lw=1.2, capsize=2, elinewidth=0.8, label=lab)
    ax.set_xticks(range(len(d)), [label(a, b, True) for a, b in zip(d.bin_lo, d.bin_hi, strict=True)])
    ax.set_xlabel("SHP vote ratio of the pair")
    ax.set_title("(b) SHP, presentation order", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    for ax in axs:
        ax.axhline(0.5, color=GREY, lw=0.7, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, lw=0.4, color="#dddddd")
        ax.set_axisbelow(True)
    axs[0].set_ylim(0.4, 0.95)
    fig.tight_layout()
    save(fig, "fig1")


def figS1():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    cols = {"orca": BLUE, "uf_gap4": ORANGE, "uf_gap2": PURPLE, "hh": GREY, "shp": "#2f9e6e"}
    for ax, sig, title in zip(axs, ("margin", "length"), ("(a) likelihood margin", "(b) length difference"),
                              strict=True):
        for s, col in cols.items():
            d = SW[(SW["sample"] == s) & (SW.cond == "none") & (SW.signal == sig)].sort_values("rho")
            ax.plot(d.rho, d["mean"], color=col, marker="o", ms=3, lw=1.2, label=NAMES[s])
            ax.fill_between(d.rho, d.q025, d.q975, color=col, alpha=0.18, lw=0)
            t = TH[(TH["sample"] == s) & (TH.cond == "none")].iloc[0]
            ax.scatter([0.3], [t.auc_obs if sig == "margin" else t.len_auc_obs], color=col, marker="x", s=28,
                       zorder=3)
        ax.axhline(0.5, color=GREY, lw=0.7, ls=":")
        ax.set_xlabel("share of swapped pairs ρ")
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, lw=0.4, color="#dddddd")
        ax.set_axisbelow(True)
    axs[0].set_ylabel("AUC of the raw signal for the swap")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), fontsize=7.5)
    fig.tight_layout()
    save(fig, "figS1")


if __name__ == "__main__":
    fig1()
    figS1()
