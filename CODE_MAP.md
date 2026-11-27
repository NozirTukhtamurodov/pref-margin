# Code map

`code/analyze_pref.py` writes every result file from `data/preference_scores/`, `extra/` and `reference/`.
`code/tables.py` builds the tables from these files. No number is typed by hand.

## Tables

| Article | Function in `code/tables.py` | Source |
|---|---|---|
| Table 1, theory check: q, Â, AUC, bounds, length | `t1` | `results/theory.csv` |
| Table 2, label strength within one source | `t2` | `results/bins.csv` |
| Table 3, value beyond length | `t3` | `results/beyond_length.csv`, `results/theory.csv` |
| Table 4, scorers | `t4` | `results/scorers.csv` |
| Table S1, recomputation check | `s1` | `results/check_A.csv` |
| Table S2, swap-share sweep | `s2` | `results/sweep.csv` |
| Table S3, all contrasts with BH q | `s3` | `results/contrasts.csv` |
| Table S4, symmetric scores | `s4` | `results/symmetric.csv` |

## Figures

| Article | Script | Source |
|---|---|---|
| Fig. 1, Â by rating gap and vote ratio | `code/figures.py`, `fig1` | `results/bins.csv` |
| Fig. S1, AUC against swap share | `code/figures.py`, `figS1` | `results/sweep.csv`, `results/theory.csv` |

## Result files and plan sections

| File | Plan section | One row per |
|---|---|---|
| `check_A.csv` | A | sample × scorer × length condition × quantity |
| `theory.csv` | B | sample × condition |
| `sweep.csv` | B (H3, H4) | sample × condition × signal × swap share ρ |
| `bins.csv`, `kendall.csv` | C (H1) | sample × condition × bin |
| `beyond_length.csv` | D | sample |
| `scorers.csv` | E | sample × scorer × condition |
| `contrasts.csv` | C, D, E | contrast. `H1` is the primary contrast; the rest carry BH q. |
| `symmetric.csv` | F (H2) | sample × symmetric score |

## Sample names used in the files

| Name | Sample |
|---|---|
| `orca` | orca_dpo_pairs, 12,000 drawn |
| `uf_gap4` | UltraFeedback with rating gap ≥ 4, 10,000 drawn |
| `uf_gap2` | UltraFeedback with rating gap ≥ 2, 15,000 drawn |
| `uf_gap0` | UltraFeedback with any positive gap, 2,000 drawn |
| `hh` | HH-RLHF, 15,000 drawn |
| `shp` | SHP, 15,000 drawn |
| `orca_487` | orca_dpo_pairs, 487 drawn |
| `uf_gap4_2000` | UltraFeedback with rating gap ≥ 4, 2,000 drawn |

The last two are the samples scored by all three scorer models.

## Settings

These are fixed in `analyze_pref.py`:
- bootstrap: B = 3000, seed 1337;
- swap-share sweep: 200 draws per ρ, seed 1337;
- length filter: |ℓ⁺ − ℓ⁻| / max(ℓ⁺, ℓ⁻) ≤ 0.25;
- logistic regression: standardized, L2, C = 1, stratified 5-fold, fold seed 0.
