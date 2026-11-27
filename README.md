# What the likelihood margin detects when preference labels are swapped

Code, data, analysis plan and result tables for the article

> Nozir Tukhtamurodov. *What the likelihood margin detects when preference labels are swapped: an exact
> characterization and a test of label strength.* Manuscript in preparation.

The article proves a result about random swaps of the two responses in a preference pair. Under such swaps, the AUC of
the likelihood margin for the swap equals the pairwise agreement of the clean margins: the probability that the clean
margins of two independent pairs sum to a positive number. This value does not depend on the share of swapped pairs,
and any score symmetric in the two responses has AUC 1/2.

The article tests this on stored per-pair scores of five sources: orca_dpo_pairs, UltraFeedback (two samples),
HH-RLHF and SHP. No language model is run here and everything runs on a CPU. A swap only reverses the signs of the
margin and of the length difference, so new swaps are simulated from the stored numbers.

## What is here

| Path | Contents |
|---|---|
| `code/analyze_pref.py` | every result file, by plan section:<br>• A, recomputation check;<br>• B, theory check and swap-share sweep;<br>• C, label-strength bins;<br>• D, value beyond length;<br>• E, scorers;<br>• F, symmetric scores |
| `code/tables.py` | Tables 1–4 and S1–S4, written to `results/tables/` exactly as printed in the article |
| `code/figures.py`, `code/style.py` | Fig. 1 (agreement by label strength) and Fig. S1 (AUC against swap share) |
| `data/preference_scores/` | per-pair scores (numbers only, no text) from Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct and SmolLM2-1.7B-Instruct, plus `preference_pair_ids.csv`, which identifies every pair by Hugging Face dataset revision and row index. First released with the code of the earlier study (see below). |
| `extra/` | scores of the smaller UltraFeedback sample with any positive rating gap |
| `reference/` | stored detector reports of the earlier study, used for the recomputation check (Table S1) |
| `results/` | all result tables (CSV), the run log and the run environment |
| `figures/` | Fig. 1 and Fig. S1 (PNG and PDF) |
| `plan/` | the analysis plan with the SHA-256 hash recorded before the first analysis run |
| `tests/` | checks that run on the published result files |
| `CODE_MAP.md` | which function and which file give each table, figure and number |

## Quick start

```bash
pip install -r requirements.txt
python code/analyze_pref.py    # results/*.csv, about 2 min on one CPU thread
python code/tables.py          # results/tables/*.md
python code/figures.py         # figures/
python -m pytest tests
```

`analyze_pref.py` sets `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1` itself. With the versions in
`requirements.txt` the CSV files are reproduced byte for byte (`RELEASE_NOTES.md`).

## Data sources

| Data | Source | Terms |
|---|---|---|
| orca_dpo_pairs | Hugging Face `Intel/orca_dpo_pairs` | see the dataset card |
| UltraFeedback (binarized) | Hugging Face `HuggingFaceH4/ultrafeedback_binarized` | see the dataset card |
| HH-RLHF | Hugging Face `Anthropic/hh-rlhf` | see the dataset card |
| SHP | Hugging Face `stanfordnlp/SHP` | see the dataset card |

No text from these datasets is redistributed here. The pinned revisions and row indices are in
`data/preference_scores/preference_pair_ids.csv`.

The scores were computed for an earlier study, which describes the sampling and scoring code. Its code is at
https://github.com/NozirTukhtamurodov/NetrosophicNN-V1 and its archive at
[10.5281/zenodo.23726966](https://doi.org/10.5281/zenodo.23726966).

## Licence and citation

Code is under MIT (`LICENSE`). Scores, results and figures are under CC BY 4.0. Please cite the article;
`CITATION.cff` gives the metadata.
