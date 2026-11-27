# Release notes

## 1.0.0 (2026-11-27)

This is the first public version, released together with the manuscript.

### Contents

- Analysis code (`code/`).
- Per-pair scores and pair identifiers (`data/preference_scores/`, `extra/`).
- Stored reports of the earlier study (`reference/`).
- The analysis plan with its SHA-256 hash (`plan/`).
- All result tables (`results/`).
- Figs. 1 and S1 (`figures/`).

### Reproduction check

The repository was copied to an empty folder, and the result CSV files and figures were deleted. The code was then run
from the copy:

```bash
python code/analyze_pref.py && python code/tables.py && python code/figures.py
```

| Check | Result |
|---|---|
| `results/*.csv` (9 files) | byte-identical to the files in this repository (SHA-256 equal) |
| Tables 1–4, S1–S4 from `code/tables.py` | identical to the tables in the manuscript and supplement |
| Recomputation of the earlier detector (`check_A.csv`) | 73 values compared with the stored reports; largest difference 2.2·10⁻¹⁶ |
| `pytest tests` | 6 passed |
| `ruff check .` | no findings |

Run time of `analyze_pref.py`: about 110 s on one CPU thread (Python 3.12.6, Windows 11).

### Results against the plan

| Hypothesis | Result |
|---|---|
| H1 (primary) | confirmed |
| H2 | confirmed |
| H3 | confirmed |
| H4 | held in 9 of 10 cases; the exception is orca_dpo_pairs under the length filter |

Details are in the manuscript, Section 6.

### Known limitations

- The figures use Times New Roman when it is installed and DejaVu Serif otherwise. The image files can therefore
  differ slightly between machines, although the numbers behind them do not.
