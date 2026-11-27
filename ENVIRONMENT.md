# Environment

The results in `results/` were produced with:

| Component | Version |
|---|---|
| Python | 3.12.6 |
| numpy | 2.5.2 |
| pandas | 3.0.5 |
| scikit-learn | 1.9.0 |
| scipy | 1.18.1 |
| matplotlib | 3.11.1 |
| OS | Windows 11 (10.0.22631) |

- **Threads.** `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1`. `analyze_pref.py` sets them before
  importing numpy.
- **Run time.** `analyze_pref.py` takes about 110 s on one CPU thread.
- **No GPU** is needed, and no language model is loaded.
- **Randomness.**
  - The swap-share sweep uses one generator, `numpy.random.default_rng(1337)`, in a fixed loop order.
  - Each bootstrap starts its own generator with seed 1337.
  - Cross-validation folds use `random_state = 0`.
