# Analysis plan: likelihood margin and swapped preference labels

Written 2026-11-27, before any analysis in `errdet/pref/` was run. Its SHA-256 hash is recorded in
`ANALYSIS_PLAN.md.sha256` at the moment of writing. After that the file is not edited; changes go to an addendum.

## 0. Status of the evidence

- **Already reported.** The earlier combined manuscript (`errdet/original/`) and NS-DOF (Table 5, Section 7.2,
  `nsdof/audit` blocks D) already report:
  - margin AUC per source and length condition;
  - the scorer comparison;
  - the length-only AUC;
  - the AUC of the symmetric DPO weights.

  Those numbers are exploratory. Here they are only recomputed (section A).
- **New in this plan.** Sections B–F are new. Their main tests are stated before running (H1–H4).
- **Excluded.** The DPO run (`dpo_out/`) and the abstention pilot (judge panel, `data/judgments/`) are left out of
  this paper, for two reasons:
  - the DPO run keeps no per-pair outputs, so no paired analysis is possible; its 2 seeds × 400 pairs rule out only
    large effects;
  - the abstention pilot concerns a different signal (judge votes) and is already documented as a retraction.

## 1. Inputs (read only)

- **Main samples.** `nsdof/release/github/preference_scores/*.jsonl` (public with NS-DOF), scorer
  Qwen2.5-1.5B-Instruct:
  - orca_big, 11,752 scored pairs;
  - uf_gap4big, 9,150;
  - uf_gap2big, 14,163;
  - hh_big, 14,980;
  - shp, 15,000.
- **Scorer samples.** orca_487 and uf_gap4_2000, each scored with Qwen2.5-1.5B, Qwen2.5-0.5B and SmolLM2-1.7B
  (`ns_logprob.jsonl`, `__qwen05`, `__smol17`; `ns_logprob_ultrafeedback_gap4*.jsonl`).
- **UltraFeedback gap > 0 sample.** `nsdof/data/ns_logprob_ultrafeedback.jsonl`, 1,916 scored pairs. It has no
  per-pair gap.
- **Pair metadata.** `preference_pair_ids.csv`: rating gap `score_gap` (UltraFeedback) and vote ratio `score_ratio`
  (SHP), joined on (sample, pair_id).
- **Stored reports to check against.** `nsdof/release/github/results/preference/rep_*.json` and
  `nsdof/data/ns_logprob_report*.json`.

## 2. Notation and definitions

- **Preference pair.** A pair (x, y⁺, y⁻) where response y⁺ to prompt x is labelled better than y⁻.
- **Mean token log-likelihood.** For a response y with n(y) tokens:
  s(y) = (1/n(y)) Σ_t ln p_θ(y_t | x, y_<t).
- **Margins.**
  - Clean margin: m₀ = s(y⁺) − s(y⁻), taken in the original label orientation.
  - Observed margin: m = (1 − 2z) m₀, where z = 1 if the pair was swapped.
  - Length difference: d₀ = ℓ(y⁺) − ℓ(y⁻) in characters; observed d = (1 − 2z) d₀.
- **Swap model.** z ~ Bernoulli(ρ), independent of the pair. In the main samples this holds by construction: exactly
  30 % of drawn pairs were swapped at random. On SHP the presentation order was randomized with ρ = 0.5, and the
  target is that randomization.
- **Detection AUC.** AUC of −m against z, computed raw and rank-based.
- **Agreement and its pairwise version.**
  - Agreement: q = P(m₀ > 0).
  - Pairwise agreement: A = P(M₁ + M₂ > 0) + ½ P(M₁ + M₂ = 0), with M₁, M₂ i.i.d. copies of m₀.
  - Its estimate Â is the U-statistic over all unordered pairs i ≠ j of the sample. It does not use z.

## 3. Propositions (proved in the manuscript)

- **P1 (symmetric scores).** Let g(x, y₁, y₂) = g(x, y₂, y₁). Then g has the same distribution for z = 0 and z = 1,
  so its population AUC for z is 1/2, for every ρ.
- **P2 (margin AUC).**
  - The population AUC of −m for z equals A, whatever ρ ∈ (0, 1).
  - Bounds: q² ≤ A ≤ 1 − (1 − q)².
  - If m₀ ~ N(μ, σ²), then A = Φ(√2 μ/σ).
  - The same holds for d₀, so the raw length AUC is the pairwise agreement of length with the label.

## 4. Analyses

### A. Recomputation (check)

**What.**
- Margin AUC for every sample × condition:
  - none = all scored pairs;
  - filter = |ℓ⁺ − ℓ⁻| / max(ℓ⁺, ℓ⁻, 1) ≤ 0.25;
  - covariate = all pairs with features (d, |d|) added.
- Computed with the NS-DOF detector: standardize, L2 logistic regression C = 1, out-of-fold over stratified 5-fold,
  fold seed 0.
- Also the raw length AUC.

**Pass rule.** |difference| ≤ 1e-6 against the stored reports for the same sample and condition.

**Also reported.**
- The raw rank AUC of −m. It is the primary measure in B–F because it needs no fitting.
- Its largest difference from the logistic-regression AUC.

### B. Theory check

For each main sample (none and filter conditions), report:
1. the observed AUC;
2. Â and q, and the bounds of P2;
3. a corruption-rate sweep, which needs no new scoring because a swap only flips the sign of m and d:
   - re-draw z for ρ ∈ {0.05, 0.10, 0.20, 0.30, 0.40, 0.50}, R = 200 draws each, seed 1337;
   - report the mean and the 2.5 / 97.5 % quantiles of the AUC;
4. the same quantities for d₀ (length).

**H3.** Over ρ, the mean AUC varies by less than 0.005 in every sample.

**H4.** The observed AUC lies inside the central 95 % range of the ρ = 0.30 re-draws in every sample. This is a
check of the swap model.

### C. Label strength within one source (main new test)

**Bins.** On uf_gap2big and uf_gap4big, the rating gap is binned as {2}, {2.5, 3}, {3.5, 4}, {4.5, 5}, {5.5, 6} and
{≥ 6.5} (bins with fewer than 300 pairs are merged upward).

**Per bin, conditions none and filter.**
- Observed AUC with a 95 % bootstrap interval (pairs resampled, B = 3000, seed 1337).
- Â, q and the raw length AUC.

**Trend.** Kendall τ between bin rank and Â.

**H1 (primary).** On uf_gap2big, condition none: Â(gap ≥ 5.5) − Â(gap = 2) > 0, with the 95 % bootstrap interval
above zero.

**Secondary.**
- The same contrast under the filter condition.
- On uf_gap4big: Â(gap ≥ 6.5) − Â(gap = 4).
- SHP by vote ratio bins (< 1.5, 1.5–3, 3–5, ≥ 5): Â and the observed AUC of the direction task.
- The whole-sample values for orca, HH-RLHF and UltraFeedback gap > 0, to place the sources on the same scale.

### D. Value beyond length

**Comparison.** On every main sample (all pairs), logistic regression OOF on (m, d, |d|) against (d, |d|).

**Bootstrap.** Paired, B = 3000, seed 1337: the AUC gain, its interval and p.

**Also reported.** The margin AUC under the filter condition (from A).

### E. Scorers

**Samples.** orca_487 and uf_gap4_2000, pairs scored by all three models (intersection of ids).

**Per sample and condition (none, filter).**
- Raw margin AUC and Â for each scorer.
- Paired bootstrap of the three pairwise differences: B = 3000, seed 1337.

**Comparison.** The spread over scorers is compared with the label-strength effect of section C. This comparison is
descriptive; no test is planned for it.

### F. Symmetric scores

**Samples.** Every main sample, condition none.

**Scores.**
- |m|;
- T + F, where T = s(presented chosen) and F = s(presented rejected);
- the mean token entropy of the two responses;
- |d|.

**DPO weights.** On the first 2,000 scored uf_gap4big pairs (the DPO training set), also two weights:
- the rank-mapped |m|;
- the rank map of z(|m|) − z(entropy).

**Reported.** AUC for z with a bootstrap interval.

**H2.** Every interval of a symmetric score contains 0.5, after BH correction of the corresponding two-sided
bootstrap p-values.

## 5. Multiplicity

- **Corrected family.** Benjamini–Hochberg at q = 0.05 over all bootstrap contrasts of sections C, D and E, and
  separately over the H2 family of F.
- **Not corrected.** H1 is the single primary test and is reported uncorrected.

## 6. Reporting

- **Rounding.** Every number in the manuscript is resolved from the result CSVs by a build script. AUC values are
  given to three decimals.
- **Labels.** Analyses not listed here are marked "additional analysis" in the manuscript and EXPLORATORY in
  internal notes.
