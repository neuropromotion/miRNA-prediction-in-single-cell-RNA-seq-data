
## Feature Selection

Feature selection is performed independently for each miRNA target and separately for two training modalities:

* **bulk** — bulk RNA-seq training split;
* **K1+K2** — single-cell training data: individual cells (K1) combined with two-cell pseudobulk profiles (K2) from the `sc_pb` training split.

Candidate strategies were first benchmarked on a pilot subset of **50 randomly selected miRNAs** (seed 42, `data/frozen/selected_targets.txt`); the winning strategy (**ElasticNet**) was then applied to all **327 miRNAs**, followed by a bulk-specific trimming step.

### Pipeline Architecture

Every strategy follows a **two-step architecture**, fitted on training data only (`spearman_screen.py`, `second_stage.py`, constants in `constants.py`):

1. **Step 1: Filtering (adaptive Spearman screen).** For each target and modality, |ρ| (absolute Spearman correlation) is computed between the target and every gene.
   * keep genes with |ρ| ≥ 0.2;
   * if fewer than 100 genes pass, lower the threshold to |ρ| ≥ 0.1;
   * if still fewer than 100, keep the top 100 genes by |ρ|;
   * cap the pool at the top 3000 genes by |ρ|.
2. **Step 2: Selection.** The filtered pool is processed by one of the competing methods:
   * **Spearman (baseline):** top 800 genes by |ρ|.
   * **Lasso / ElasticNet:** the pool is first restricted to the top 1500 genes by |ρ|; features are standardized; `LassoCV` / `ElasticNetCV` (3-fold CV, 30 alphas, `l1_ratio` ∈ {0.2, 0.5, 0.7, 0.9, 0.95, 1.0} for ElasticNet, max 8000 randomly subsampled training samples). **All genes with non-zero coefficients** are kept, capped at 800 (by |coef|). If no coefficient is non-zero, fall back to the top 20–50 genes by |ρ|.
   * **Shallow XGBoost importance** (80 trees, depth 4, lr 0.1, subsample / colsample 0.8) and **Mutual Information** (`mutual_info_regression`): scored on the whole filtered pool; keep genes with score ≥ 1% of the maximum score, min 30 and max 800 genes.
   * **Pairwise unions** of linear and non-linear selectors (Lasso ∪ XGB, Lasso ∪ MI, ElasticNet ∪ XGB, ElasticNet ∪ MI): union of the two final per-target sets, no cap (`train_eval_comparison.py`).

**Combining modalities.** Selection runs separately on bulk and on K1+K2 data; the two gene lists are then merged with priority for single-cell features: all K1+K2 genes first, then bulk genes not already present.

* In the **pilot benchmark** (`run_feature_screen.py`, `feature_union.py`) the merged set is truncated to **800 genes**.
* In the **full run** (`final_run/`, `final_run/feature_union.py`) the merged set is **not capped**.

---

### Benchmarking Strategy

Each candidate feature set is evaluated with a downstream **XGBoost regressor with default hyperparameters** (`train_eval_baseline.py`, `train_eval_comparison.py`):

* trained on bulk train → evaluated on bulk val;
* trained on K1+K2 train → evaluated on K1+K2 val.

Predictions are clipped at 0; metric is validation R² (mean / median across targets, number of targets with R² > 0.4, mean number of features).

### Benchmarking Results

Results on the 50-miRNA pilot are in `tables/summary.csv`:

| Config | mean bulk R² | mean K1+K2 R² | median K1+K2 R² | R² > 0.4 bulk / K1+K2 | mean n features |
|---|---|---|---|---|---|
| ElasticNet | 0.750 | 0.049 | 0.030 | 48 / 12 | 656 |
| Lasso | 0.751 | 0.048 | 0.019 | 48 / 12 | 528 |
| XGB | 0.752 | 0.041 | −0.007 | 48 / 13 | 462 |
| MI | 0.743 | 0.052 | 0.011 | 47 / 12 | 800 |
| Spearman | 0.742 | 0.031 | −0.019 | 48 / 12 | 800 |
| ElasticNet ∪ XGB | 0.754 | 0.033 | 0.005 | 48 / 13 | 1018 |
| ElasticNet ∪ MI | 0.752 | 0.045 | −0.006 | 48 / 12 | 1315 |
| Lasso ∪ XGB | 0.754 | 0.036 | −0.005 | 48 / 12 | 910 |
| Lasso ∪ MI | 0.752 | 0.040 | −0.004 | 48 / 13 | 1229 |
| ElasticNet + bulk trim | 0.747 | 0.084 | 0.043 | 48 / 13 | 307 |

#### Key Findings:

* Bulk validation R² is almost identical across all strategies (0.742–0.754); the methods differ mainly on single-cell (K1+K2) data.
* **ElasticNet was selected as the winner**: practically the same bulk R² as Lasso (0.750 vs 0.751) and the highest median K1+K2 R² among all benchmarked strategies (0.030 vs 0.019 for Lasso and ≤ 0.011 for the others).
* Pairwise unions increase the feature space (910–1315 genes) without improving K1+K2 performance.
* ElasticNet keeps more genes than Lasso, including more single-cell genes (median per target: 96 vs 52 for K1+K2, 588 vs 468 for bulk; `figures/lasso_en_comparison.png`).

---

### Full run: ElasticNet on all 327 miRNAs (`final_run/`)

`final_run/run_full.py` applies the adaptive Spearman screen + ElasticNet (same parameters as above) to both modalities for all 327 targets and merges them without a cap (`results/bulk_features.json`, `results/sc_features.json`).

Bulk-derived features dominate the merged sets: per target, mean **543 bulk genes** (range 75–800) vs **104 K1+K2 genes** (range 1–342), with a mean overlap of only ~4 genes; merged set mean **644 genes** (range 100–1063).

### Bulk-only trimming (`bulk_features_trim/` pilot, `final_run/bulk_trim/` full run)

To reduce the dominance of bulk-derived features without repeating the feature selection, a bulk-only trimming step is applied per target:

1. Split the selected genes into the **single-cell pool** (all K1+K2 genes, kept intact) and the **bulk-only set** (bulk genes not in the single-cell pool).
2. Rank bulk-only genes by importance of a **shallow XGBoost** (same parameters as above) trained on bulk train.
3. **Baseline** = untrimmed merged set, evaluated with default XGBoost on bulk val and K1+K2 val (same protocol as the benchmark).
4. Test K ∈ **{50, 100, 150, 200}** in increasing order (only K ≤ number of bulk-only genes); candidate set = single-cell pool + top-K bulk-only genes. Pick the **smallest K** that satisfies both:
   * bulk val R² drop vs baseline is **≤ 10 % relative AND ≤ 0.02 absolute** (if baseline bulk R² ≤ 0, only the absolute criterion);
   * K1+K2 val R² is **not lower** than baseline.
5. If no K satisfies both criteria, keep the **full bulk-only set**.
6. Skip trimming (keep the full set) for targets with **< 50 bulk-only genes** or **baseline bulk val R² < 0.4**.

Note: unlike Steps 1–2, the choice of K uses the **validation** splits (bulk val, K1+K2 val). Held-out test data are not used at any stage of feature selection.

**Pilot (50 miRNAs, `tables/summary.csv`):** ElasticNet + bulk trim gave mean bulk val R² 0.747 (vs 0.750 for ElasticNet), mean K1+K2 val R² 0.084 (vs 0.049), ~307 features (vs ~656), with 13/50 K1+K2 targets above R² = 0.4 (vs 12). Bulk performance stayed stable while single-cell performance improved and the feature space shrank ~2×.

**Full run (327 miRNAs):** bulk-only genes were trimmed for 243 targets (K = 50: 148, K = 100: 57, K = 150: 19, K = 200: 19); the remaining 84 targets kept the full bulk-only set (baseline bulk R² < 0.4 or no K satisfied both criteria). The final per-target sets (`final_run/results/selected_features.json`, identical to `data/frozen/selected_features.json` used for model training) contain on average **282 genes** (median 214, range 51–1063), vs 644 before trimming.

#### Performance Visualization

The cross-target validation performance across the benchmarked configuration options is illustrated below:

##### 1. Bulk Validation Performance (`r2_by_target_bulk.png`)
![Bulk R2 Performance](figures/r2_by_target_bulk.png)
*Distribution of validation $R^2$ across the 50 pilot miRNAs on bulk validation data.*

##### 2. Single-Cell (K1+K2) Validation Performance (`r2_by_target_sc.png`)
![Single-Cell R2 Performance](figures/r2_by_target_sc.png)
*Validation $R^2$ on K1+K2 single-cell validation data, the main criterion for selecting ElasticNet for scaling.*

##### 3. Number of selected features: Lasso vs ElasticNet (`lasso_en_comparison.png`)
![Lasso vs ElasticNet feature counts](figures/lasso_en_comparison.png)
*Per-target number of selected features (left: bulk, right: K1+K2) on the 50-miRNA pilot.*