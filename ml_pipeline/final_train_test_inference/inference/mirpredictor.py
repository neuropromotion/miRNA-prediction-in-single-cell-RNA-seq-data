from __future__ import annotations

import contextlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from constants import (
        K1_REF_PATH,
        CONFIG_PATH,
        ROBUSTNESS_CONFIG_PATH,
        resolve_gene_mapping_path,
        resolve_robustness_config_path,
        parse_prediction_config,
    )
    from stack_predictor import StackPredictor
except ImportError:  # pragma: no cover
    _inf = Path(__file__).resolve().parent
    if str(_inf) not in sys.path:
        sys.path.insert(0, str(_inf))
    from constants import (
        K1_REF_PATH,
        CONFIG_PATH,
        ROBUSTNESS_CONFIG_PATH,
        resolve_gene_mapping_path,
        resolve_robustness_config_path,
        parse_prediction_config,
    )
    from stack_predictor import StackPredictor

ALLOWED_PSEUDOBULK_K = frozenset({2, 3, 4, 5, 10})
DEFAULT_KNN_REF_PATH = str(K1_REF_PATH)

_CELLTYPE_CANDIDATES = ("CellType", "celltype", "cell_type", "Celltype", 'clusters')
_CLUSTER_FALLBACK = ("clusters", "cluster", "leiden", "louvain")
# Neighbours are searched within one sample, so the uncorrected PCA is the default.
_PCA_CANDIDATES = ("X_pca",)
# Clusters must be comparable across samples: auto-clustering prefers an integrated space.
_INTEGRATED_CANDIDATES = ("X_pca_harmony", "X_harmony", "X_scVI", "X_scanorama", "X_pca")
AUTO_CLUSTER_KEY = "mirpred_leiden"
AUTO_CLUSTER_RESOLUTION = 0.2
_GROUP_SEP = "\x1f"
_LOW_PANEL_COVERAGE = 0.5

try:
    from tqdm.auto import tqdm
except ModuleNotFoundError:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        if iterable is None:
            class _Dummy:
                def update(self, n=1):
                    pass

                def close(self):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

            return _Dummy()
        return iterable


@contextlib.contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


def _auto_orient_cells_by_genes(df, gene_prefix=("ENSG",)):
    cols_ok = any(str(c).startswith(gene_prefix) for c in df.columns[:50])
    rows_ok = any(str(r).startswith(gene_prefix) for r in df.index[:50])
    if cols_ok and not rows_ok:
        return df
    if rows_ok and not cols_ok:
        return df.T
    return df


def _knn_impute_zeros_cpu(X_df, zero_mask, neighbor_indices, donor_df):
    X = X_df.values.astype(np.float32).copy()
    mask = zero_mask.values
    donor = donor_df.values.astype(np.float32)
    _, n_features = X.shape
    for j in range(n_features):
        missing_idx = np.where(mask[:, j])[0]
        if len(missing_idx) == 0:
            continue
        neigh_vals = donor[neighbor_indices[missing_idx], j]
        neigh_vals = np.where(neigh_vals == 0, np.nan, neigh_vals)
        counts = np.sum(np.isfinite(neigh_vals), axis=1)
        sums = np.nansum(neigh_vals, axis=1)
        imputed = np.zeros(len(missing_idx), dtype=np.float32)
        np.divide(sums, counts, out=imputed, where=counts > 0)
        X[missing_idx, j] = imputed
    return pd.DataFrame(X, index=X_df.index, columns=X_df.columns)


def _run_knn_imputer(X_ref, X_query, n_neighbors=5):
    try:
        from sklearn.neighbors import NearestNeighbors
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scikit-learn is required for KNN imputation (NearestNeighbors)."
        ) from exc

    common = sorted(set(X_ref.columns) & set(X_query.columns))
    Xr = X_ref[common].copy()
    Xq = X_query[common].copy()
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", n_jobs=-1)
    nn.fit(Xr.values.astype(np.float32))
    _, ind_ref = nn.kneighbors(Xr.values.astype(np.float32))
    _, ind_q = nn.kneighbors(Xq.values.astype(np.float32))
    Xr_filled = _knn_impute_zeros_cpu(Xr, Xr == 0, ind_ref, Xr)
    Xq_filled = _knn_impute_zeros_cpu(Xq, Xq == 0, ind_q, Xr_filled)
    return Xr_filled, Xq_filled


def align_and_knn_impute(X_query, required_cols, X_ref_knn, n_neighbors=5):
    out = X_query.copy()
    missing = [c for c in required_cols if c not in out.columns]
    if missing:
        miss_df = pd.DataFrame(0.0, index=out.index, columns=missing, dtype=np.float32)
        out = pd.concat([out, miss_df], axis=1)
    Xq = out[list(required_cols)].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    Xref = X_ref_knn.copy()
    missing_ref = [c for c in required_cols if c not in Xref.columns]
    if missing_ref:
        miss_df = pd.DataFrame(0.0, index=Xref.index, columns=missing_ref, dtype=np.float32)
        Xref = pd.concat([Xref, miss_df], axis=1)
    Xref = Xref[list(required_cols)].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    _, Xq_imp = _run_knn_imputer(Xref, Xq, n_neighbors=n_neighbors)
    return Xq_imp


def _looks_like_integer_counts(matrix, *, max_check: int = 50_000) -> bool:
    """True if matrix looks like non-negative integer raw counts."""
    try:
        import scipy.sparse as sp
    except ImportError:  # pragma: no cover
        sp = None

    if sp is not None and sp.issparse(matrix):
        data = np.asarray(matrix.data, dtype=np.float64)
        if data.size == 0:
            # All zeros still count as integer counts.
            return True
        if data.size > max_check:
            rng = np.random.default_rng(0)
            data = data[rng.choice(data.size, size=max_check, replace=False)]
    else:
        arr = np.asarray(matrix)
        if arr.size == 0:
            return True
        flat = arr.ravel()
        if flat.size > max_check:
            rng = np.random.default_rng(0)
            flat = flat[rng.choice(flat.size, size=max_check, replace=False)]
        data = flat.astype(np.float64, copy=False)

    if np.any(~np.isfinite(data)) or np.any(data < -1e-8):
        return False
    return bool(np.allclose(data, np.round(data), atol=1e-6))


def _to_dense_float_df(matrix, index, columns) -> pd.DataFrame:
    try:
        import scipy.sparse as sp
    except ImportError:  # pragma: no cover
        sp = None
    if sp is not None and sp.issparse(matrix):
        matrix = matrix.toarray()
    return pd.DataFrame(np.asarray(matrix, dtype=np.float64), index=index, columns=columns)


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH q-values; NaN p-values stay NaN and do not count towards the family size."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    q = pv[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = np.minimum(q, 1.0)
    out[ok] = adjusted
    return out


def _log2cpm1_to_cpm(values: np.ndarray) -> np.ndarray:
    return np.clip(np.exp2(values) - 1.0, 0.0, None)


def _log2fc_from_cpm(mean_cpm_a: float, mean_cpm_b: float) -> float:
    """log2 fold change of mean linear CPM, with the same +1 pseudocount as log2(CPM+1)."""
    return float(np.log2((mean_cpm_a + 1.0) / (mean_cpm_b + 1.0)))


def _auroc(x_a: np.ndarray, x_b: np.ndarray) -> float:
    """P(value in a > value in b), ties counted as 1/2."""
    from scipy import stats

    u, _ = stats.mannwhitneyu(x_a, x_b, alternative="two-sided")
    return float(u) / (len(x_a) * len(x_b))


# ---------------------------------------------------------------------------
# limma (lmFit + eBayes) for pseudobulk differential expression
# ---------------------------------------------------------------------------


def _trigamma_inverse(x: float) -> float:
    """Solve trigamma(y) = x for y (Newton iteration, as limma::trigammaInverse)."""
    from scipy.special import polygamma

    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = float(polygamma(1, y))
        dif = tri * (1.0 - tri / x) / float(polygamma(2, y))
        y += dif
        if -dif / y < 1e-8:
            break
    return y


def _fit_f_dist(s2: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """Prior (s0², d0) of the sample variances, as limma::squeezeVar chooses it:
    fitFDist when all positive residual df are equal, else fitFDistUnequalDF1."""
    s2 = np.where(df > 0, s2, 0.0)
    dfp = df[df > 0]
    if len(s2) < 3 or len(dfp) == 0:
        return float("nan"), 0.0
    if np.min(dfp) == np.max(dfp):
        return _fit_f_dist_equal_df(s2, df)
    return _fit_f_dist_unequal_df(s2, df)


def _fit_f_dist_unequal_df(s2: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """limma::fitFDistUnequalDF1 (non-robust, no covariate)."""
    from scipy.optimize import minimize_scalar
    from scipy.special import digamma, gammaln, polygamma

    x = np.where(np.isfinite(s2), s2, 0.0)
    w_prior = (np.isfinite(s2) & (df >= 0.01)).astype(float)
    d1 = np.where(df >= 0.01, df, 1.0) / 2
    informative = (x > 0) & (w_prior > 0)
    if informative.sum() < 2:
        return float("nan"), float("nan")
    xpos = np.maximum(x, 1e-12 * np.median(x[informative]))

    def logmdigamma(v):
        return np.log(v) - digamma(v)

    e = np.log(xpos) + logmdigamma(d1)
    w = w_prior / polygamma(1, d1)
    emean = float(np.sum(w * e) / np.sum(w))
    d1x = d1 * xpos

    def minus_twice_loglik(par: float) -> float:
        d2 = par / (1 - par)
        d2s20 = d2 * np.exp(emean - logmdigamma(d2))
        ll = (
            -(d1 + d2) * np.log1p(d1x / d2s20) - d1 * np.log(d2s20)
            + gammaln(d1 + d2) - gammaln(d2)
        )
        return float(-2 * np.sum(w_prior * ll))

    res = minimize_scalar(minus_twice_loglik, bounds=(0.5, 0.9998), method="bounded",
                          options={"xatol": 1e-10})
    d2 = res.x / (1 - res.x)
    return float(np.exp(emean - logmdigamma(d2))), float(2 * d2)


def _fit_f_dist_equal_df(s2: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """limma::fitFDist (no covariate)."""
    from scipy.special import digamma, polygamma

    ok = np.isfinite(s2) & np.isfinite(df) & (df > 1e-15) & (s2 > -1e-15)
    x = np.maximum(s2[ok], 0.0)
    d = df[ok]
    if len(x) == 0:
        return float("nan"), 0.0
    m = float(np.median(x))
    if m == 0:
        m = 1.0
    x = np.maximum(x, 1e-5 * m)
    z = np.log(x)
    e = z - digamma(d / 2) + np.log(d / 2)
    emean = float(np.mean(e))
    if len(x) < 2:
        return float(np.exp(emean)), 0.0
    evar = float(np.sum((e - emean) ** 2) / (len(x) - 1) - np.mean(polygamma(1, d / 2)))
    if evar > 0:
        d0 = 2.0 * _trigamma_inverse(evar)
        s0 = float(np.exp(emean + digamma(d0 / 2) - np.log(d0 / 2)))
    else:
        d0 = float("inf")
        s0 = float(np.exp(emean))
    return s0, d0


class _LimmaFit:
    """Per-miRNA least squares with missing values + empirical Bayes variances.

    ``Y`` is features × observations (NaN = missing for that feature), ``X`` the
    observations × coefficients design. Features are fitted one by one on their
    observed rows, like ``limma::lmFit`` with NAs.
    """

    def __init__(self, Y: np.ndarray, X: np.ndarray):
        n_feat = Y.shape[0]
        p = X.shape[1]
        self.observed = np.isfinite(Y)
        self.beta = np.full((n_feat, p), np.nan)
        self.cov = np.full((n_feat, p, p), np.nan)
        self.proj = np.zeros((n_feat, p, p))
        self.s2 = np.full(n_feat, np.nan)
        self.df = np.zeros(n_feat)
        for j in range(n_feat):
            m = self.observed[j]
            Xm, y = X[m], Y[j, m]
            if len(y) == 0:
                continue
            pinv = np.linalg.pinv(Xm)
            rank = int(np.linalg.matrix_rank(Xm))
            self.beta[j] = pinv @ y
            self.cov[j] = pinv @ pinv.T
            self.proj[j] = pinv @ Xm
            self.df[j] = len(y) - rank
            if self.df[j] > 0:
                resid = y - Xm @ self.beta[j]
                self.s2[j] = float(resid @ resid) / self.df[j]
        s0, d0 = _fit_f_dist(self.s2, self.df)
        if not np.isfinite(s0) or not d0 > 0:
            s0, d0 = float("nan"), 0.0
        self.s2_prior, self.df_prior = s0, d0
        if d0 == 0:
            self.s2_post = self.s2.copy()
        elif np.isinf(d0):
            self.s2_post = np.where(self.df > 0, s0, np.nan)
        else:
            self.s2_post = np.where(self.df > 0, (d0 * s0 + self.df * self.s2) / (d0 + self.df), np.nan)
        df_pooled = float(self.df.sum())
        self.df_total = np.minimum(self.df + d0, df_pooled)

    def contrast(self, j: int, c: np.ndarray) -> tuple[float, float, float]:
        """(estimate, moderated t, two-sided p) of ``c @ beta`` for feature ``j``."""
        from scipy import stats

        if self.df[j] <= 0 or not np.allclose(c @ self.proj[j], c, atol=1e-8):
            return float("nan"), float("nan"), float("nan")
        est = float(c @ self.beta[j])
        se = float(np.sqrt(c @ self.cov[j] @ c * self.s2_post[j]))
        if not np.isfinite(se) or se <= 0:
            return est, float("nan"), float("nan")
        t = est / se
        return est, t, float(2.0 * stats.t.sf(abs(t), self.df_total[j]))


class miRPredictor:
    """End-to-end miRNA prediction from raw scRNA-seq counts (CSV or AnnData)."""

    def __init__(
        self,
        path_length="df_gene_mapping.parquet",
        path_mrna="mRNA_names.json",
        config_path=None,
        robustness_config_path=None,
        device="cuda",
        catboost_task="CPU",  # unused; kept for API compatibility
        preload_models=False,
        log=True,
    ):
        base = Path(__file__).resolve().parent
        self._base_dir = base
        self.log = log
        self._device = device
        self._catboost_task = catboost_task
        self._config_path = Path(config_path or CONFIG_PATH)
        self._robustness_config_path = resolve_robustness_config_path(
            robustness_config_path
        )

        path_length = Path(path_length)
        path_mrna = Path(path_mrna)
        if not path_length.is_absolute():
            path_length = base / path_length
        if not path_mrna.is_absolute():
            path_mrna = base / path_mrna

        self.gene_lengths = pd.read_parquet(path_length)
        self._predictor: StackPredictor | None = None

        with open(path_mrna, "r", encoding="utf-8") as f:
            self.standard_mrna = json.load(f)
        self.standard_mrna_set = set(self.standard_mrna)

        self.gene_lengths = self.gene_lengths[
            self.gene_lengths["gene_id"].isin(self.standard_mrna_set)
        ].copy()

        if "gene_id" not in self.gene_lengths.columns or "gene_length_kb" not in self.gene_lengths.columns:
            raise ValueError(
                "Gene length table must contain 'gene_id' and 'gene_length_kb' columns."
            )

        config = json.loads(self._config_path.read_text(encoding="utf-8"))
        eligible, cohorts, target_info = parse_prediction_config(config)
        self._cohorts: dict[str, list[str]] = cohorts
        self._available_mirnas: list[str] = eligible
        self._target_info: dict[str, dict] = target_info
        self._robustness_meta, self._robustness_targets = self._load_robustness_config(
            self._robustness_config_path
        )
        self._robustness_version = int(self._robustness_meta.get("version") or 1)
        self._gene_weights_cache: dict[str, dict[str, float]] = {}
        self._minimal_features = {
            mir: list(info.get("minimal_features") or [])
            for mir, info in self._robustness_targets.items()
            if info.get("minimal_features")
        }
        self._sc_features = self._load_sc_features(self._base_dir.parent / "sc_features.json")

        self._knn_ref = None
        self._knn_ref_path = None

        if preload_models:
            self.load_models()

    # ------------------------------------------------------------------
    # Public metadata API
    # ------------------------------------------------------------------

    def get_mirs(self) -> list[str]:
        """Eligible miRNAs from ``prediction_config.json``."""
        return list(self._available_mirnas)

    def get_features(self, mirnas: list[str] | None = None) -> dict[str, list[str]]:
        """Model feature panels (ENSG) from ``prediction_config``."""
        targets = self._resolve_mirna_subset(mirnas)
        return {m: list(self._target_info[m]["features"]) for m in targets}

    def get_metrics(self, mirnas: list[str] | None = None) -> dict[str, dict]:
        """Held-out metrics: bulk/sc R² and MSE per miRNA."""
        targets = self._resolve_mirna_subset(mirnas)
        keys = ("test_bulk_r2", "test_sc_r2", "test_bulk_mse", "test_sc_mse")
        out: dict[str, dict] = {}
        for m in targets:
            info = self._target_info[m]
            out[m] = {k: info.get(k) for k in keys}
        return out

    def feature_diagnostics(
        self,
        adata,
        mirnas: list[str] | None = None,
        mapping_path=None,
        *,
        feature_set: str = "sc",
    ) -> pd.DataFrame:
        """Per-miRNA share of **SC** features absent in ``adata``.

        By default the panel is ``sc_features.json`` intersected with the
        trained model panel (bulk-only genes are excluded). With
        ``feature_set='minimal'``, uses legacy ``minimal_features`` gene lists
        (robustness config v1 only); for v3/v4 configs this is the same as ``sc``.

        A feature counts as *absent* when it is missing from the measured count
        matrix or is present but all-zero across every cell (after ENSG mapping).

        Returns a table with ``n_sc_features``, ``n_missing``, ``n_all_zero``,
        ``n_absent``, and ``pct_absent`` (0–100). ``attrs['gene_mapping']`` holds
        how input gene labels were resolved to ENSG (direct IDs, mapped symbols,
        unrecognised labels, SC panel coverage).

        **Robustness v4** (``importance_budget``): ``importance_budget``,
        ``absent_importance``, ``budget_used_fraction``, ``passes_robustness``
        (``absent_importance <= importance_budget``), plus ``robustness_status``
        and ``meets_calibration`` from the config.

        **Robustness v3**: ``max_absent_frac``, ``absent_frac``, ``passes_robustness``.
        """
        targets = self._resolve_mirna_subset(mirnas)
        measured = self._measured_ensg_from_adata(adata, mapping_path=mapping_path)
        gene_mapping = dict(measured.attrs.get("gene_mapping") or {})
        self._report_gene_mapping(gene_mapping, verbose=False)
        rows: list[dict] = []
        for mir in targets:
            if feature_set == "minimal":
                panel = list(self._minimal_features.get(mir) or [])
            elif feature_set in ("sc", "model"):
                panel = self._sc_panel_for_mir(mir)
            else:
                raise ValueError(
                    f"feature_set must be 'sc' or 'minimal', got {feature_set!r}"
                )
            stats = self._absent_feature_stats(measured, panel)
            stats["n_sc_features"] = stats.pop("n_features")
            row = {"mirna": mir, **stats}
            cfg_info = self._robustness_targets.get(mir) or {}
            row["robustness_status"] = str(cfg_info.get("status") or "")
            if cfg_info.get("meets_threshold") is not None:
                row["meets_calibration"] = bool(cfg_info.get("meets_threshold"))

            if self._robustness_version >= 4:
                budget = self._importance_budget_for_mir(mir)
                row["importance_budget"] = budget
                if not self._robustness_gate_ready(mir):
                    row["passes_robustness"] = False
                    row["robustness_gate_reason"] = self._robustness_gate_block_reason(mir)
                elif budget is not None and stats["n_sc_features"]:
                    if self._gene_weights_for_mir(mir) is None:
                        row["passes_robustness"] = False
                        row["robustness_gate_reason"] = "missing_gene_weights"
                    else:
                        w_absent, _ = self._absent_importance_for_panel(
                            measured, panel, mir
                        )
                        row["absent_importance"] = w_absent
                        row["budget_used_fraction"] = (
                            w_absent / budget if budget > 1e-9 else float("nan")
                        )
                        row["passes_robustness"] = w_absent <= budget
                        if not row["passes_robustness"]:
                            row["robustness_gate_reason"] = "exceeds_importance_budget"
            else:
                limit = self._max_absent_frac_for_mir(mir)
                if limit is not None and stats["n_sc_features"]:
                    absent_frac = stats["pct_absent"] / 100.0
                    row["max_absent_frac"] = limit
                    row["absent_frac"] = absent_frac
                    row["passes_robustness"] = absent_frac <= limit
            rows.append(row)
        out = pd.DataFrame(rows).set_index("mirna", drop=False)
        out.attrs["gene_mapping"] = gene_mapping
        return out

    @property
    def available_mirnas(self) -> list[str]:
        return self.get_mirs()

    @property
    def cohorts(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._cohorts.items()}

    @property
    def target_info(self) -> dict[str, dict]:
        return {k: dict(v) for k, v in self._target_info.items()}

    def mirnas_for_cohort(self, cohort: str) -> list[str]:
        if cohort not in self._cohorts:
            raise KeyError(f"Unknown cohort {cohort!r}. Expected one of {list(self._cohorts)}.")
        return list(self._cohorts[cohort])

    def mirnas_for_pseudobulk_k(self, K: int) -> list[str]:
        self._validate_pseudobulk_k(K)
        return self.mirnas_for_cohort(f"K{K}")

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _get_predictor(self) -> StackPredictor:
        if self._predictor is None:
            self.load_models()
        return self._predictor

    def load_models(self) -> StackPredictor:
        if self._predictor is not None:
            return self._predictor
        self._predictor = StackPredictor(
            config_path=self._config_path,
            device=self._device,
            catboost_task=self._catboost_task,
            preload_all=False,
        )
        return self._predictor

    # ------------------------------------------------------------------
    # Public prediction API
    # ------------------------------------------------------------------

    def predict_csv(
        self,
        data,
        mirnas: list[str] | None = None,
        mapping_path=None,
        knn_ref_path=None,
        knn_k=5,
        celltype_col: str | None = None,
        n_hvg=2000,
        n_pca=30,
        show_missing_report=False,
        *,
        groupby: str | None = None,
        sample_col: str | None = None,
    ) -> pd.DataFrame:
        """Full inference from a raw-counts CSV / parquet / DataFrame.

        ``groupby`` / ``sample_col`` name the cluster and sample columns that bound
        the KNN pseudobulk neighbourhoods (same meaning as in ``predict``);
        ``celltype_col`` is kept as a back-compat alias of ``groupby``. Without a
        cluster column, cells are clustered (Leiden) and the labels are returned in
        ``attrs['clusters']``.
        """
        if groupby is not None and celltype_col is not None and groupby != celltype_col:
            raise ValueError(
                f"groupby={groupby!r} and celltype_col={celltype_col!r} disagree; pass one."
            )
        raw = self._load_raw_input(data)
        expression, celltypes, samples = self._split_expression_and_celltype(
            raw, celltype_col=groupby or celltype_col, sample_col=sample_col,
            n_hvg=n_hvg, n_pca=n_pca,
        )
        pred = self._run_full_inference(
            expression=expression,
            celltypes=self._neighbourhood_groups(celltypes, samples),
            mirnas=mirnas,
            mapping_path=mapping_path,
            knn_ref_path=knn_ref_path,
            knn_k=knn_k,
            n_hvg=n_hvg,
            n_pca=n_pca,
            pca_coords=None,
            show_missing_report=show_missing_report,
        )
        pred.attrs["clusters"] = celltypes
        if samples is not None:
            pred.attrs["samples"] = samples
        return pred

    def predict(
        self,
        adata,
        mirnas: list[str] | None = None,
        mapping_path=None,
        knn_ref_path=None,
        knn_k=5,
        show_missing_report=False,
        inplace: bool = False,
        *,
        groupby: str | None = None,
        sample_col: str | None = None,
        embedding_key: str | bool | None = None,
        embedding_dims: int | None = None,
        n_hvg: int = 2000,
        n_pca: int = 30,
    ):
        """Full inference from AnnData; returns AnnData with miRNA columns in ``.obs``.

        Adds one ``obs`` column per successfully predicted miRNA (log2 scale).
        Also writes ``obsm['X_mirna']`` (cells × predicted miRNAs) and
        ``uns['mirna_prediction']`` metadata (predicted / skipped lists, and the
        ``groupby`` / ``sample_col`` / ``embedding_key`` actually used).

        KNN pseudobulks (cohorts K2–K10) are built **within one sample and one
        cluster**: a cell's neighbours never come from another sample. Cells of a
        sample × cluster group smaller than K get NaN for that cohort's miRNAs
        (a summary is printed).

        Parameters
        ----------
        groupby
            ``adata.obs`` cluster / cell-type column. ``None`` = auto-detect a
            cell-type column, then a cluster column; if none exists, cells are
            clustered with Leiden (resolution 0.2) on an integrated embedding
            (``X_pca_harmony`` …, else ``X_pca``, else a PCA computed from counts)
            and the labels are stored in ``obs['mirpred_leiden']``.
        sample_col
            ``adata.obs`` column with sample / donor IDs. ``None`` = all cells
            form one sample.
        embedding_key
            ``adata.obsm`` key used to find KNN neighbours inside each sample ×
            cluster group. ``None`` = ``X_pca`` if present, else HVG + PCA is
            computed per group from raw counts (``n_hvg`` / ``n_pca``).
            ``False`` = always compute per group.
        embedding_dims
            Use only the first ``embedding_dims`` columns of the embedding.
        n_hvg, n_pca
            Used when the embedding is computed from counts.
        """
        expression, celltypes, pca_coords = self._extract_from_adata(
            adata,
            groupby=groupby,
            embedding_key=embedding_key,
            embedding_dims=embedding_dims,
            n_hvg=n_hvg,
            n_pca=n_pca,
        )
        samples = self._resolve_samples(adata.obs, sample_col)
        pred = self._run_full_inference(
            expression=expression,
            celltypes=self._neighbourhood_groups(celltypes, samples),
            mirnas=mirnas,
            mapping_path=mapping_path,
            knn_ref_path=knn_ref_path,
            knn_k=knn_k,
            n_hvg=n_hvg,
            n_pca=n_pca,
            pca_coords=pca_coords,
            show_missing_report=show_missing_report,
        )
        out = self._attach_predictions_to_adata(adata, pred, inplace=inplace)
        self._record_prediction_layout(out, celltypes, sample_col, pca_coords)
        return out

    def delete_preds(self, adata, *, keep_clusters: bool = False, inplace: bool = True):
        """Remove everything ``predict()`` wrote to ``adata``.

        Drops ``obs`` columns of predicted miRNAs (those listed in
        ``uns['mirna_prediction']`` plus any column named like an eligible miRNA),
        ``obsm['X_mirna']``, ``uns['mirna_prediction']`` and ``uns['X_mirna_names']``.
        The auto-clustering column ``obs['mirpred_leiden']`` is removed too unless
        ``keep_clusters=True``. Returns the cleaned AnnData (the same object when
        ``inplace=True``).
        """
        out = adata if inplace else adata.copy()
        meta = out.uns.get("mirna_prediction") or {}
        listed = []
        for key in ("columns", "predicted_mirnas"):
            if meta.get(key) is not None:
                listed += [str(c) for c in np.asarray(meta[key]).ravel().tolist()]
        mir_cols = set(listed) | set(self.get_mirs())
        drop = [c for c in out.obs.columns if c in mir_cols]
        if not keep_clusters and AUTO_CLUSTER_KEY in out.obs.columns:
            drop.append(AUTO_CLUSTER_KEY)
        if drop:
            out.obs = out.obs.drop(columns=drop)
        removed = [f"{len(drop)} obs column(s)"]
        if "X_mirna" in out.obsm:
            del out.obsm["X_mirna"]
            removed.append("obsm['X_mirna']")
        for key in ("mirna_prediction", "X_mirna_names"):
            if key in out.uns:
                del out.uns[key]
                removed.append(f"uns[{key!r}]")
        print("Removed prediction traces: " + ", ".join(removed))
        return out

    def _record_prediction_layout(self, out, celltypes: pd.Series, sample_col, pca_coords) -> None:
        """Store groupby / sample_col / embedding in ``uns`` (and auto clusters in ``obs``)."""
        meta = out.uns["mirna_prediction"]
        meta["groupby"] = str(celltypes.name)
        if sample_col is not None:
            meta["sample_col"] = str(sample_col)
        meta["embedding_key"] = (
            str(pca_coords.attrs.get("obsm_key")) if pca_coords is not None else "computed_pca"
        )
        if celltypes.name == AUTO_CLUSTER_KEY:
            labels = celltypes.reindex(out.obs_names.astype(str))
            out.obs[AUTO_CLUSTER_KEY] = pd.Categorical(labels.to_numpy())
            meta["auto_cluster"] = {
                "resolution": AUTO_CLUSTER_RESOLUTION,
                "embedding": str(celltypes.attrs.get("embedding", "")),
            }

    @staticmethod
    def _resolve_samples(obs: pd.DataFrame, sample_col: str | None) -> pd.Series | None:
        if sample_col is None:
            return None
        if sample_col not in obs.columns:
            raise KeyError(
                f"sample_col {sample_col!r} not in obs. Available columns: {list(obs.columns)}"
            )
        s = obs[sample_col].copy()
        s.index = s.index.astype(str)
        n_na = int(s.isna().sum())
        if n_na:
            warnings.warn(
                f"{n_na} cells have no {sample_col!r} label; they get no pseudobulk prediction.",
                UserWarning,
                stacklevel=3,
            )
        s = s.astype(object).where(s.notna(), None)
        s = s.map(lambda v: None if v is None else str(v))
        s.name = sample_col
        return s

    @staticmethod
    def _neighbourhood_groups(celltypes: pd.Series, samples: pd.Series | None) -> pd.Series:
        """Labels that bound the KNN pseudobulk search: cluster, or sample × cluster."""
        if samples is None:
            return celltypes
        s = samples.reindex(celltypes.index)
        ok = celltypes.notna() & s.notna()
        groups = pd.Series(np.nan, index=celltypes.index, dtype=object, name=celltypes.name)
        groups[ok] = s[ok].astype(str) + _GROUP_SEP + celltypes[ok].astype(str)
        return groups

    @staticmethod
    def _report_small_groups(groups: pd.Series, cohorts: list[str]) -> None:
        """Print which neighbourhood groups are too small for each pseudobulk K."""
        sizes = groups.dropna().value_counts()
        ks = sorted(int(c[1:]) for c in cohorts if c != "K1")
        for k in ks:
            small = sizes[sizes < k]
            if small.empty:
                continue
            names = [str(g).replace(_GROUP_SEP, " / ") for g in small.index[:5]]
            more = f", … +{len(small) - 5}" if len(small) > 5 else ""
            print(
                f"K{k}: {len(small)} group(s) with < {k} cells ({int(small.sum())} cells) get "
                f"no K{k} predictions: {', '.join(names)}{more}"
            )

    def differential_expression(
        self,
        adata,
        groupby: str | None = None,
        *,
        mirnas: list[str] | None = None,
        groups: list[str] | None = None,
        reference: str | None = None,
        sample_col: str | None = None,
        condition_col: str | None = None,
        condition_reference: str | None = None,
        min_cells: int = 10,
        min_samples: int = 2,
        method: str = "wilcoxon",
        adjust: str = "fdr_bh",
    ) -> pd.DataFrame:
        """Differential expression of **predicted** miRNAs on sample-level pseudobulks.

        Each sample × cluster contributes one value per miRNA: ``log2(mean CPM + 1)``
        of its cells' predictions (``CPM = 2**prediction - 1``), if it has at least
        ``min_cells`` predicted cells. These values are compared with limma
        (least squares + empirical Bayes moderated t; results match R ``limma``).

        ``groupby`` / ``sample_col`` default to the columns used by ``predict()``.

        Two kinds of comparison:

        - **Clusters** (``condition_col=None``): design ``~ 0 + cluster + sample``,
          so every comparison is within samples. Each cluster is compared with the
          average of the other clusters, or with ``reference``. ``groups`` restricts
          the clusters used.
        - **Conditions within each cluster** (``condition_col=<obs column>``, a
          sample-level label such as disease / control): per cluster, design
          ``~ 0 + condition`` over that cluster's samples. Each condition is compared
          with ``condition_reference``; without it, two conditions are compared as
          second vs first (sorted), more than two as each vs the average of the rest.

        ``log2fc`` is the limma estimate (difference of ``log2(mean CPM + 1)``);
        ``pval_adj`` is Benjamini–Hochberg across miRNAs within each comparison.
        Comparisons with fewer than ``min_samples`` pseudobulks on a side are dropped.

        Without ``sample_col`` (a single sample) limma is not possible: cells are
        compared directly (``method`` = ``"wilcoxon"`` or ``"t-test"``) with a
        warning; those p-values only rank miRNAs.
        """
        groupby, sample_col = self._prediction_layout(adata, groupby, sample_col)
        expr, labels, uniq = self._labelled_predictions(adata, groupby, mirnas, groups)
        if condition_col is not None:
            if sample_col is None:
                raise ValueError("condition_col needs sample_col: conditions are compared across samples.")
            return self._limma_conditions(
                adata, expr, labels, uniq, sample_col, condition_col, condition_reference,
                min_cells=min_cells, min_samples=min_samples, adjust=adjust,
            )
        pb = None
        if sample_col is not None:
            pb = self._pseudobulk_predictions(adata, expr, labels, sample_col, min_cells)
        if pb is None or pb.index.get_level_values("sample").nunique() < 2:
            warnings.warn(
                "Fewer than two samples: limma on pseudobulks is not possible, comparing cells "
                "instead. These p-values treat cells as independent and only rank miRNAs.",
                UserWarning,
                stacklevel=2,
            )
            return self._cell_level_de(
                expr, labels, uniq, reference=reference, method=method,
                min_cells=min_cells, adjust=adjust,
            )
        if reference is not None and str(reference) not in uniq:
            raise ValueError(f"reference {reference!r} not in groups: {uniq}")
        comparisons = [
            (g, None if reference is None else str(reference))
            for g in uniq if g != reference
        ]
        out = self._limma_cluster_table(pb, comparisons, min_samples=min_samples)
        return self._adjust_and_sort(out, ["group", "reference"], adjust, ["group", "pval_adj"])

    def _cell_level_de(
        self,
        expr: pd.DataFrame,
        labels: pd.Series,
        uniq: list[str],
        *,
        reference: str | None,
        method: str,
        min_cells: int,
        adjust: str,
    ) -> pd.DataFrame:
        """Cells as observations (single-sample fallback): Mann–Whitney or Welch t-test,
        plus ``auroc`` = P(group cell > reference cell)."""
        if reference is not None:
            reference = str(reference)
            if reference not in uniq:
                raise ValueError(f"reference {reference!r} not in groups: {uniq}")

        method = method.lower().replace("_", "-")
        if method not in ("wilcoxon", "t-test", "ttest"):
            raise ValueError("method must be 'wilcoxon' or 't-test'")
        use_ttest = method.startswith("t")
        if adjust not in ("fdr_bh", "none"):
            raise ValueError("adjust must be 'fdr_bh' or 'none'")

        lab = labels.to_numpy()
        comparisons: list[tuple[str, str, np.ndarray, np.ndarray]] = []
        for group in uniq:
            if reference is not None:
                if group == reference:
                    continue
                comparisons.append((group, reference, lab == group, lab == reference))
            else:
                in_g = lab == group
                comparisons.append((group, "_rest_", in_g, ~in_g))

        from scipy import stats

        rows: list[dict] = []
        for mir in expr.columns:
            y = expr[mir].to_numpy(dtype=float)
            finite = np.isfinite(y)
            for group, ref_label, in_g, in_r in comparisons:
                sel_g = in_g & finite
                sel_r = in_r & finite
                x_g = y[sel_g]
                x_r = y[sel_r]
                if len(x_g) < min_cells or len(x_r) < min_cells:
                    continue

                mean_cpm_g = float(_log2cpm1_to_cpm(x_g).mean())
                mean_cpm_r = float(_log2cpm1_to_cpm(x_r).mean())
                row = {
                    "mirna": mir,
                    "group": group,
                    "reference": ref_label,
                    "log2fc": _log2fc_from_cpm(mean_cpm_g, mean_cpm_r),
                    "auroc": _auroc(x_g, x_r),
                    "mean_cpm_group": mean_cpm_g,
                    "mean_cpm_reference": mean_cpm_r,
                    "n_cells_group": len(x_g),
                    "n_cells_reference": len(x_r),
                }

                if use_ttest:
                    _, pval = stats.ttest_ind(x_g, x_r, equal_var=False)
                else:
                    _, pval = stats.mannwhitneyu(x_g, x_r, alternative="two-sided")
                row["test_level"] = "cell"
                row["pval"] = float(pval) if np.isfinite(pval) else np.nan
                rows.append(row)

        columns = [
            "mirna", "group", "reference", "log2fc", "auroc",
            "mean_cpm_group", "mean_cpm_reference", "pval", "pval_adj",
            "n_cells_group", "n_cells_reference", "test_level",
        ]
        if not rows:
            return pd.DataFrame(columns=columns)

        out = pd.DataFrame(rows)
        if adjust == "fdr_bh":
            out["pval_adj"] = np.nan
            for _, idx in out.groupby(["group", "reference"]).groups.items():
                out.loc[idx, "pval_adj"] = _benjamini_hochberg(out.loc[idx, "pval"].to_numpy())
        else:
            out["pval_adj"] = out["pval"]
        out = out[columns].sort_values(
            ["group", "pval_adj", "auroc"],
            ascending=[True, True, False],
            na_position="last",
            kind="mergesort",
        )
        return out.reset_index(drop=True)

    def find_markers(
        self,
        adata,
        groupby: str | None = None,
        *,
        group: str | list[str] | None = None,
        mirnas: list[str] | None = None,
        sample_col: str | None = None,
        min_log2fc: float = 0.25,
        max_pval_adj: float = 0.05,
        min_auroc: float = 0.7,
        min_cells: int = 10,
        min_samples: int = 2,
        only_markers: bool = True,
        top_n: int | None = None,
    ) -> pd.DataFrame:
        """Find miRNAs **specific** to a cluster, on sample-level pseudobulks with limma.

        Pseudobulks and design are those of ``differential_expression`` (one value
        per sample × cluster, ``~ 0 + cluster + sample``). For each target cluster
        and miRNA:

        - ``log2fc_vs_rest`` / ``pval_adj_vs_rest`` — cluster vs the average of the
          other clusters.
        - ``next_group`` — the other cluster with the highest mean predicted CPM;
          ``log2fc_vs_next`` / ``pval_adj_vs_next`` — cluster vs that runner-up, i.e.
          the smallest margin over **every** other cluster.

        ``is_marker`` requires ``log2fc_vs_next >= min_log2fc``, both adjusted
        p-values ``<= max_pval_adj`` and ``log2fc_vs_rest > 0``. BH runs across miRNAs
        per cluster, separately for the two contrasts.

        Without ``sample_col`` (a single sample) the cell-level rule is used instead
        (``log2fc_vs_next >= min_log2fc`` and both AUROCs ``>= min_auroc``), with a
        warning.

        ``only_markers`` returns only ``is_marker`` rows; ``top_n`` keeps at most that
        many miRNAs per cluster.
        """
        groupby, sample_col = self._prediction_layout(adata, groupby, sample_col)
        expr, labels, uniq = self._labelled_predictions(adata, groupby, mirnas, None)
        pb = None
        if sample_col is not None:
            pb = self._pseudobulk_predictions(adata, expr, labels, sample_col, min_cells)
        if pb is None or pb.index.get_level_values("sample").nunique() < 2:
            warnings.warn(
                "Fewer than two samples: markers are scored on cells (AUROC) instead of "
                "pseudobulk limma.",
                UserWarning,
                stacklevel=2,
            )
            return self._cell_level_markers(
                expr, labels, uniq, groupby=groupby, group=group, min_log2fc=min_log2fc,
                min_auroc=min_auroc, min_cells=min_cells, only_markers=only_markers,
                top_n=top_n,
            )

        present = sorted(pb.index.get_level_values("group").unique(), key=str)
        if len(present) < 2:
            raise ValueError(f"Need at least two clusters with pseudobulks in {groupby!r}.")
        targets = present if group is None else [str(g) for g in np.atleast_1d(group)]
        missing = [g for g in targets if g not in present]
        if missing:
            raise ValueError(
                f"group(s) {missing} have no pseudobulk with >= {min_cells} cells; "
                f"available: {present}"
            )

        rest = self._limma_cluster_table(pb, [(g, None) for g in targets], min_samples=min_samples)
        nxt = self._limma_cluster_table(pb, [(g, "_next_") for g in targets], min_samples=min_samples)
        columns = [
            "group", "mirna", "rank", "is_marker", "log2fc_vs_next", "pval_adj_vs_next",
            "log2fc_vs_rest", "pval_adj_vs_rest", "next_group", "mean_cpm_group",
            "mean_cpm_next", "pval_vs_next", "pval_vs_rest", "n_samples_group", "test_level",
        ]
        if rest.empty or nxt.empty:
            return pd.DataFrame(columns=columns)
        for tab in (rest, nxt):
            tab["pval_adj"] = np.nan
            for _, idx in tab.groupby("group").groups.items():
                tab.loc[idx, "pval_adj"] = _benjamini_hochberg(tab.loc[idx, "pval"].to_numpy())
        rest = rest.rename(columns={"log2fc": "log2fc_vs_rest", "pval": "pval_vs_rest",
                                    "pval_adj": "pval_adj_vs_rest"})
        nxt = nxt.rename(columns={"log2fc": "log2fc_vs_next", "pval": "pval_vs_next",
                                  "pval_adj": "pval_adj_vs_next", "reference": "next_group",
                                  "mean_cpm_reference": "mean_cpm_next"})
        out = nxt[["group", "mirna", "log2fc_vs_next", "pval_vs_next", "pval_adj_vs_next",
                   "next_group", "mean_cpm_group", "mean_cpm_next", "n_samples_group",
                   "test_level"]].merge(
            rest[["group", "mirna", "log2fc_vs_rest", "pval_vs_rest", "pval_adj_vs_rest"]],
            on=["group", "mirna"],
        )
        out["is_marker"] = (
            (out["log2fc_vs_next"] >= min_log2fc)
            & (out["pval_adj_vs_next"] <= max_pval_adj)
            & (out["pval_adj_vs_rest"] <= max_pval_adj)
            & (out["log2fc_vs_rest"] > 0)
        )
        if only_markers:
            out = out.loc[out["is_marker"]]
        out = out.sort_values(["group", "log2fc_vs_next"], ascending=[True, False], kind="mergesort")
        out["rank"] = out.groupby("group").cumcount() + 1
        if top_n is not None:
            out = out.loc[out["rank"] <= top_n]
        return out[columns].reset_index(drop=True)

    def _cell_level_markers(
        self,
        expr: pd.DataFrame,
        labels: pd.Series,
        uniq: list[str],
        *,
        groupby: str,
        group: str | list[str] | None,
        min_log2fc: float,
        min_auroc: float,
        min_cells: int,
        only_markers: bool,
        top_n: int | None,
    ) -> pd.DataFrame:
        """Single-sample fallback: miRNAs **specific** to a group of cells, by effect size.

        For each target group and miRNA:

        - ``log2fc_vs_rest`` / ``auroc_vs_rest`` — group vs all other cells
          (sensitivity: the group is high overall).
        - ``next_group`` — the other group with the highest mean predicted CPM.
        - ``log2fc_vs_next`` / ``auroc_vs_next`` — group vs that runner-up group.
          Because ``next_group`` has the highest mean among the others,
          ``log2fc_vs_next`` is the smallest pairwise fold change, i.e. the miRNA is
          at least this much higher than in **every** other group.

        ``is_marker`` requires ``log2fc_vs_next >= min_log2fc`` and both AUROCs
        ``>= min_auroc``. Fold changes use linear CPM; no p-values, since cells are
        not independent observations.
        """
        lab = labels.to_numpy()
        sizes = {g: int((lab == g).sum()) for g in uniq}
        usable = [g for g in uniq if sizes[g] >= min_cells]
        if len(usable) < 2:
            raise ValueError(
                f"Need at least two groups with >= {min_cells} cells in {groupby!r}."
            )

        if group is None:
            targets = usable
        else:
            wanted = [str(g) for g in ([group] if isinstance(group, str) else group)]
            missing = [g for g in wanted if g not in usable]
            if missing:
                raise ValueError(
                    f"group(s) {missing} not found or with < {min_cells} cells; "
                    f"available: {usable}"
                )
            targets = wanted

        masks = {g: lab == g for g in usable}
        rows: list[dict] = []
        for mir in expr.columns:
            y = expr[mir].to_numpy(dtype=float)
            finite = np.isfinite(y)
            means = {}
            for g in usable:
                vals = y[masks[g] & finite]
                if len(vals) >= min_cells:
                    means[g] = float(_log2cpm1_to_cpm(vals).mean())
            for g in targets:
                others = {k: v for k, v in means.items() if k != g}
                if g not in means or not others:
                    continue
                x_g = y[masks[g] & finite]
                x_rest = y[~masks[g] & finite]
                if len(x_rest) < min_cells:
                    continue
                nxt = max(others, key=others.get)
                x_next = y[masks[nxt] & finite]
                mean_rest = float(_log2cpm1_to_cpm(x_rest).mean())
                rows.append(
                    {
                        "group": g,
                        "mirna": mir,
                        "mean_cpm_group": means[g],
                        "log2fc_vs_rest": _log2fc_from_cpm(means[g], mean_rest),
                        "auroc_vs_rest": _auroc(x_g, x_rest),
                        "next_group": nxt,
                        "mean_cpm_next": others[nxt],
                        "log2fc_vs_next": _log2fc_from_cpm(means[g], others[nxt]),
                        "auroc_vs_next": _auroc(x_g, x_next),
                        "n_cells_group": len(x_g),
                    }
                )

        columns = [
            "group", "mirna", "rank", "is_marker", "log2fc_vs_next", "auroc_vs_next",
            "log2fc_vs_rest", "auroc_vs_rest", "next_group", "mean_cpm_group",
            "mean_cpm_next", "n_cells_group",
        ]
        if not rows:
            return pd.DataFrame(columns=columns)

        out = pd.DataFrame(rows)
        out["is_marker"] = (
            (out["log2fc_vs_next"] >= min_log2fc)
            & (out["auroc_vs_next"] >= min_auroc)
            & (out["auroc_vs_rest"] >= min_auroc)
        )
        if only_markers:
            out = out.loc[out["is_marker"]]
        out = out.sort_values(
            ["group", "log2fc_vs_next", "auroc_vs_next"],
            ascending=[True, False, False],
            kind="mergesort",
        )
        out["rank"] = out.groupby("group").cumcount() + 1
        if top_n is not None:
            out = out.loc[out["rank"] <= top_n]
        return out[columns].reset_index(drop=True)

    def _labelled_predictions(
        self,
        adata,
        groupby: str,
        mirnas: list[str] | None,
        groups: list[str] | None,
    ) -> tuple[pd.DataFrame, pd.Series, list[str]]:
        """Predicted log2(CPM+1) (cells × miRNAs), aligned labels, sorted group names."""
        if groupby not in adata.obs.columns:
            raise KeyError(f"groupby column {groupby!r} not in adata.obs")

        expr = self._predicted_mirna_matrix(adata)
        if mirnas is not None:
            missing = [m for m in mirnas if m not in expr.columns]
            if missing:
                raise KeyError(f"miRNAs not in prediction matrix: {missing[:5]}")
            expr = expr[list(mirnas)]
        expr = expr.copy()
        expr.index = expr.index.astype(str)

        labels = adata.obs[groupby].copy()
        labels.index = labels.index.astype(str)
        labels = labels.reindex(expr.index)
        keep = labels.notna().to_numpy()
        expr = expr.loc[keep]
        labels = labels.loc[keep].astype(str)

        n_nan = int(expr.isna().any(axis=1).sum())
        if n_nan:
            warnings.warn(
                f"{n_nan}/{len(expr)} cells have no prediction for some miRNAs "
                "(e.g. clusters smaller than the pseudobulk K); they are excluded "
                "from those miRNAs' comparisons.",
                UserWarning,
                stacklevel=3,
            )

        uniq = sorted(labels.unique(), key=str)
        if groups is not None:
            wanted = {str(g) for g in groups}
            uniq = [g for g in uniq if g in wanted]
            keep = labels.isin(uniq).to_numpy()
            expr = expr.loc[keep]
            labels = labels.loc[keep]
        if not uniq:
            raise ValueError(f"No groups left after filtering for {groupby!r}")
        return expr, labels, uniq

    @staticmethod
    def _prediction_layout(adata, groupby: str | None, sample_col: str | None):
        """Fill ``groupby`` / ``sample_col`` from ``uns['mirna_prediction']`` when not given."""
        uns = getattr(adata, "uns", None) or {}
        meta = uns.get("mirna_prediction") or {}
        if groupby is None:
            if not meta.get("groupby"):
                raise ValueError("groupby not given and not recorded by predict().")
            groupby = str(meta["groupby"])
        if sample_col is None and meta.get("sample_col"):
            sample_col = str(meta["sample_col"])
        return groupby, sample_col

    def _pseudobulk_predictions(
        self, adata, expr: pd.DataFrame, labels: pd.Series, sample_col: str, min_cells: int
    ) -> pd.DataFrame:
        """(sample, group) × miRNA ``log2(mean CPM + 1)``; NaN below ``min_cells`` predicted cells."""
        samples = self._resolve_samples(adata.obs, sample_col).reindex(expr.index)
        keep = samples.notna().to_numpy()
        cpm = pd.DataFrame(
            _log2cpm1_to_cpm(expr.to_numpy(dtype=float)[keep]),
            index=pd.MultiIndex.from_arrays(
                [samples[keep].astype(str).to_numpy(), labels[keep].astype(str).to_numpy()],
                names=["sample", "group"],
            ),
            columns=expr.columns,
        )
        grouped = cpm.groupby(level=["sample", "group"], sort=True)
        values = np.log2(grouped.mean() + 1.0).where(grouped.count() >= min_cells)
        return values.dropna(how="all")

    @staticmethod
    def _limma_cluster_table(
        pb: pd.DataFrame, comparisons: list[tuple[str, str | None]], *, min_samples: int
    ) -> pd.DataFrame:
        """limma ``~ 0 + cluster + sample`` on pseudobulks; one row per (comparison, miRNA).

        Reference ``None`` = average of the other clusters; ``"_next_"`` = the other
        cluster with the highest mean CPM for that miRNA.
        """
        groups = pb.index.get_level_values("group").astype(str)
        samples = pb.index.get_level_values("sample").astype(str)
        clusters = sorted(groups.unique(), key=str)
        sample_levels = sorted(samples.unique(), key=str)
        n_c = len(clusters)
        col = {c: i for i, c in enumerate(clusters)}
        X = np.zeros((len(pb), n_c + len(sample_levels) - 1))
        X[np.arange(len(pb)), [col[g] for g in groups]] = 1.0
        for i, s in enumerate(sample_levels[1:]):
            X[np.asarray(samples == s), n_c + i] = 1.0
        Y = pb.to_numpy(dtype=float).T
        fit = _LimmaFit(Y, X)

        rows: list[dict] = []
        for j, mir in enumerate(pb.columns):
            obs = fit.observed[j]
            n_obs = {c: int((obs & np.asarray(groups == c)).sum()) for c in clusters}
            mean_cpm = {
                c: float(np.mean(np.exp2(Y[j, obs & np.asarray(groups == c)]) - 1.0))
                for c in clusters if n_obs[c]
            }
            ave = float(np.mean(Y[j, obs])) if obs.any() else float("nan")
            for g, ref in comparisons:
                if n_obs.get(g, 0) < min_samples:
                    continue
                others = [c for c in mean_cpm if c != g]
                if not others:
                    continue
                if ref == "_next_":
                    ref = max(others, key=mean_cpm.get)
                c = np.zeros(X.shape[1])
                c[col[g]] = 1.0
                if ref is None:
                    c[[col[o] for o in others]] = -1.0 / len(others)
                    n_ref = sum(n_obs[o] for o in others)
                    ref_cpm = float(np.mean([mean_cpm[o] for o in others]))
                else:
                    if ref not in mean_cpm:
                        continue
                    c[col[ref]] = -1.0
                    n_ref = n_obs[ref]
                    ref_cpm = mean_cpm[ref]
                if n_ref < min_samples:
                    continue
                est, t, p = fit.contrast(j, c)
                rows.append({
                    "mirna": mir,
                    "group": g,
                    "reference": "_rest_" if ref is None else ref,
                    "log2fc": est,
                    "ave_expr": ave,
                    "t": t,
                    "pval": p,
                    "mean_cpm_group": mean_cpm[g],
                    "mean_cpm_reference": ref_cpm,
                    "n_samples_group": n_obs[g],
                    "n_samples_reference": n_ref,
                    "test_level": "pseudobulk_limma",
                })
        return pd.DataFrame(rows)

    def _limma_conditions(
        self,
        adata,
        expr: pd.DataFrame,
        labels: pd.Series,
        uniq: list[str],
        sample_col: str,
        condition_col: str,
        condition_reference: str | None,
        *,
        min_cells: int,
        min_samples: int,
        adjust: str,
    ) -> pd.DataFrame:
        """Per cluster: limma ``~ 0 + condition`` over that cluster's sample pseudobulks."""
        if condition_col not in adata.obs.columns:
            raise KeyError(f"condition_col {condition_col!r} not in adata.obs")
        pairs = pd.DataFrame({
            "sample": adata.obs[sample_col].astype(str).to_numpy(),
            "condition": adata.obs[condition_col].to_numpy(),
        }).dropna().drop_duplicates()
        pairs["condition"] = pairs["condition"].astype(str)
        mixed = pairs["sample"][pairs["sample"].duplicated()].unique()
        if len(mixed):
            raise ValueError(
                f"{condition_col!r} must be constant within each sample; differs in {list(mixed[:5])}"
            )
        cond_of = dict(zip(pairs["sample"], pairs["condition"]))
        levels_all = sorted(set(cond_of.values()), key=str)
        if condition_reference is not None and str(condition_reference) not in levels_all:
            raise ValueError(f"condition_reference {condition_reference!r} not in {levels_all}")

        pb = self._pseudobulk_predictions(adata, expr, labels, sample_col, min_cells)
        rows: list[dict] = []
        for cluster in uniq:
            sub = pb[pb.index.get_level_values("group") == cluster]
            cond = np.array([cond_of.get(s) for s in sub.index.get_level_values("sample")], dtype=object)
            sub, cond = sub[pd.notna(cond)], cond[pd.notna(cond)]
            levels = sorted(set(cond), key=str)
            if len(levels) < 2:
                continue
            if condition_reference is not None:
                comps = [(lv, str(condition_reference)) for lv in levels if lv != str(condition_reference)]
            elif len(levels) == 2:
                comps = [(levels[1], levels[0])]
            else:
                comps = [(lv, None) for lv in levels]
            col = {lv: i for i, lv in enumerate(levels)}
            X = np.zeros((len(sub), len(levels)))
            X[np.arange(len(sub)), [col[c] for c in cond]] = 1.0
            Y = sub.to_numpy(dtype=float).T
            fit = _LimmaFit(Y, X)
            for j, mir in enumerate(sub.columns):
                obs = fit.observed[j]
                n_obs = {lv: int((obs & (cond == lv)).sum()) for lv in levels}
                mean_cpm = {
                    lv: float(np.mean(np.exp2(Y[j, obs & (cond == lv)]) - 1.0))
                    for lv in levels if n_obs[lv]
                }
                for lv, ref in comps:
                    others = [o for o in levels if o != lv] if ref is None else [ref]
                    others = [o for o in others if o in mean_cpm]
                    if n_obs[lv] < min_samples or not others:
                        continue
                    n_ref = sum(n_obs[o] for o in others)
                    if n_ref < min_samples:
                        continue
                    c = np.zeros(len(levels))
                    c[col[lv]] = 1.0
                    c[[col[o] for o in others]] = -1.0 / len(others)
                    est, t, p = fit.contrast(j, c)
                    rows.append({
                        "mirna": mir,
                        "group": cluster,
                        "condition": lv,
                        "reference": "_rest_" if ref is None else ref,
                        "log2fc": est,
                        "ave_expr": float(np.mean(Y[j, obs])),
                        "t": t,
                        "pval": p,
                        "mean_cpm_condition": mean_cpm[lv],
                        "mean_cpm_reference": float(np.mean([mean_cpm[o] for o in others])),
                        "n_samples_condition": n_obs[lv],
                        "n_samples_reference": n_ref,
                        "test_level": "pseudobulk_limma",
                    })
        out = pd.DataFrame(rows)
        return self._adjust_and_sort(
            out, ["group", "condition", "reference"], adjust, ["group", "condition", "pval_adj"]
        )

    @staticmethod
    def _adjust_and_sort(out: pd.DataFrame, family: list[str], adjust: str, order: list[str]) -> pd.DataFrame:
        """BH within each comparison family, then sort (NaN p-values last)."""
        if adjust not in ("fdr_bh", "none"):
            raise ValueError("adjust must be 'fdr_bh' or 'none'")
        if out.empty:
            return out
        if adjust == "fdr_bh":
            out["pval_adj"] = np.nan
            for _, idx in out.groupby(family).groups.items():
                out.loc[idx, "pval_adj"] = _benjamini_hochberg(out.loc[idx, "pval"].to_numpy())
        else:
            out["pval_adj"] = out["pval"]
        first = [c for c in out.columns if c != "pval_adj"]
        cols = first[: first.index("pval") + 1] + ["pval_adj"] + first[first.index("pval") + 1:]
        out = out[cols].sort_values(order, na_position="last", kind="mergesort")
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Core inference orchestration
    # ------------------------------------------------------------------

    def _run_full_inference(
        self,
        *,
        expression: pd.DataFrame,
        celltypes: pd.Series,
        mirnas: list[str] | None,
        mapping_path,
        knn_ref_path,
        knn_k: int,
        n_hvg: int,
        n_pca: int,
        pca_coords: pd.DataFrame | None,
        show_missing_report: bool,
    ) -> pd.DataFrame:
        requested = self._resolve_mirna_subset(mirnas)
        n_cells, n_genes = expression.shape
        print(
            f"Full inference: {n_cells} cells, {n_genes} genes, "
            f"{len(requested)} eligible miRNAs"
        )

        # Robustness gate runs on the *measured* ENSG matrix (before zero-fill).
        measured_ensg = self._expression_to_ensg_counts(expression, mapping_path=mapping_path)
        gene_mapping = dict(measured_ensg.attrs.get("gene_mapping") or {})
        self._report_gene_mapping(gene_mapping)

        # Quiet third-party noise (NVML, sklearn version, empty-slice, …).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            standardized = self._standardize_mrna(measured_ensg)
            runnable, skipped, skip_detail = self._filter_by_robustness(
                measured_ensg, requested
            )

            n_req = len(requested)
            n_run = len(runnable)
            n_skip = len(skipped)
            if self._robustness_version >= 4:
                skip_reason = "blocked by robustness v4 (importance budget / missing weights)"
            elif self._robustness_uses_fraction_gate():
                skip_reason = "exceed SC feature dropout tolerance (robustness_config)"
            else:
                skip_reason = "require minimal robustness features missing from the input data"
            print(f"Predicting {n_run}/{n_req} miRNAs; {n_skip}/{n_req} {skip_reason}")

            if not runnable:
                empty = pd.DataFrame(
                    index=standardized.columns.astype(str), columns=requested, dtype=float
                )
                empty.attrs["skipped_mirnas"] = skipped
                empty.attrs["skip_detail"] = skip_detail
                empty.attrs["predicted_mirnas"] = []
                empty.attrs["gene_mapping"] = gene_mapping
                return empty

            barcodes = standardized.columns.astype(str)
            celltypes = celltypes.reindex(barcodes)
            preds = pd.DataFrame(index=barcodes, columns=requested, dtype=float)
            preds[:] = np.nan

            by_cohort: dict[str, list[str]] = {}
            for mir in runnable:
                cohort = str(self._target_info[mir]["assigned_cohort"])
                by_cohort.setdefault(cohort, []).append(mir)
            self._report_small_groups(celltypes, list(by_cohort))

            pbar = tqdm(total=len(runnable), desc="Predicting miRNAs", unit="mir")
            try:
                k1 = by_cohort.get("K1") or []
                if k1:
                    k1_mat = self._prepare_k1_imputed_cells_x_genes(
                        standardized,
                        knn_ref_path=knn_ref_path,
                        knn_k=knn_k,
                    )
                    k1_pred = self._predict_stack(
                        k1_mat,
                        mirnas=k1,
                        show_missing_report=show_missing_report,
                        on_mirna=lambda _m: pbar.update(1),
                    )
                    preds.loc[k1_pred.index, k1] = k1_pred[k1].to_numpy()

                for k in sorted(ALLOWED_PSEUDOBULK_K):
                    cohort = f"K{k}"
                    pb = by_cohort.get(cohort) or []
                    if not pb:
                        continue
                    pb_mat = self._prepare_knn_pseudobulk_cells_x_genes(
                        standardized=standardized,
                        celltypes=celltypes,
                        K=k,
                        n_hvg=n_hvg,
                        n_pca=n_pca,
                        pca_coords=pca_coords,
                    )
                    pb_pred = self._predict_stack(
                        pb_mat,
                        mirnas=pb,
                        show_missing_report=show_missing_report,
                        on_mirna=lambda _m: pbar.update(1),
                    )
                    preds.loc[pb_pred.index, pb] = pb_pred[pb].to_numpy()
            finally:
                pbar.close()

            preds.attrs["predicted_mirnas"] = list(runnable)
            preds.attrs["skipped_mirnas"] = list(skipped)
            preds.attrs["skip_detail"] = skip_detail
            preds.attrs["gene_mapping"] = gene_mapping
            return preds

    @staticmethod
    def _normalize_ensg(gene_id: str) -> str:
        """Strip optional Ensembl version suffix (ENSG....N)."""
        g = str(gene_id)
        if g.startswith("ENSG") and "." in g:
            return g.split(".", 1)[0]
        return g

    def _expression_to_ensg_counts(
        self, expression: pd.DataFrame, mapping_path=None
    ) -> pd.DataFrame:
        """cells×genes → genes×cells with ENSG index; no zero-fill of missing genes."""
        df = expression.copy(deep=True)
        # drop non-expression metadata if still present
        for col in ("barcode", "Barcode", "cell_id"):
            if col in df.columns:
                df = df.drop(columns=[col])
        gene_axis = self._detect_gene_axis(df)
        if gene_axis == "columns":
            df = df.T
        df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        df = self._harmonize_to_ensg(df, mapping_path=mapping_path)
        report = df.attrs["gene_mapping"]
        present = set(df.index)
        report["model_gene_coverage"] = len(present & self.standard_mrna_set) / max(
            len(self.standard_mrna_set), 1
        )
        sc_union = self._sc_panel_union()
        if sc_union:
            report["sc_panel_coverage"] = len(present & sc_union) / len(sc_union)
        return df

    @staticmethod
    def _format_skip_warning(skip_detail: dict[str, dict], skipped: list[str], *, max_mirs: int = 8) -> str:
        lines = []
        for mir in skipped[:max_mirs]:
            info = skip_detail.get(mir) or {}
            reason = info.get("reason")
            if reason in (
                "exceeds_max_absent_frac",
                "exceeds_importance_budget",
                "pending_robustness",
                "failed_robustness",
                "no_robustness_limit",
                "missing_gene_weights",
            ):
                if reason == "missing_gene_weights":
                    lines.append(f"  - {mir}: gene weight file not found for v4 gate")
                    continue
                if reason == "exceeds_importance_budget":
                    w_abs = info.get("absent_importance")
                    budget = info.get("importance_budget")
                    if w_abs is not None and budget is not None:
                        lines.append(
                            f"  - {mir}: absent importance {w_abs:.3f} "
                            f"(budget {budget:.3f})"
                        )
                    else:
                        lines.append(f"  - {mir}: {reason}")
                else:
                    pct = info.get("pct_absent")
                    max_af = info.get("max_absent_frac")
                    if pct is not None and max_af is not None:
                        lines.append(
                            f"  - {mir}: absent {pct:.1f}% of SC panel "
                            f"(limit {100.0 * max_af:.1f}% absent)"
                        )
                    else:
                        lines.append(f"  - {mir}: {reason}")
                continue
            missing = info.get("missing") or []
            allzero = info.get("all_zero") or []
            bits = []
            if missing:
                bits.append(f"missing {len(missing)} ENSG (e.g. {missing[:3]})")
            if allzero:
                bits.append(f"all-zero {len(allzero)} ENSG (e.g. {allzero[:3]})")
            if reason:
                bits.append(str(reason))
            lines.append(f"  - {mir}: " + ("; ".join(bits) if bits else "robustness gate"))
        if len(skipped) > max_mirs:
            lines.append(f"  … and {len(skipped) - max_mirs} more")
        return "\n".join(lines)

    def _attach_predictions_to_adata(self, adata, pred: pd.DataFrame, *, inplace: bool = False):
        try:
            import anndata as ad  # noqa: F401
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "anndata is required for miRPredictor.predict(). "
                "Install it or use predict_csv() instead."
            ) from exc

        out = adata if inplace else adata.copy()
        obs_index = pd.Index(out.obs_names.astype(str))
        aligned = pred.reindex(obs_index)
        predicted = [c for c in aligned.columns if aligned[c].notna().any()]
        if predicted:
            mir_block = aligned[predicted]
            drop_cols = [c for c in predicted if c in out.obs.columns]
            if drop_cols:
                warnings.warn(
                    f"Overwriting {len(drop_cols)} existing adata.obs column(s) with new "
                    f"miRNA predictions (e.g. {drop_cols[:5]}).",
                    UserWarning,
                    stacklevel=3,
                )
            if "X_mirna" in out.obsm:
                warnings.warn(
                    "Overwriting existing adata.obsm['X_mirna'] and "
                    "adata.uns['mirna_prediction'].",
                    UserWarning,
                    stacklevel=3,
                )
            obs_base = out.obs.drop(columns=drop_cols) if drop_cols else out.obs
            # Single concat avoids fragmented-obs PerformanceWarning from column-wise insert.
            out.obs = pd.concat([obs_base, mir_block], axis=1)
            out.obsm["X_mirna"] = mir_block.to_numpy(dtype=np.float32)
            out.uns["mirna_prediction"] = {
                "predicted_mirnas": predicted,
                "skipped_mirnas": list(pred.attrs.get("skipped_mirnas") or []),
                "columns": predicted,
            }
        else:
            out.uns["mirna_prediction"] = {
                "predicted_mirnas": [],
                "skipped_mirnas": list(pred.attrs.get("skipped_mirnas") or []),
                "columns": [],
            }
        return out

    def _predicted_mirna_matrix(self, adata) -> pd.DataFrame:
        """Cells × miRNAs matrix from ``predict()`` outputs."""
        uns = getattr(adata, "uns", None)
        meta = uns.get("mirna_prediction") if uns is not None else None
        raw_cols = None
        if isinstance(meta, dict) and "columns" in meta:
            raw_cols = meta["columns"]
        # After h5ad round-trip, uns lists are numpy arrays; ``arr or []`` is invalid.
        if raw_cols is None:
            cols = []
        else:
            cols = [str(c) for c in np.asarray(raw_cols).ravel().tolist()]
        if not cols:
            eligible = set(self.get_mirs())
            cols = [c for c in adata.obs.columns if c in eligible]
        if not cols:
            raise ValueError(
                "No predicted miRNAs in adata. Run predict() first, or pass an "
                "AnnData with obsm['X_mirna'] and uns['mirna_prediction']."
            )

        obsm = getattr(adata, "obsm", None)
        if obsm is not None and "X_mirna" in obsm:
            arr = np.asarray(obsm["X_mirna"], dtype=float)
            if arr.shape[1] == len(cols):
                return pd.DataFrame(
                    arr,
                    index=adata.obs_names.astype(str),
                    columns=cols,
                )
        present = [c for c in cols if c in adata.obs.columns]
        if not present:
            raise ValueError(
                "mirna_prediction metadata found but no matching obs/obsm columns."
            )
        return adata.obs[present].apply(pd.to_numeric, errors="coerce")

    def _prepare_k1_imputed_cells_x_genes(
        self,
        standardized_genes_x_cells: pd.DataFrame,
        *,
        knn_ref_path=None,
        knn_k: int = 5,
    ) -> pd.DataFrame:
        data_tpm = self._tpm(standardized_genes_x_cells, enforce_mrna_standard=False)
        data_tpm_imputed = self._knn_impute_log_tpm(
            data_tpm, knn_ref_path=knn_ref_path, knn_k=knn_k
        )
        return data_tpm_imputed.T

    def _prepare_knn_pseudobulk_cells_x_genes(
        self,
        *,
        standardized: pd.DataFrame,
        celltypes: pd.Series,
        K: int,
        n_hvg: int,
        n_pca: int,
        pca_coords: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Return cells × genes log2(TPM+1) of within-cluster KNN pseudobulks."""
        barcodes = standardized.columns.astype(str)
        out_counts = pd.DataFrame(
            np.nan,
            index=standardized.index,
            columns=barcodes,
            dtype=np.float64,
        )

        ct_series = celltypes.dropna()
        # Barcodes without a cluster label stay NaN in the output (no warning spam).

        for cell_type in ct_series.unique():
            type_barcodes = [
                bc for bc in ct_series.index[ct_series == cell_type].astype(str)
                if bc in standardized.columns
            ]
            if not type_barcodes:
                continue
            n_cells = len(type_barcodes)
            if n_cells < K:
                continue

            counts = standardized[type_barcodes].values
            if pca_coords is not None:
                emb = pca_coords.reindex(type_barcodes)
                if emb.isna().any().any():
                    raise ValueError(
                        f"PCA coordinates missing for some cells in '{cell_type}'."
                    )
                neighbor_idx = self._knn_neighbor_indices_from_embedding(
                    emb.to_numpy(dtype=np.float32), K=K
                )
            else:
                neighbor_idx = self._knn_neighbor_indices(
                    counts, K=K, n_hvg=n_hvg, n_pca=n_pca
                )
            pb = self._sum_pseudobulk_counts(counts, neighbor_idx)
            out_counts.loc[:, type_barcodes] = pb

        # TPM only on columns that received pseudobulk counts
        valid_cols = [c for c in out_counts.columns if out_counts[c].notna().any()]
        if not valid_cols:
            return pd.DataFrame(
                np.nan,
                index=barcodes,
                columns=self.standard_mrna,
                dtype=float,
            )
        tpm = self._tpm(out_counts[valid_cols].fillna(0.0), enforce_mrna_standard=False)
        cells_x_genes = tpm.T
        # Reindex to all barcodes (NaN rows for skipped)
        return cells_x_genes.reindex(barcodes)

    # ------------------------------------------------------------------
    # Robustness gating
    # ------------------------------------------------------------------

    @staticmethod
    def _load_sc_features(path: Path) -> dict[str, list[str]]:
        if not path.is_file():
            raise FileNotFoundError(
                f"sc_features.json not found: {path}. "
                "Expected final_train_test_inference/sc_features.json."
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): list(v) for k, v in raw.items()}

    def _sc_panel_for_mir(self, mir: str) -> list[str]:
        """SC genes from ``sc_features.json`` that are in this miRNA's model panel."""
        model_feats = list(self._target_info[mir]["features"])
        sc_set = set(self._sc_features.get(mir) or [])
        if not sc_set:
            raise KeyError(f"{mir!r} missing from sc_features.json")
        return [g for g in model_feats if g in sc_set]

    @staticmethod
    def _load_robustness_config(path: Path) -> tuple[dict, dict[str, dict]]:
        if not path.is_file():
            raise FileNotFoundError(
                f"robustness_config.json not found: {path}. "
                "Expected ../robustness/results/robustness_config.json "
                "or inference/robustness_config.json."
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        targets = {str(k): dict(v or {}) for k, v in (raw.get("targets") or {}).items()}
        meta = {k: v for k, v in raw.items() if k != "targets"}
        return meta, targets

    def _robustness_uses_fraction_gate(self) -> bool:
        if self._robustness_version >= 4:
            return False
        if self._robustness_version >= 3:
            return True
        return any(
            info.get("max_absent_frac") is not None
            for info in self._robustness_targets.values()
        )

    def _robustness_results_dir(self) -> Path:
        return self._robustness_config_path.resolve().parent

    def _robustness_weight_search_roots(self) -> list[Path]:
        """Directories that may contain ``feature_weights/`` (config may live in inference/)."""
        roots = [self._robustness_results_dir()]
        canonical = (self._base_dir.parent / "robustness" / "results").resolve()
        if canonical not in {r.resolve() for r in roots}:
            roots.append(canonical)
        return roots

    def _resolve_weights_csv_path(self, mir: str) -> Path | None:
        info = self._robustness_targets.get(mir) or {}
        explicit = info.get("weights_path")
        if explicit:
            p = Path(str(explicit))
            if p.is_file():
                return p
        wfile = info.get("weights_file")
        if not wfile:
            return None
        rel_dir = str(self._robustness_meta.get("weights_dir") or "feature_weights")
        for root in self._robustness_weight_search_roots():
            path = root / rel_dir / str(wfile)
            if path.is_file():
                return path
        return None

    @staticmethod
    def _robustness_status_blocks_gate(status: str | None) -> bool:
        return status in ("pending", "failed")

    def _robustness_gate_ready(self, mir: str) -> bool:
        info = self._robustness_targets.get(mir) or {}
        if self._robustness_status_blocks_gate(str(info.get("status") or "")):
            return False
        if self._robustness_version >= 4:
            return self._importance_budget_for_mir(mir) is not None
        if self._robustness_uses_fraction_gate():
            return self._max_absent_frac_for_mir(mir) is not None
        return bool(self._minimal_features.get(mir))

    def _robustness_gate_block_reason(self, mir: str) -> str:
        info = self._robustness_targets.get(mir) or {}
        st = str(info.get("status") or "")
        if st == "pending":
            return "pending_robustness"
        if st == "failed":
            return "failed_robustness"
        if self._robustness_version >= 4 and self._importance_budget_for_mir(mir) is None:
            return "no_robustness_limit"
        return "no_robustness_limit"

    def _gene_weights_for_mir(self, mir: str) -> dict[str, float] | None:
        if mir in self._gene_weights_cache:
            return self._gene_weights_cache[mir]
        path = self._resolve_weights_csv_path(mir)
        if path is None:
            return None
        df = pd.read_csv(path)
        if "gene" not in df.columns or "weight" not in df.columns:
            return None
        wmap = {
            self._normalize_ensg(g): float(v)
            for g, v in zip(df["gene"].astype(str), df["weight"].astype(float))
        }
        self._gene_weights_cache[mir] = wmap
        return wmap

    def _importance_budget_for_mir(self, mir: str) -> float | None:
        info = self._robustness_targets.get(mir) or {}
        if self._robustness_status_blocks_gate(str(info.get("status") or "")):
            return None
        val = info.get("importance_budget")
        if val is None:
            return None
        return float(val)

    def _absent_importance_for_panel(
        self,
        measured_ensg_genes_x_cells: pd.DataFrame,
        panel: list[str],
        mir: str,
    ) -> tuple[float, set[str]]:
        stats = self._absent_feature_stats(measured_ensg_genes_x_cells, panel)
        panel_n = [self._normalize_ensg(g) for g in panel]
        present = set(map(self._normalize_ensg, measured_ensg_genes_x_cells.index.astype(str)))
        nz = (measured_ensg_genes_x_cells != 0).any(axis=1)
        nonzero = {
            self._normalize_ensg(g) for g, flag in nz.items() if bool(flag)
        }
        absent_set = {g for g in panel_n if g not in present or g not in nonzero}
        wmap = self._gene_weights_for_mir(mir) or {}
        w_absent = sum(wmap.get(g, 0.0) for g in absent_set)
        panel_set = set(panel_n)
        unknown = [g for g in absent_set if g not in wmap and g in panel_set]
        if unknown and wmap:
            mean_w = sum(wmap.values()) / len(wmap)
            w_absent += len(unknown) * mean_w
        return float(w_absent), absent_set

    def _max_absent_frac_for_mir(self, mir: str) -> float | None:
        info = self._robustness_targets.get(mir) or {}
        if info.get("status") == "pending":
            return None
        val = info.get("max_absent_frac")
        if val is None:
            return None
        return float(val)

    def _adata_gene_labels(self, var: pd.DataFrame, gene_labels) -> list[str]:
        """Per gene: ENSG from ``var['gene_ids']`` when it is one, else the var_names label."""
        labels = [str(g) for g in gene_labels]
        if "gene_ids" not in var.columns:
            return labels
        ids = var["gene_ids"].astype(object).tolist()
        if len(ids) != len(labels):
            return labels
        return [
            str(i) if self._looks_like_ens_id(i) else label
            for i, label in zip(ids, labels)
        ]

    def _measured_ensg_from_adata(self, adata, mapping_path=None) -> pd.DataFrame:
        """Raw counts from AnnData → genes×cells ENSG matrix (no zero-fill)."""
        counts_matrix, gene_labels, source = self._resolve_adata_counts(adata)
        obs_names = np.asarray(adata.obs_names).astype(str)
        var = adata.raw.var if source == "raw" else adata.var
        gene_labels = self._adata_gene_labels(var, gene_labels)
        expression = _to_dense_float_df(
            counts_matrix, index=obs_names, columns=gene_labels
        )
        if expression.columns.duplicated().any():
            expression = expression.T.groupby(level=0).sum().T
        return self._expression_to_ensg_counts(expression, mapping_path=mapping_path)

    @staticmethod
    def _absent_feature_stats(
        measured_ensg_genes_x_cells: pd.DataFrame,
        features: list[str],
    ) -> dict:
        """Count missing / all-zero genes in a feature panel vs measured matrix."""
        mat = measured_ensg_genes_x_cells
        panel = [miRPredictor._normalize_ensg(g) for g in features]
        n_features = len(panel)
        if n_features == 0:
            return {
                "n_features": 0,
                "n_missing": 0,
                "n_all_zero": 0,
                "n_present_nonzero": 0,
                "n_absent": 0,
                "pct_absent": float("nan"),
            }
        present = set(map(miRPredictor._normalize_ensg, mat.index.astype(str)))
        nz_series = (mat != 0).any(axis=1)
        nonzero = {
            miRPredictor._normalize_ensg(g)
            for g, flag in nz_series.items()
            if bool(flag)
        }
        missing = [g for g in panel if g not in present]
        all_zero = [g for g in panel if g in present and g not in nonzero]
        n_missing = len(missing)
        n_all_zero = len(all_zero)
        n_absent = n_missing + n_all_zero
        n_present_nonzero = n_features - n_absent
        pct_absent = 100.0 * n_absent / n_features
        return {
            "n_features": n_features,
            "n_missing": n_missing,
            "n_all_zero": n_all_zero,
            "n_present_nonzero": n_present_nonzero,
            "n_absent": n_absent,
            "pct_absent": pct_absent,
        }

    def _filter_by_robustness(
        self,
        measured_ensg_genes_x_cells: pd.DataFrame,
        mirnas: list[str],
    ) -> tuple[list[str], list[str], dict[str, dict]]:
        """Gate miRNAs using robustness config (v3 fraction or legacy gene list).

        ``measured_ensg_genes_x_cells`` must be genes × cells with ENSG index from the
        input assay (symbol→ENSG mapped if needed), *without* zero-filling absent genes.

        v4+: sum of LOO weights over absent SC genes ``<= importance_budget``.
        v3: absent fraction of SC panel ``<= max_absent_frac``.
        Legacy v1: every gene in ``minimal_features`` must be present and non-zero.
        """
        if self._robustness_version >= 4:
            return self._filter_by_robustness_budget(measured_ensg_genes_x_cells, mirnas)
        if self._robustness_uses_fraction_gate():
            return self._filter_by_robustness_fraction(measured_ensg_genes_x_cells, mirnas)
        return self._filter_by_robustness_minimal_list(measured_ensg_genes_x_cells, mirnas)

    def _filter_by_robustness_budget(
        self,
        measured_ensg_genes_x_cells: pd.DataFrame,
        mirnas: list[str],
    ) -> tuple[list[str], list[str], dict[str, dict]]:
        ok: list[str] = []
        skipped: list[str] = []
        detail: dict[str, dict] = {}
        for mir in mirnas:
            info = self._robustness_targets.get(mir) or {}
            st = str(info.get("status") or "")
            if st == "pending":
                skipped.append(mir)
                detail[mir] = {"reason": "pending_robustness"}
                continue
            if st == "failed":
                skipped.append(mir)
                detail[mir] = {"reason": "failed_robustness", "error": info.get("error")}
                continue
            budget = self._importance_budget_for_mir(mir)
            if budget is None:
                skipped.append(mir)
                detail[mir] = {"reason": "no_robustness_limit"}
                continue
            if self._gene_weights_for_mir(mir) is None:
                skipped.append(mir)
                detail[mir] = {"reason": "missing_gene_weights"}
                continue
            panel = self._sc_panel_for_mir(mir)
            stats = self._absent_feature_stats(measured_ensg_genes_x_cells, panel)
            n_feat = stats["n_features"]
            if n_feat == 0:
                skipped.append(mir)
                detail[mir] = {
                    "reason": "empty_sc_panel",
                    "importance_budget": budget,
                }
                continue
            w_absent, _ = self._absent_importance_for_panel(
                measured_ensg_genes_x_cells, panel, mir
            )
            if w_absent > budget:
                skipped.append(mir)
                detail[mir] = {
                    "reason": "exceeds_importance_budget",
                    "importance_budget": budget,
                    "absent_importance": w_absent,
                    "pct_absent": stats["pct_absent"],
                    "n_absent": stats["n_absent"],
                    "n_sc_features": n_feat,
                }
            else:
                ok.append(mir)
        return ok, skipped, detail

    def _filter_by_robustness_fraction(
        self,
        measured_ensg_genes_x_cells: pd.DataFrame,
        mirnas: list[str],
    ) -> tuple[list[str], list[str], dict[str, dict]]:
        mat = measured_ensg_genes_x_cells
        ok: list[str] = []
        skipped: list[str] = []
        detail: dict[str, dict] = {}
        for mir in mirnas:
            info = self._robustness_targets.get(mir) or {}
            if info.get("status") == "pending":
                skipped.append(mir)
                detail[mir] = {"reason": "pending_robustness"}
                continue
            max_af = self._max_absent_frac_for_mir(mir)
            if max_af is None:
                skipped.append(mir)
                detail[mir] = {"reason": "no_robustness_limit"}
                continue
            panel = self._sc_panel_for_mir(mir)
            stats = self._absent_feature_stats(mat, panel)
            n_feat = stats["n_features"]
            if n_feat == 0:
                skipped.append(mir)
                detail[mir] = {
                    "reason": "empty_sc_panel",
                    "max_absent_frac": max_af,
                    "pct_absent": float("nan"),
                }
                continue
            absent_frac = stats["n_absent"] / n_feat
            pct_absent = stats["pct_absent"]
            if absent_frac > max_af:
                skipped.append(mir)
                detail[mir] = {
                    "reason": "exceeds_max_absent_frac",
                    "max_absent_frac": max_af,
                    "absent_frac": absent_frac,
                    "pct_absent": pct_absent,
                    "n_absent": stats["n_absent"],
                    "n_sc_features": n_feat,
                    "n_missing": stats["n_missing"],
                    "n_all_zero": stats["n_all_zero"],
                }
            else:
                ok.append(mir)
        return ok, skipped, detail

    def _filter_by_robustness_minimal_list(
        self,
        measured_ensg_genes_x_cells: pd.DataFrame,
        mirnas: list[str],
    ) -> tuple[list[str], list[str], dict[str, dict]]:
        mat = measured_ensg_genes_x_cells
        present = set(map(self._normalize_ensg, mat.index.astype(str)))
        nz_series = (mat != 0).any(axis=1)
        nonzero = {self._normalize_ensg(g) for g, flag in nz_series.items() if bool(flag)}

        ok: list[str] = []
        skipped: list[str] = []
        detail: dict[str, dict] = {}
        for mir in mirnas:
            minimal_raw = self._minimal_features.get(mir) or []
            minimal = [self._normalize_ensg(g) for g in minimal_raw]
            if not minimal:
                skipped.append(mir)
                detail[mir] = {"missing": [], "all_zero": [], "reason": "no_minimal_features"}
                continue
            missing = [g for g in minimal if g not in present]
            all_zero = [g for g in minimal if g in present and g not in nonzero]
            if missing or all_zero:
                skipped.append(mir)
                detail[mir] = {"missing": missing, "all_zero": all_zero}
            else:
                ok.append(mir)
        return ok, skipped, detail

    def _resolve_mirna_subset(self, mirnas: list[str] | None) -> list[str]:
        if mirnas is None:
            return list(self._available_mirnas)
        return self._validate_mirna_targets(mirnas)

    # ------------------------------------------------------------------
    # Private preprocessing (TPM / prepare_input / mapping)
    # ------------------------------------------------------------------

    def _symbol_to_ensg_map(self, mapping_path=None) -> dict[str, str]:
        """Gene symbol → ENSG from the mapping table (cached per path)."""
        path = resolve_gene_mapping_path(mapping_path)
        cache = self.__dict__.setdefault("_symbol_map_cache", {})
        if path not in cache:
            mapping = pd.read_csv(path).dropna(subset=["feature_name", "feature_id"])
            mapping = mapping.drop_duplicates(subset=["feature_name"])
            cache[path] = dict(
                zip(mapping["feature_name"].astype(str), mapping["feature_id"].astype(str))
            )
        return cache[path]

    def _detect_gene_axis(self, data):
        ens_map = self._symbol_to_ensg_map()
        known = set(ens_map) | set(ens_map.values())

        def hits(labels) -> int:
            return sum(
                1
                for g in labels
                if isinstance(g, str) and (g in known or self._normalize_ensg(g) in known)
            )

        index_hits = hits(data.index)
        col_hits = hits(data.columns)
        if index_hits == 0 and col_hits == 0:
            raise ValueError("Genes were not found neither in columns nor in index")
        return "index" if index_hits > col_hits else "columns"

    @staticmethod
    def _looks_like_ens_id(value):
        return isinstance(value, str) and value.startswith("ENSG")

    def _harmonize_to_ensg(self, df: pd.DataFrame, mapping_path=None) -> pd.DataFrame:
        """genes×cells with any mix of ENSG IDs and symbols → ENSG index.

        Each label is resolved on its own: ENSG IDs are kept (version suffix
        stripped), symbols are looked up in the mapping table, anything else is
        dropped. When several rows resolve to the same ENSG, a row that was
        labelled with the ENSG directly wins; otherwise the first row is kept.
        The mapping summary is stored in ``attrs['gene_mapping']``.
        """
        ens_map = self._symbol_to_ensg_map(mapping_path)
        targets: list[str | None] = []
        sources: list[str] = []
        for label in df.index:
            if self._looks_like_ens_id(label):
                targets.append(self._normalize_ensg(label))
                sources.append("ensembl")
            elif isinstance(label, str) and label in ens_map:
                targets.append(self._normalize_ensg(ens_map[label]))
                sources.append("symbol")
            else:
                targets.append(None)
                sources.append("unmapped")

        target_arr = np.array(targets, dtype=object)
        src = np.array(sources)
        mapped = src != "unmapped"
        order = np.lexsort((np.arange(len(src)), src != "ensembl"))
        order = order[mapped[order]]
        first = ~pd.Index(target_arr[order]).duplicated()
        chosen = np.sort(order[first])

        out = df.iloc[chosen].copy()
        out.index = pd.Index(target_arr[chosen].astype(str))
        unmapped = [str(g) for g, s in zip(df.index, sources) if s == "unmapped"]
        out.attrs["gene_mapping"] = {
            "n_input_genes": int(len(df)),
            "n_ensembl_labels": int((src == "ensembl").sum()),
            "n_symbol_mapped": int((src == "symbol").sum()),
            "n_unmapped": len(unmapped),
            "unmapped_examples": unmapped[:5],
            "n_duplicates_dropped": int(mapped.sum() - len(chosen)),
        }
        return out

    def _sc_panel_union(self) -> set[str]:
        """Union of SC panels over eligible miRNAs (genes the robustness gate checks)."""
        if getattr(self, "_sc_union_cache", None) is None:
            union: set[str] = set()
            for mir in self._available_mirnas:
                try:
                    union.update(self._sc_panel_for_mir(mir))
                except KeyError:
                    continue
            self._sc_union_cache = union
        return self._sc_union_cache

    def _report_gene_mapping(self, report: dict, *, verbose: bool = True) -> None:
        """Print the mapping summary and warn when panel coverage looks like a naming problem."""
        if not report:
            return
        sc_cov = report.get("sc_panel_coverage")
        model_cov = report.get("model_gene_coverage")
        if verbose:
            print(
                "Gene mapping: "
                f"{report['n_ensembl_labels']} ENSG labels, "
                f"{report['n_symbol_mapped']} symbols mapped, "
                f"{report['n_unmapped']} unrecognised"
                + (f"; SC panel coverage {100 * sc_cov:.1f}%" if sc_cov is not None else "")
            )
        if sc_cov is not None and sc_cov < _LOW_PANEL_COVERAGE:
            warnings.warn(
                f"Only {100 * sc_cov:.1f}% of the SC panel genes "
                f"({100 * (model_cov or 0):.1f}% of all model genes) were found after "
                f"mapping gene labels to ENSG ({report['n_unmapped']} of "
                f"{report['n_input_genes']} labels unrecognised, e.g. "
                f"{report['unmapped_examples']}). Most miRNAs will be blocked by the "
                "robustness gate. Check that genes are human Ensembl IDs or HGNC "
                "symbols, or pass var['gene_ids'] / mapping_path.",
                UserWarning,
                stacklevel=3,
            )

    def _standardize_mrna(self, data):
        df = data.copy(deep=True)
        gene_axis = self._detect_gene_axis(df)
        if gene_axis == "columns":
            gene_cols = [col for col in df.columns if col in self.standard_mrna_set]
            df = df[gene_cols].T
        else:
            gene_rows = [idx for idx in df.index if idx in self.standard_mrna_set]
            df = df.loc[gene_rows]
        df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        df = df.loc[~df.index.duplicated(keep="first")]
        missing_genes = list(self.standard_mrna_set - set(df.index))
        if missing_genes:
            missing_df = pd.DataFrame(0.0, index=missing_genes, columns=df.columns)
            df = pd.concat([df, missing_df], axis=0)
        return df.reindex(self.standard_mrna, axis=0, fill_value=0.0)

    def _prepare_input(self, data, mapping_path=None):
        return self._standardize_mrna(
            self._expression_to_ensg_counts(data, mapping_path=mapping_path)
        )

    def _tpm(self, data, log=True, enforce_mrna_standard=True):
        df = data.copy(deep=True)
        if enforce_mrna_standard:
            df = self._standardize_mrna(df)
        else:
            df = df.loc[~df.index.duplicated(keep="first")]

        share = sorted(list(set(df.index) & set(self.gene_lengths["gene_id"])))
        if len(share) == 0:
            raise ValueError("Could not find gene lengths for any genes in the matrix.")

        df_filtered = df.loc[share].copy()
        gene_lengths_filtered = self.gene_lengths[
            self.gene_lengths["gene_id"].isin(share)
        ].set_index("gene_id")["gene_length_kb"]

        rpk = df_filtered.div(gene_lengths_filtered, axis=0)
        library_sizes = rpk.sum(axis=0)
        tpm = rpk.div(library_sizes, axis=1) * 1e6
        tpm = tpm.fillna(0.0)
        if log:
            return np.log2(tpm + 1)
        return tpm

    def _predict_stack(
        self,
        data_tpm_cells_x_genes: pd.DataFrame,
        mirnas=None,
        show_missing_report=False,
        on_mirna=None,
    ) -> pd.DataFrame:
        """Stack inference on log2(TPM+1) matrix (cells × ENSG)."""
        if mirnas is None:
            mirnas = self._available_mirnas
        else:
            mirnas = self._validate_mirna_targets(mirnas)

        df = data_tpm_cells_x_genes.copy(deep=True)
        # Drop all-NaN rows (cells skipped by pseudobulk) before numeric fill
        valid_mask = df.notna().any(axis=1)
        df_valid = df.loc[valid_mask].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        out = pd.DataFrame(np.nan, index=df.index, columns=list(mirnas), dtype=float)
        if df_valid.shape[0] == 0:
            if on_mirna is not None:
                for m in mirnas:
                    on_mirna(m)
            return out
        if show_missing_report:
            missing = set(self.standard_mrna) - set(df_valid.columns)
            if missing:
                print(f"Note: {len(missing)} standard genes absent from input (filled with 0).")
        df_valid = df_valid.reindex(columns=self.standard_mrna, fill_value=0.0)
        predictor = self._get_predictor()
        pred_valid = predictor.predict_many(df_valid, mirnas, on_mirna=on_mirna)
        out.loc[pred_valid.index, pred_valid.columns] = pred_valid.to_numpy()
        return out

    # ------------------------------------------------------------------
    # KNN impute (K1)
    # ------------------------------------------------------------------

    def load_knn_reference(self, path=None):
        path = Path(path or DEFAULT_KNN_REF_PATH)
        if self._knn_ref is not None and self._knn_ref_path == path:
            return self._knn_ref
        if not path.is_file():
            raise FileNotFoundError(f"KNN reference not found: {path}")
        if path.suffix == ".parquet":
            ref = pd.read_parquet(path)
        else:
            ref = pd.read_csv(path, index_col=0)
        ref = _auto_orient_cells_by_genes(ref)
        ref = ref.reindex(columns=self.standard_mrna, fill_value=0.0)
        ref = ref.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        self._knn_ref = ref
        self._knn_ref_path = path
        return ref

    def _knn_impute_log_tpm(self, data_tpm, knn_ref_path=None, knn_k=5):
        ref = self.load_knn_reference(path=knn_ref_path)
        k = min(knn_k, max(1, ref.shape[0] - 1))
        X_query = data_tpm.T.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        X_imputed = align_and_knn_impute(
            X_query=X_query,
            required_cols=self.standard_mrna,
            X_ref_knn=ref,
            n_neighbors=k,
        )
        return X_imputed.T.reindex(index=data_tpm.index, columns=data_tpm.columns)

    # ------------------------------------------------------------------
    # Input loaders
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_pseudobulk_k(K):
        if K in ALLOWED_PSEUDOBULK_K:
            return
        allowed = ", ".join(str(k) for k in sorted(ALLOWED_PSEUDOBULK_K))
        raise ValueError(f"K must be one of {{{allowed}}}. Got K={K}.")

    def _validate_mirna_targets(self, mirnas):
        requested = list(mirnas)
        if not requested:
            raise ValueError("mirnas must be a non-empty list of miRNA names.")
        unknown = sorted(set(requested) - set(self._available_mirnas))
        if unknown:
            raise ValueError(f"Unknown miRNAs (not in eligible list): {unknown}")
        return requested

    @staticmethod
    def _load_raw_input(data) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            df = data.copy(deep=True)
        elif isinstance(data, (str, Path)):
            path = Path(data)
            if not path.is_file():
                raise FileNotFoundError(f"Input file not found: {path}")
            suffix = path.suffix.lower()
            if suffix == ".parquet":
                df = pd.read_parquet(path)
            elif suffix == ".csv":
                df = pd.read_csv(path)
            else:
                raise ValueError(
                    f"Unsupported input format {suffix!r}. Expected .csv or .parquet."
                )
        else:
            raise TypeError("data must be a pandas DataFrame or a path to .csv / .parquet")
        if "barcode" in df.columns:
            df = df.set_index("barcode", drop=True)
        return df

    def _split_expression_and_celltype(
        self,
        data: pd.DataFrame,
        celltype_col: str | None = None,
        sample_col: str | None = None,
        *,
        n_hvg: int = 2000,
        n_pca: int = 30,
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
        """(cells × genes counts, cluster labels, sample labels or None)."""
        df = data.copy(deep=True)
        samples = None
        if sample_col is not None:
            samples = self._resolve_samples(df, sample_col)
            df = df.drop(columns=[sample_col])
        col = celltype_col or self._find_celltype_column(df.columns)
        if col is not None and col not in df.columns:
            raise ValueError(f"Column '{col}' not found in input.")
        if col is not None:
            celltypes = df[col].copy()
            expression = df.drop(columns=[col])
            celltypes.index = expression.index.astype(str)
            celltypes.name = col
            return expression, celltypes, samples
        cells_x_genes = df if self._detect_gene_axis(df) == "columns" else df.T
        counts = cells_x_genes.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        celltypes = self._auto_cluster(
            counts.index.astype(str), counts=counts.to_numpy(dtype=np.float32),
            n_hvg=n_hvg, n_pca=n_pca,
        )
        return df, celltypes, samples

    def _auto_cluster(
        self,
        obs_names,
        *,
        counts=None,
        embedding: np.ndarray | None = None,
        embedding_name: str = "computed_pca",
        n_hvg: int = 2000,
        n_pca: int = 30,
    ) -> pd.Series:
        """Leiden clusters (resolution ``AUTO_CLUSTER_RESOLUTION``) when no cluster column exists.

        ``embedding`` (cells × dims) is used as is; otherwise ``counts`` (cells × genes)
        go through normalize_total → log1p → HVG → PCA.
        """
        try:
            import anndata as ad
            import scanpy as sc
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "No cell-type / cluster column found and scanpy (with leidenalg) is not "
                "installed for automatic clustering. Pass groupby=<obs column> or install "
                "scanpy + leidenalg."
            ) from exc

        obs = pd.DataFrame(index=pd.Index(np.asarray(obs_names).astype(str)))
        if embedding is not None:
            tmp = ad.AnnData(obs=obs)
            tmp.obsm["X_rep"] = np.asarray(embedding, dtype=np.float32)
        else:
            import scipy.sparse as sp

            x = sp.csr_matrix(counts, dtype=np.float32)
            tmp = ad.AnnData(X=x, obs=obs)
            sc.pp.normalize_total(tmp, target_sum=1e4)
            sc.pp.log1p(tmp)
            sc.pp.highly_variable_genes(tmp, n_top_genes=min(n_hvg, tmp.n_vars), subset=True)
            n_comps = max(1, min(n_pca, tmp.n_vars - 1, tmp.n_obs - 1))
            sc.pp.pca(tmp, n_comps=n_comps, random_state=0)
            tmp.obsm["X_rep"] = tmp.obsm["X_pca"]
        sc.pp.neighbors(tmp, use_rep="X_rep", random_state=0)
        try:
            sc.tl.leiden(tmp, resolution=AUTO_CLUSTER_RESOLUTION, key_added="leiden",
                         flavor="igraph", n_iterations=2, directed=False, random_state=0)
        except TypeError:  # scanpy < 1.10 has no ``flavor``
            sc.tl.leiden(tmp, resolution=AUTO_CLUSTER_RESOLUTION, key_added="leiden",
                         random_state=0)
        labels = tmp.obs["leiden"].astype(str)
        labels.name = AUTO_CLUSTER_KEY
        labels.attrs["embedding"] = embedding_name
        print(
            f"No cell-type / cluster column found: Leiden (resolution "
            f"{AUTO_CLUSTER_RESOLUTION}) on {embedding_name} -> {labels.nunique()} clusters"
            f" (stored as {AUTO_CLUSTER_KEY!r})."
        )
        return labels

    @staticmethod
    def _find_celltype_column(columns) -> str | None:
        cols = list(columns)
        for name in _CELLTYPE_CANDIDATES:
            if name in cols:
                return name
        for name in _CLUSTER_FALLBACK:
            if name in cols:
                return name
        # case-insensitive
        lower = {str(c).lower(): c for c in cols}
        for name in [n.lower() for n in _CELLTYPE_CANDIDATES + _CLUSTER_FALLBACK]:
            if name in lower:
                return lower[name]
        return None

    def _extract_from_adata(
        self,
        adata,
        *,
        groupby: str | None = None,
        embedding_key: str | bool | None = None,
        embedding_dims: int | None = None,
        n_hvg: int = 2000,
        n_pca: int = 30,
    ):
        """Return (cells×genes counts DF, celltype Series, embedding DataFrame or None)."""
        counts_matrix, gene_labels, source = self._resolve_adata_counts(adata)
        obs_names = np.asarray(adata.obs_names).astype(str)

        var = adata.raw.var if source == "raw" else adata.var
        gene_labels = self._adata_gene_labels(var, gene_labels)

        expression = _to_dense_float_df(counts_matrix, index=obs_names, columns=gene_labels)
        if expression.columns.duplicated().any():
            expression = expression.T.groupby(level=0).sum().T

        celltypes = self._resolve_adata_clusters(adata, groupby=groupby, n_hvg=n_hvg, n_pca=n_pca)
        pca_coords = self._resolve_adata_pca(
            adata, embedding_key=embedding_key, embedding_dims=embedding_dims
        )
        return expression, celltypes, pca_coords

    def _resolve_adata_counts(self, adata):
        candidates = []
        # User-specified search order: X → raw → layers['counts']
        candidates.append(("adata.X", adata.X, "X"))
        if getattr(adata, "raw", None) is not None and adata.raw is not None:
            candidates.append(("adata.raw.X", adata.raw.X, "raw"))
        layers = getattr(adata, "layers", None) or {}
        if "counts" in layers:
            candidates.append(("adata.layers['counts']", layers["counts"], "layers"))

        for label, matrix, source in candidates:
            if matrix is None:
                continue
            if _looks_like_integer_counts(matrix):
                return matrix, self._gene_labels_for_source(adata, source), source

        raise ValueError(
            "Raw counts not found: none of adata.X, adata.raw.X, or "
            "adata.layers['counts'] contain non-negative integer count data."
        )

    @staticmethod
    def _gene_labels_for_source(adata, source: str):
        if source == "raw":
            return np.asarray(adata.raw.var_names).astype(str)
        return np.asarray(adata.var_names).astype(str)

    def _resolve_adata_clusters(
        self, adata, groupby: str | None = None, *, n_hvg: int = 2000, n_pca: int = 30
    ) -> pd.Series:
        cols = list(adata.obs.columns)
        if groupby is not None:
            if groupby not in cols:
                raise KeyError(
                    f"groupby column {groupby!r} not in adata.obs. "
                    f"Available columns: {cols}"
                )
            s = adata.obs[groupby].copy()
            s.index = np.asarray(adata.obs_names).astype(str)
            s.name = groupby
            return s
        for name in _CELLTYPE_CANDIDATES:
            if name in cols:
                s = adata.obs[name].copy()
                s.index = np.asarray(adata.obs_names).astype(str)
                s.name = name
                return s
        lower = {str(c).lower(): c for c in cols}
        for name in [n.lower() for n in _CELLTYPE_CANDIDATES]:
            if name in lower:
                key = lower[name]
                s = adata.obs[key].copy()
                s.index = np.asarray(adata.obs_names).astype(str)
                s.name = key
                return s
        for name in _CLUSTER_FALLBACK:
            if name in cols:
                s = adata.obs[name].copy()
                s.index = np.asarray(adata.obs_names).astype(str)
                s.name = name
                return s
        if AUTO_CLUSTER_KEY in cols:
            s = adata.obs[AUTO_CLUSTER_KEY].astype(str)
            s.index = np.asarray(adata.obs_names).astype(str)
            s.name = AUTO_CLUSTER_KEY
            return s
        obsm = getattr(adata, "obsm", {})
        key = next((k for k in _INTEGRATED_CANDIDATES if k in obsm), None)
        if key is not None:
            return self._auto_cluster(
                adata.obs_names, embedding=np.asarray(obsm[key]), embedding_name=key
            )
        counts, _, _ = self._resolve_adata_counts(adata)
        return self._auto_cluster(adata.obs_names, counts=counts, n_hvg=n_hvg, n_pca=n_pca)

    def _resolve_adata_pca(
        self,
        adata,
        embedding_key: str | bool | None = None,
        embedding_dims: int | None = None,
    ) -> pd.DataFrame | None:
        """Embedding used for within-group KNN; ``None`` means compute PCA per group from counts."""
        if embedding_key is False:
            return None
        obsm = getattr(adata, "obsm", {})
        available = list(obsm.keys())
        if embedding_key is not None and embedding_key is not True:
            if embedding_key not in obsm:
                raise KeyError(
                    f"embedding_key {embedding_key!r} not in adata.obsm. "
                    f"Available keys: {available}"
                )
            key = str(embedding_key)
        else:
            key = next((k for k in _PCA_CANDIDATES if k in obsm), None)
            if key is None:
                print(
                    f"No {' / '.join(_PCA_CANDIDATES)} in adata.obsm: computing HVG + PCA "
                    "per sample × cluster group from counts."
                )
                return None

        arr = np.asarray(obsm[key], dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"adata.obsm[{key!r}] must be 2-D, got shape {arr.shape}")
        if embedding_dims is not None:
            if embedding_dims < 1:
                raise ValueError("embedding_dims must be >= 1")
            arr = arr[:, :embedding_dims]
        if not np.isfinite(arr).all():
            raise ValueError(f"adata.obsm[{key!r}] contains NaN/inf values")
        emb = pd.DataFrame(
            arr,
            index=np.asarray(adata.obs_names).astype(str),
            columns=[f"dim{i + 1}" for i in range(arr.shape[1])],
        )
        emb.attrs["obsm_key"] = key
        return emb

    # ------------------------------------------------------------------
    # KNN pseudobulk helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _log1p_cpm_for_knn(counts_gc):
        lib = counts_gc.sum(axis=0)
        lib = np.where(lib == 0, 1.0, lib)
        scaled = counts_gc / lib * 1e4
        return np.log1p(scaled)

    def _knn_neighbor_indices(self, counts_gc, K, n_hvg=2000, n_pca=30):
        try:
            from sklearn.decomposition import PCA
            from sklearn.neighbors import NearestNeighbors
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "scikit-learn is required for KNN pseudobulk (PCA + NearestNeighbors)."
            ) from exc

        n_cells = counts_gc.shape[1]
        if n_cells < K:
            raise ValueError(f"Need at least K={K} cells, got {n_cells}.")

        x = self._log1p_cpm_for_knn(counts_gc)
        variances = np.var(x, axis=1)
        n_hvg_eff = min(n_hvg, x.shape[0])
        top_idx = np.argpartition(variances, -n_hvg_eff)[-n_hvg_eff:]
        x_hvg = x[top_idx, :]
        n_components = max(1, min(n_pca, x_hvg.shape[0], n_cells))
        emb = PCA(n_components=n_components, random_state=0).fit_transform(x_hvg.T)
        return self._knn_neighbor_indices_from_embedding(emb, K=K)

    @staticmethod
    def _knn_neighbor_indices_from_embedding(emb: np.ndarray, K: int) -> np.ndarray:
        try:
            from sklearn.neighbors import NearestNeighbors
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "scikit-learn is required for KNN pseudobulk (NearestNeighbors)."
            ) from exc
        n_cells = emb.shape[0]
        if n_cells < K:
            raise ValueError(f"Need at least K={K} cells, got {n_cells}.")
        nn = NearestNeighbors(n_neighbors=K, metric="euclidean")
        nn.fit(emb)
        _, indices = nn.kneighbors(emb, return_distance=True)
        return indices.astype(np.intp)

    @staticmethod
    def _sum_pseudobulk_counts(counts_gc, neighbor_indices):
        n_genes, n_cells = counts_gc.shape
        out = np.zeros((n_genes, n_cells), dtype=np.float64)
        for anchor in range(n_cells):
            out[:, anchor] = counts_gc[:, neighbor_indices[anchor]].sum(axis=1)
        return out


 