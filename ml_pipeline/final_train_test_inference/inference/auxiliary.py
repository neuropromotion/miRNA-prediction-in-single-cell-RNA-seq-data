import scanpy as sc
import matplotlib.pyplot as plt 
import numpy as np
import pandas as pd 
import seaborn as sns
from scipy.stats import mannwhitneyu, ks_2samp
from matplotlib.lines import Line2D


def plot_umap(adata, color='CellType'):
    sc.pl.umap(
    adata,
    color=color,
    legend_loc="on data",
    size=50,
    alpha=1,
    frameon=False,
    show=False,
    add_outline=True,
    outline_width=(0.2, 0.1),
    )
    
def paired_umap(rcc_adata, healthy_adata):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    sc.pl.umap(
        rcc_adata,
        color="CellType",
        legend_loc="on data",
        size=50,
        alpha=1,
        frameon=False,
        ax=axes[0],
        show=False,
        add_outline=True,
        outline_width=(0.2, 0.1),
    )
    
    axes[0].set_title(f"RCC: {rcc_adata.shape[0]} cells")
    
    sc.pl.umap(
        healthy_adata,
        color="CellType",
        legend_loc="on data",
        size=50,
        alpha=1,
        frameon=False,
        ax=axes[1],
        show=False,
        add_outline=True,
        outline_width=(0.2, 0.1)
    )
    
    axes[1].set_title(f"Healthy: {healthy_adata.shape[0]} cells")
    
    plt.tight_layout()
    plt.show()


def plot_dotplot(adata, n_genes=5, rcc=True, cmap='viridis'):

    if "CellType" not in adata.obs.columns:
        raise ValueError("'CellType' not found in adata.obs")

    if "rank_genes_groups" not in adata.uns:
        raise ValueError(
            "Run sc.tl.rank_genes_groups() first."
        )

    # Groups from rank_genes_groups
    groups = adata.uns["rank_genes_groups"]["names"].dtype.names

    # Top N genes for each CellType
    top_genes = {
        group: list(
            adata.uns["rank_genes_groups"]["names"][group][:n_genes]
        )
        for group in groups
    }

    # Dotplot

    if rcc:
        sc.pl.dotplot(
            adata,
            var_names=top_genes,
            groupby="CellType",
            standard_scale="var",
            dendrogram=False, 
            cmap=cmap
        )
    else:
        sc.pl.dotplot(
            adata,
            var_names=top_genes,
            groupby="CellType",
            standard_scale="var",
            dendrogram=False,
            use_raw=False,
            layer="log1p",
            cmap=cmap
        )
        



def plot_umap_expression(adata, mir, cluster_col = 'CellType', cmap="inferno", size=50, alpha=1):
    sc.pl.umap(
        adata,
        color=[cluster_col, mir],
        legend_loc="on data",
        size=size,
        alpha=alpha,
        title=["Cell types", mir],
        cmap=cmap,
        frameon=False,
        add_outline=True,
        outline_width=(0.2, 0.1),
    )


    
def plot_paired_umap_expression(rcc_adata, healthy_adata, mir, cmap="inferno", size=50, alpha=1):

    expr_rcc = rcc_adata.obs[mir].to_numpy(dtype=float)
    expr_healthy = healthy_adata.obs[mir].to_numpy(dtype=float)

    vmin = np.nanmin(
        np.concatenate([expr_rcc, expr_healthy])
    )

    vmax = np.nanmax(
        np.concatenate([expr_rcc, expr_healthy])
    )

    sc.pl.umap(
        rcc_adata,
        color=["CellType", mir],
        legend_loc="on data",
        size=size,
        alpha=alpha,
        title=["RCC cell types", mir],
        cmap=cmap,
        frameon=False,
        add_outline=True,
        outline_width=(0.2, 0.1),
        vmin=vmin,
        vmax=vmax,
    )

    sc.pl.umap(
        healthy_adata,
        color=["CellType", mir],
        legend_loc="on data",
        size=size,
        alpha=alpha,
        title=["Healthy renal cell types", mir],
        cmap=cmap,
        frameon=False,
        add_outline=True,
        outline_width=(0.2, 0.1),
        vmin=vmin,
        vmax=vmax,
    )
 

def cliffs_delta(x, y):
    """
    Calculate Cliff's delta.

    Positive value:
        x tends to have higher values than y.

    Negative value:
        x tends to have lower values than y.

    Value close to 0:
        distributions are similar.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    # Compare every x with every y
    diff = x[:, None] - y[None, :]

    delta = (
        np.sum(diff > 0) -
        np.sum(diff < 0)
    ) / (len(x) * len(y))

    return delta



def compare_expression(
    df1,
    df2,
    gene,
    cluster1_name="Malignant cells",
    cluster2_name="Proximal tubule cells",
    cluster1_color="#C44E52",
    cluster2_color="#4C72B0",
    pseudocount=1e-6,
    max_plot_cells=5000,
    random_state=42,
):
    """
    Compare predicted gene expression between two clusters.

    Statistics are calculated using all available cells.
    For large datasets, only a random subset of cells is used
    for visualization to reduce memory usage.

    Left:
        Violin plot

    Right:
        KDE density plot

    Statistics:
        - mean expression
        - median expression
        - percentage of expressing cells
        - log2 fold change based on mean expression
        - Mann–Whitney U test
        - Cliff's delta for cluster-level comparisons

    Parameters
    ----------
    df1 : pandas.DataFrame
        First expression dataframe.

    df2 : pandas.DataFrame
        Second expression dataframe.

    gene : str
        Gene to compare.

    cluster1_name : str, default="Malignant cells"
        Cell type / cluster name in df1.
        Use "all" to compare all cells in df1.

    cluster2_name : str, default="Proximal tubule cells"
        Cell type / cluster name in df2.
        If cluster1_name == "all", all cells in df2 are used.

    cluster1_color : str
        Color for the first group.

    cluster2_color : str
        Color for the second group.

    pseudocount : float
        Small value added when calculating log2FC.

    max_plot_cells : int, default=5000
        Maximum number of cells per group used for plotting.
        Statistics are always calculated using all cells.

    random_state : int, default=42
        Random seed used for visualization subsampling.

    Returns
    -------
    stats : dict
        Summary statistics and Mann–Whitney U test results.
    """

    # =====================================================
    # SELECT DATA
    # =====================================================

    if gene not in df1.columns:
        raise ValueError(
            f"Gene '{gene}' was not found in df1."
        )

    if gene not in df2.columns:
        raise ValueError(
            f"Gene '{gene}' was not found in df2."
        )

    # Compare all cells
    if cluster1_name == "all":

        cluster1 = df1[gene]
        cluster2 = df2[gene]

        cluster2_name = "all"

    # Compare specific cell types
    else:

        if "CellType" not in df1.columns:
            raise ValueError(
                "'CellType' column was not found in df1."
            )

        if "CellType" not in df2.columns:
            raise ValueError(
                "'CellType' column was not found in df2."
            )

        cluster1 = df1[
            df1["CellType"] == cluster1_name
        ][gene]

        cluster2 = df2[
            df2["CellType"] == cluster2_name
        ][gene]

    # =====================================================
    # LABELS
    # =====================================================

    # Keep intentional naming:
    # "Malignant all" / "Healthy all"
    if cluster1_name == cluster2_name:
        cluster1_name = "Malignant " + cluster1_name
        cluster2_name = "Healthy " + cluster2_name

    # =====================================================
    # PREPARE DATA
    # =====================================================

    cluster1 = np.asarray(
        cluster1,
        dtype=np.float64,
    )

    cluster2 = np.asarray(
        cluster2,
        dtype=np.float64,
    )

    # Remove NaN / inf
    cluster1 = cluster1[np.isfinite(cluster1)]
    cluster2 = cluster2[np.isfinite(cluster2)]

    if len(cluster1) == 0 or len(cluster2) == 0:
        raise ValueError(
            f"No valid expression values found for '{gene}' "
            f"in one or both groups."
        )

    # =====================================================
    # STATISTICS
    # =====================================================

    # Mann–Whitney U
    mw_stat, mw_p = mannwhitneyu(
        cluster1,
        cluster2,
        alternative="two-sided",
    )

    # Cliff's delta
    #
    # Do not calculate it for "all" comparisons because
    # very large cell numbers make pairwise calculations
    # extremely memory-intensive.
    is_all_comparison = (
        cluster1_name == "Malignant all"
        and cluster2_name == "Healthy all"
    )

    if is_all_comparison:
        delta = None
    else:
        delta = cliffs_delta(
            cluster1,
            cluster2,
        )

    # Mean
    mean1 = np.mean(cluster1)
    mean2 = np.mean(cluster2)

    # Median
    median1 = np.median(cluster1)
    median2 = np.median(cluster2)

    # Percentage of expressing cells
    pct_expr1 = np.mean(cluster1 > 0) * 100
    pct_expr2 = np.mean(cluster2 > 0) * 100

    # log2 fold change
    log2fc = np.log2(
        (mean1 + pseudocount)
        /
        (mean2 + pseudocount)
    )

    # =====================================================
    # SUBSAMPLE FOR VISUALIZATION ONLY
    # =====================================================

    rng = np.random.default_rng(random_state)

    if len(cluster1) > max_plot_cells:
        plot1 = rng.choice(
            cluster1,
            size=max_plot_cells,
            replace=False,
        )
    else:
        plot1 = cluster1

    if len(cluster2) > max_plot_cells:
        plot2 = rng.choice(
            cluster2,
            size=max_plot_cells,
            replace=False,
        )
    else:
        plot2 = cluster2

    # =====================================================
    # DATAFRAME FOR PLOTTING
    # =====================================================

    plot_df = pd.DataFrame({
        "expression": np.concatenate(
            [plot1, plot2]
        ),
        "cluster": (
            [cluster1_name] * len(plot1)
            +
            [cluster2_name] * len(plot2)
        ),
    })

    palette = {
        cluster1_name: cluster1_color,
        cluster2_name: cluster2_color,
    }

    # =====================================================
    # FIGURE
    # =====================================================

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    # =====================================================
    # LEFT: VIOLIN
    # =====================================================

    sns.violinplot(
        data=plot_df,
        x="cluster",
        y="expression",
        hue="cluster",
        palette=palette,
        inner="box",
        cut=0,
        legend=False,
        ax=axes[0],
    )

    axes[0].set_xlabel("")
    axes[0].set_ylabel(
        f"{gene} predicted expression"
    )
    axes[0].set_title(
        f"{gene}"
    )

    # =====================================================
    # RIGHT: KDE
    # =====================================================

    sns.kdeplot(
        data=plot_df,
        x="expression",
        hue="cluster",
        hue_order=[
            cluster1_name,
            cluster2_name,
        ],
        palette=palette,
        fill=True,
        common_norm=False,
        alpha=0.3,
        linewidth=2,
        ax=axes[1],
    )

    # Mean lines are based on ALL cells
    axes[1].axvline(
        mean1,
        color=cluster1_color,
        linestyle="--",
        linewidth=1.5,
    )

    axes[1].axvline(
        mean2,
        color=cluster2_color,
        linestyle="--",
        linewidth=1.5,
    )

    axes[1].set_xlabel(
        f"{gene} predicted expression"
    )
    axes[1].set_ylabel(
        "Density"
    )
    axes[1].set_title(
        "Expression distribution"
    )

    # =====================================================
    # STATISTICS TEXT
    # =====================================================

    if delta is None:
        delta_text = "N/A"
    else:
        delta_text = f"{delta:.2f}"

    stats_text = (
        f"{cluster1_name}: "
        f"mean = {mean1:.3f}, "
        f"median = {median1:.3f}, "
        f"expressing = {pct_expr1:.1f}%, "
        f"n = {len(cluster1)}\n"

        f"{cluster2_name}: "
        f"mean = {mean2:.3f}, "
        f"median = {median2:.3f}, "
        f"expressing = {pct_expr2:.1f}%, "
        f"n = {len(cluster2)}\n"

        f"MW p = {mw_p:.2e}  |  "
        f"log₂FC = {log2fc:.2f}  |  "
        f"Cliff's delta = {delta_text}"
    )

    fig.text(
        0.5,
        0.01,
        stats_text,
        ha="center",
        va="bottom",
        fontsize=10,
    )

    plt.tight_layout(
        rect=[0, 0.12, 1, 1]
    )

    plt.show()

    # =====================================================
    # RETURN STATISTICS
    # =====================================================

    return {
        "gene": gene,

        "cluster1": cluster1_name,
        "cluster2": cluster2_name,

        "n_cluster1": len(cluster1),
        "n_cluster2": len(cluster2),

        "mean_cluster1": mean1,
        "mean_cluster2": mean2,

        "median_cluster1": median1,
        "median_cluster2": median2,

        "pct_expressing_cluster1": pct_expr1,
        "pct_expressing_cluster2": pct_expr2,

        "log2FC": log2fc,

        "MW_U": mw_stat,
        "MW_p": mw_p,

        "Cliffs_delta": delta,
    }
















"""
Pseudobulk + limma-style (empirical Bayes moderated t) comparison of predicted
expression between malignant and healthy scRNA-seq datasets.

Statistical unit = patient (not cell):
    cells -> mean linear CPM per (patient, cluster) -> log2(mean CPM + 1)
    -> two-group moderated t-test across patients (limma eBayes, trend=True)
    -> Benjamini-Hochberg across ALL (gene x comparison) tests.

The moderated t-test is a pure numpy/scipy implementation of limma's
lmFit + eBayes(trend=...) for a two-group design (design = ~ group).
It follows Smyth (2004) / limma::fitFDist + squeezeVar, but is not
bit-for-bit identical to R (the trend uses a cubic polynomial in the rank of
the mean expression instead of a natural spline; no robust winsorization).
"""

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats as sps
from scipy.special import digamma, polygamma

__all__ = [
    "run_pseudobulk_limma",
    "compare_expression_across_clusters",
    "PseudobulkLimmaResults",
]

# Empirical Bayes needs many genes to estimate the prior; below this number
# the prior is not estimated and ordinary (unmoderated) t-tests are used.
_MIN_GENES_FOR_EB = 10


# =====================================================================
# Empirical Bayes machinery (limma: fitFDist / squeezeVar / eBayes)
# =====================================================================

def _trigamma_inverse(x):
    """Solve trigamma(y) = x for y (Newton, as in limma::trigammaInverse)."""
    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = polygamma(1, y)
        dif = tri * (1.0 - tri / x) / polygamma(2, y)
        y = y + dif
        if -dif / y < 1e-8:
            break
    return y


def _fit_f_dist(s2, df, covariate=None):
    """
    Estimate the prior variance s0^2 (per gene, if a covariate/trend is used)
    and the prior degrees of freedom d0 from sample variances s2 with `df`
    residual degrees of freedom (scaled F-distribution, Smyth 2004).

    Returns (s0_sq array, d0 float). d0 == 0 means "no moderation".
    """
    s2 = np.asarray(s2, dtype=float)
    G = s2.size
    ok = np.isfinite(s2) & (s2 > -1e-15)
    n_ok = int(ok.sum())

    if n_ok < _MIN_GENES_FOR_EB:
        return s2.copy(), 0.0

    x = np.maximum(s2[ok], 0.0)
    med = np.median(x)
    if med == 0:
        med = 1.0
    x = np.maximum(x, 1e-5 * med)

    e = np.log(x) - digamma(df / 2.0) + np.log(df / 2.0)

    use_trend = covariate is not None
    if use_trend:
        cov = np.asarray(covariate, dtype=float)
        # Rank-transform the covariate -> stable cubic fit even when the
        # mean-expression distribution is very skewed (many ~0 miRNAs).
        r = sps.rankdata(cov, method="average")
        z = 2.0 * (r - 1.0) / max(G - 1, 1) - 1.0
        if np.ptp(z) < 1e-12:
            use_trend = False

    if use_trend:
        B = np.column_stack([np.ones(G), z, z ** 2, z ** 3])
        coef, *_ = np.linalg.lstsq(B[ok], e, rcond=None)
        fitted_all = B @ coef
        resid = e - fitted_all[ok]
        evar = np.sum(resid ** 2) / (n_ok - B.shape[1])
    else:
        emean = e.mean()
        fitted_all = np.full(G, emean)
        evar = np.sum((e - emean) ** 2) / (n_ok - 1)

    evar = evar - polygamma(1, df / 2.0)

    if evar > 0:
        d0 = 2.0 * _trigamma_inverse(evar)
        s0 = np.exp(fitted_all + digamma(d0 / 2.0) - np.log(d0 / 2.0))
    else:
        d0 = np.inf
        s0 = np.exp(fitted_all)

    return s0, d0


def _limma_two_group(Y1, Y2, trend=True):
    """
    limma lmFit + eBayes for the design ~ group (coefficient = group1 - group2).

    Y1, Y2 : (genes x samples) arrays of log-expression, no NaN.
    """
    n1, n2 = Y1.shape[1], Y2.shape[1]
    G = Y1.shape[0]
    m1, m2 = Y1.mean(axis=1), Y2.mean(axis=1)

    ss = ((Y1 - m1[:, None]) ** 2).sum(axis=1) + ((Y2 - m2[:, None]) ** 2).sum(axis=1)
    d = n1 + n2 - 2                       # residual df
    s2 = ss / d                           # pooled residual variance
    beta = m1 - m2                        # log2FC (difference of mean log values)
    sdu = np.sqrt(1.0 / n1 + 1.0 / n2)    # unscaled SD of the coefficient
    amean = (Y1.sum(axis=1) + Y2.sum(axis=1)) / (n1 + n2)

    s0, d0 = _fit_f_dist(s2, d, covariate=amean if trend else None)

    if np.isinf(d0):
        s2_post = s0
        df_total = G * d
    else:
        s2_post = (d0 * s0 + d * s2) / (d0 + d)
        df_total = min(d0 + d, G * d)

    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(s2_post) * sdu
        t = beta / se
    p = 2.0 * sps.t.sf(np.abs(t), df_total)
    tcrit = sps.t.ppf(0.975, df_total)

    return {
        "beta": beta,
        "se": se,
        "t": t,
        "p": p,
        "ci_low": beta - tcrit * se,
        "ci_high": beta + tcrit * se,
        "s2": s2,
        "s2_post": s2_post,
        "d0": d0,
        "df_total": df_total,
        "mean1": m1,
        "mean2": m2,
    }


def _wrap_label(label):
    """Line breaks for plot tick labels only; data frames keep clean one-line names."""
    return label.replace(" vs ", "\nvs ").replace(" (pseudo-bulk)", "\n(pseudo-bulk)")


def _bh_adjust(p):
    """Benjamini-Hochberg adjustment; NaN p-values are ignored."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


# =====================================================================
# Pseudobulk
# =====================================================================

def _pseudobulk(df, cluster, genes, cluster_col, sample_id, min_cells):
    """
    Per-patient pseudobulk for one cluster (cluster=None -> all cells).

    Cell values are log2(CPM+1). For each patient the cells are averaged in
    LINEAR CPM space and converted back with log2(mean + 1).

    Returns
    -------
    pb : DataFrame (genes x patients) of log2(mean CPM + 1), or None
    n_cells : Series (patients) with the number of cells per patient
    n_nonfinite, n_clipped : counts of dropped / clipped values
    """
    sub = df if cluster is None else df.loc[df[cluster_col] == cluster]
    sub = sub.loc[sub[sample_id].notna()]
    if sub.shape[0] == 0:
        return None, None, 0, 0

    vals = sub[genes].to_numpy(dtype=np.float64)
    finite = np.isfinite(vals)
    n_nonfinite = int((~finite).sum())
    vals = np.where(finite, vals, np.nan)

    neg = vals < 0                      # NaN < 0 is False
    n_clipped = int(neg.sum())
    vals = np.where(neg, 0.0, vals)     # clip negative predictions to zero

    cpm = np.expm1(vals * np.log(2.0))  # back to linear CPM
    grp = sub[sample_id].astype(str).to_numpy()

    mean_cpm = pd.DataFrame(cpm, columns=genes).groupby(grp, sort=True).mean()
    n_cells = pd.Series(grp).value_counts().reindex(mean_cpm.index)

    keep = n_cells[n_cells >= min_cells].index
    if len(keep) == 0:
        return None, n_cells, n_nonfinite, n_clipped

    pb = np.log2(mean_cpm.loc[keep] + 1.0).T      # genes x patients
    return pb, n_cells.loc[keep], n_nonfinite, n_clipped


# =====================================================================
# Results container
# =====================================================================

@dataclass
class PseudobulkLimmaResults:
    """
    stats      : long DataFrame, one row per (gene x comparison)
    pseudobulk : dict label -> {"malignant": DataFrame genes x patients,
                                "healthy":   DataFrame genes x patients,
                                "n_cells_malignant": Series,
                                "n_cells_healthy":   Series}
    skipped    : DataFrame with comparisons that could not be tested and why
    params     : dict with the settings used
    """
    stats: pd.DataFrame
    pseudobulk: dict = field(default_factory=dict)
    skipped: pd.DataFrame = field(default_factory=pd.DataFrame)
    params: dict = field(default_factory=dict)


# =====================================================================
# Main analysis: all genes at once (needed for empirical Bayes)
# =====================================================================

def run_pseudobulk_limma(
    df1,
    df2,
    cluster_pairs=None,
    cluster_col="CellType",
    sample_id="sample_id",
    genes=None,
    min_cells=20,
    min_patients=3,
    trend=True,
    include_global=True,
):
    """
    Run pseudobulk + moderated t-test (limma-style) for ALL genes and all
    requested cluster comparisons, then apply BH across every test.

    Run this ONCE and pass the result to compare_expression_across_clusters
    for plotting individual genes -- empirical Bayes shares information
    across genes, so the gene set used here defines the prior.
    """
    if cluster_pairs is None:
        cluster_pairs = [("Malignant cells", "Proximal tubule cells")]

    for name, df in [("df1", df1), ("df2", df2)]:
        for col in (cluster_col, sample_id):
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in {name}")

    if genes is None:
        meta = {cluster_col, sample_id}
        genes = [
            c for c in df1.columns
            if c in df2.columns
            and c not in meta
            and pd.api.types.is_numeric_dtype(df1[c])
            and pd.api.types.is_numeric_dtype(df2[c])
        ]
    genes = list(genes)
    if not genes:
        raise ValueError("No genes to test.")
    for name, df in [("df1", df1), ("df2", df2)]:
        missing = [g for g in genes if g not in df.columns]
        if missing:
            raise ValueError(f"{len(missing)} genes missing in {name}, e.g. {missing[:3]}")

    if len(genes) < _MIN_GENES_FOR_EB:
        warnings.warn(
            f"Only {len(genes)} genes: the empirical Bayes prior cannot be "
            f"estimated reliably, so ordinary t-tests are used (no moderation). "
            f"Pass all miRNAs for a proper limma analysis."
        )

    comparisons = [
        (f"{m} vs {h}" if m != h else m, m, h, "cluster") for m, h in cluster_pairs
    ]
    if include_global:
        comparisons.append(
            ("All cells (pseudo-bulk)", None, None, "global")
        )

    frames, pseudobulk, skipped = [], {}, []
    tot_nonfinite = tot_clipped = 0

    for label, m_cl, h_cl, ctype in comparisons:
        pb_m, nc_m, nf1, cl1 = _pseudobulk(df1, m_cl, genes, cluster_col, sample_id, min_cells)
        pb_h, nc_h, nf2, cl2 = _pseudobulk(df2, h_cl, genes, cluster_col, sample_id, min_cells)
        tot_nonfinite += nf1 + nf2
        tot_clipped += cl1 + cl2

        n_m = 0 if pb_m is None else pb_m.shape[1]
        n_h = 0 if pb_h is None else pb_h.shape[1]
        if n_m < min_patients or n_h < min_patients:
            skipped.append({
                "cluster": label,
                "patients_malignant(>=min_cells)": n_m,
                "patients_healthy(>=min_cells)": n_h,
                "reason": f"need >= {min_patients} patients with >= {min_cells} cells in both groups",
            })
            continue

        Y1 = pb_m.to_numpy()
        Y2 = pb_h.reindex(pb_m.index).to_numpy()

        valid = np.isfinite(Y1).all(axis=1) & np.isfinite(Y2).all(axis=1)
        if not valid.any():
            skipped.append({"cluster": label,
                            "patients_malignant(>=min_cells)": n_m,
                            "patients_healthy(>=min_cells)": n_h,
                            "reason": "no genes with finite values in all patients"})
            continue
        g_valid = pb_m.index[valid]
        Y1, Y2 = Y1[valid], Y2[valid]
        n1, n2 = Y1.shape[1], Y2.shape[1]

        fit = _limma_two_group(Y1, Y2, trend=trend)

        # Ordinary Welch t-test as a sensitivity check (no variance pooling).
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_welch = sps.ttest_ind(Y1, Y2, axis=1, equal_var=False).pvalue

        # Patient-level concordance: how many malignant patients lie on the
        # side of the healthy median that matches the direction of the effect.
        med_h = np.median(Y2, axis=1)
        n_above = (Y1 > med_h[:, None]).sum(axis=1)
        n_below = (Y1 < med_h[:, None]).sum(axis=1)
        concordant = np.where(fit["beta"] >= 0, n_above, n_below)

        # Leave-one-patient-out stability of the sign of log2FC.
        S1, S2 = Y1.sum(axis=1), Y2.sum(axis=1)
        loo = [((S1 - Y1[:, i]) / (n1 - 1)) - S2 / n2 for i in range(n1)]
        loo += [(S1 / n1) - ((S2 - Y2[:, j]) / (n2 - 1)) for j in range(n2)]
        loo = np.column_stack(loo)
        loo_stable = (np.sign(loo) == np.sign(fit["beta"])[:, None]).all(axis=1) & (fit["beta"] != 0)

        frames.append(pd.DataFrame({
            "gene": g_valid,
            "cluster": label,
            "comparison_type": ctype,
            "malignant_cluster": m_cl if m_cl is not None else "All malignant cells",
            "healthy_cluster": h_cl if h_cl is not None else "All healthy cells",
            "n_patients_malignant": n1,
            "n_patients_healthy": n2,
            "n_cells_malignant": int(nc_m.sum()),
            "n_cells_healthy": int(nc_h.sum()),
            "mean_log2CPM1_malignant": fit["mean1"],
            "mean_log2CPM1_healthy": fit["mean2"],
            "log2FC": fit["beta"],
            "CI_low": fit["ci_low"],
            "CI_high": fit["ci_high"],
            # CI bound closest to zero, signed toward the effect direction:
            # > 0 means the whole CI lies on the side of the effect.
            "CI_near0": np.where(fit["beta"] >= 0, fit["ci_low"], -fit["ci_high"]),
            "t_moderated": fit["t"],
            "p_value": fit["p"],
            "p_welch": p_welch,
            "eb_prior_df": fit["d0"],
            "patients_concordant": concordant,
            "loo_sign_stable": loo_stable,
        }))
        pseudobulk[label] = {
            "malignant": pb_m,
            "healthy": pb_h,
            "n_cells_malignant": nc_m,
            "n_cells_healthy": nc_h,
        }

    if not frames:
        raise ValueError(
            "No comparison could be tested. Skipped:\n"
            + pd.DataFrame(skipped).to_string(index=False)
        )

    stats_df = pd.concat(frames, ignore_index=True)
    # BH across ALL (gene x comparison) tests
    stats_df["p_adj_BH"] = _bh_adjust(stats_df["p_value"].to_numpy())
    # size of the BH family (shown on the plot)
    stats_df["n_tests_BH"] = int(np.isfinite(stats_df["p_value"]).sum())
    stats_df["n_genes_BH"] = stats_df["gene"].nunique()
    stats_df["n_comparisons_BH"] = stats_df["cluster"].nunique()

    if tot_nonfinite or tot_clipped:
        warnings.warn(
            f"Data cleaning: {tot_nonfinite} non-finite values ignored, "
            f"{tot_clipped} negative values clipped to 0."
        )
    skipped_df = pd.DataFrame(skipped)
    if len(skipped_df):
        warnings.warn("Some comparisons were skipped:\n" + skipped_df.to_string(index=False))

    return PseudobulkLimmaResults(
        stats=stats_df,
        pseudobulk=pseudobulk,
        skipped=skipped_df,
        params=dict(cluster_col=cluster_col, sample_id=sample_id, min_cells=min_cells,
                    min_patients=min_patients, trend=trend, n_genes=len(genes)),
    )


# =====================================================================
# Per-gene comparison + plot
# =====================================================================

def compare_expression_across_clusters(
    df1,
    df2,
    gene,
    cluster_pairs=None,
    cluster_col="CellType",
    sample_id="sample_id",
    genes=None,
    results=None,
    malignant_color="#C44E52",
    healthy_color="#4C72B0",
    neutral_color="#999999",
    non_significant_color="#BDBDBD",
    figsize=(12, 6.6),
    sort_by=None,
    save_path=None,
    fc_threshold=0.5,
    significance_threshold=0.05,
    min_cells=20,
    min_patients=3,
    trend=True,
    include_global=True,
    show=True,
):
    """
    Compare predicted expression of `gene` between malignant (df1) and healthy
    (df2) scRNA-seq datasets using patient-level pseudobulk and a limma-style
    empirical Bayes moderated t-test.

    Input cell values must be log2(CPM + 1). df1/df2 are cell-level tables
    (e.g. adata.obs) containing `cluster_col`, `sample_id` and expression
    columns (all miRNAs, so the empirical Bayes prior can be estimated).

    Statistics
    ----------
    log2FC       : mean over patients of log2(mean-CPM + 1), malignant - healthy.
    CI_low/high  : 95% CI from the moderated standard error.
    t_moderated  : limma moderated t.
    p_value      : moderated t-test p-value (unit = patient).
    p_welch      : ordinary Welch t-test (sensitivity check, no pooling).
    p_adj_BH     : BH across ALL genes x comparisons in `results`.
    CI_near0     : CI bound closest to zero, signed toward the effect
                   (= CI_low if log2FC >= 0, else -CI_high).
    significant  : p_adj_BH <= significance_threshold AND CI_near0 >= fc_threshold,
                   i.e. the whole 95% CI lies beyond +-fc_threshold.
    patients_concordant : malignant patients on the same side of the healthy
                   median as the effect direction (k of n_patients_malignant).
    loo_sign_stable     : sign of log2FC survives dropping any single patient.

    Parameters
    ----------
    sample_id : str
        Column with the patient/sample ID in df1.obs / df2.obs.
    genes : list or None
        Genes used for the empirical Bayes fit (default: all numeric columns
        except cluster_col and sample_id).
    results : PseudobulkLimmaResults or None
        Pre-computed output of run_pseudobulk_limma. Pass it when plotting
        many genes to avoid refitting everything for each plot.
    fc_threshold : float
        Minimal |log2FC| (log2(CPM+1) scale, so values are compressed relative
        to a plain CPM ratio). A comparison is significant only if its WHOLE
        95% CI lies beyond +-fc_threshold (lower CI bound >= +fc_threshold, or
        upper CI bound <= -fc_threshold) and BH <= significance_threshold.
    sort_by : None, "log2FC", "abs_log2FC", "t_moderated", "abs_t_moderated",
        "p_value", "p_adj_BH"

    Returns
    -------
    pandas.DataFrame : statistics of `gene`, one row per comparison.
    """
    if not 0 <= significance_threshold <= 1:
        raise ValueError("significance_threshold must be between 0 and 1.")
    if fc_threshold < 0:
        raise ValueError("fc_threshold must be non-negative.")

    allowed_sort = {None, "log2FC", "abs_log2FC", "t_moderated",
                    "abs_t_moderated", "p_value", "p_adj_BH"}
    if sort_by not in allowed_sort:
        raise ValueError(f"sort_by must be one of {allowed_sort}")

    if results is None:
        results = run_pseudobulk_limma(
            df1, df2, cluster_pairs=cluster_pairs, cluster_col=cluster_col,
            sample_id=sample_id, genes=genes, min_cells=min_cells,
            min_patients=min_patients, trend=trend, include_global=include_global,
        )

    stats_df = results.stats.loc[results.stats["gene"] == gene].copy()
    if stats_df.empty:
        raise ValueError(
            f"Gene '{gene}' has no tested comparisons "
            f"(not in the gene set, or all comparisons were skipped)."
        )
    stats_df["significant"] = (
        (stats_df["p_adj_BH"] <= significance_threshold)
        & (stats_df["CI_near0"] >= fc_threshold)
    )

    # ---------------- sorting ----------------
    if sort_by is not None:
        if sort_by.startswith("abs_"):
            col = sort_by[4:]
            order = np.argsort(-np.abs(stats_df[col].to_numpy()), kind="stable")
            stats_df = stats_df.iloc[order]
        elif sort_by in {"p_value", "p_adj_BH"}:
            stats_df = stats_df.sort_values(sort_by, ascending=True)
        else:
            order = np.argsort(-stats_df[sort_by].to_numpy(), kind="stable")
            stats_df = stats_df.iloc[order]
    stats_df = stats_df.reset_index(drop=True)

    # ---------------- colours ----------------
    colors = []
    for _, r in stats_df.iterrows():
        if not (r["p_adj_BH"] <= significance_threshold):
            colors.append(non_significant_color)
        elif r["CI_near0"] < fc_threshold:      # BH ok, but CI reaches into |log2FC| < threshold
            colors.append(neutral_color)
        elif r["log2FC"] > 0:
            colors.append(malignant_color)
        else:
            colors.append(healthy_color)

    # ---------------- plot ----------------
    n = len(stats_df)
    pos = np.arange(n)
    rng = np.random.default_rng(0)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=figsize, sharey=True,
        gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.06},
    )

    # ---- left: log2FC with 95% CI ----
    ax1.axvline(0, color="gray", linestyle="--", linewidth=1, zorder=1)
    ax1.axvline(fc_threshold, color=malignant_color, linestyle=":", linewidth=1.2, alpha=0.7)
    ax1.axvline(-fc_threshold, color=healthy_color, linestyle=":", linewidth=1.2, alpha=0.7)

    for i, r in stats_df.iterrows():
        c = colors[i]
        ax1.plot([r["CI_low"], r["CI_high"]], [i, i], color=c, linewidth=2.4,
                 alpha=0.75, solid_capstyle="round", zorder=2)
        ax1.scatter(r["log2FC"], i, s=85, color=c, edgecolor="white",
                    linewidth=0.8, zorder=3)
        flag = "" if r["loo_sign_stable"] else "  ⚠"
        sign = ">" if r["log2FC"] >= 0 else "<"
        # fixed position (left edge of the panel) so the text never runs into the right panel
        ax1.annotate(
            f"log₂FC = {r['log2FC']:+.2f}  [{r['CI_low']:+.2f}, {r['CI_high']:+.2f}]\n"
            f"BH = {r['p_adj_BH']:.2g}  |  "
            f"{int(r['patients_concordant'])}/{int(r['n_patients_malignant'])} RCC pts "
            f"{sign} healthy median{flag}",
            xy=(0.015, i), xycoords=("axes fraction", "data"),
            xytext=(0, 11), textcoords="offset points",
            ha="left", va="bottom", fontsize=7.5, color="#333333",
            annotation_clip=False, linespacing=1.3, zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
        )

    max_x = max(np.nanmax(np.abs(stats_df[["CI_low", "CI_high"]].to_numpy())),
                fc_threshold, 0.25)
    ax1.set_xlim(-max_x * 1.15, max_x * 1.15)
    ax1.set_xlabel("log₂FC  (Δ log₂(CPM+1), 95% CI)")
    ax1.set_yticks(pos)
    ax1.set_yticklabels(
        [f"{_wrap_label(r['cluster'])}\n(n = {int(r['n_patients_malignant'])} vs {int(r['n_patients_healthy'])} patients)"
         for _, r in stats_df.iterrows()],
        fontsize=8.5,
    )
    ax1.set_ylim(n - 0.4, -0.8)
    ax1.grid(axis="x", alpha=0.15)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.set_title("Effect size", fontsize=10, loc="left", color="#444444")

    # ---- right: per-patient pseudobulk values ----
    for i, r in stats_df.iterrows():
        pb = results.pseudobulk[r["cluster"]]
        v_m = pb["malignant"].loc[gene].to_numpy(dtype=float)
        v_h = pb["healthy"].loc[gene].to_numpy(dtype=float)

        for vals, yoff, col in ((v_m, -0.17, malignant_color), (v_h, 0.17, healthy_color)):
            jit = rng.uniform(-0.07, 0.07, size=len(vals))
            ax2.scatter(vals, i + yoff + jit, s=26, color=col, alpha=0.75,
                        edgecolor="white", linewidth=0.5, zorder=3)
            ax2.plot([vals.mean()] * 2, [i + yoff - 0.11, i + yoff + 0.11],
                     color=col, linewidth=2.2, zorder=4)

    ax2.grid(axis="x", alpha=0.15)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_xlabel("Pseudobulk log₂(CPM+1), one dot per patient (bar = mean)")
    ax2.tick_params(axis="y", labelleft=False)
    ax2.set_title("Patient-level values", fontsize=10, loc="left", color="#444444")

    fig.suptitle(f"{gene} | RCC vs Healthy", fontsize=15, fontweight="bold")

    # ---------------- legend ----------------
    def dot(color, label):
        return Line2D([0], [0], marker="o", color="none", markerfacecolor=color,
                      markeredgecolor="none", markersize=8, label=label)

    legend_elements = [
        dot(malignant_color, f"Significant, CI > +{fc_threshold:g} (higher in RCC)"),
        dot(healthy_color, f"Significant, CI < −{fc_threshold:g} (higher in healthy)"),
        dot(neutral_color, f"BH ≤ {significance_threshold:g}, but CI reaches |log₂FC| < {fc_threshold:g}"),
        dot(non_significant_color, f"Not significant: BH > {significance_threshold:g}"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.13), fontsize=8)
    r0 = stats_df.iloc[0]
    fig.text(
        0.5, 0.012,
        f"BH correction: Benjamini–Hochberg over ALL {int(r0['n_tests_BH'])} moderated t-tests in the run "
        f"({int(r0['n_genes_BH'])} miRNAs × {int(r0['n_comparisons_BH'])} comparisons), not per gene or per plot.\n"
        f"Significant = BH ≤ {significance_threshold:g} AND the whole 95% CI of log₂FC lies beyond ±{fc_threshold:g}.\n"
        "Unit of analysis = patient pseudobulk.  k/n = RCC patients (of all RCC patients in that comparison) lying on the "
        "effect side of the median of the healthy patients.\n"
        "⚠ = log₂FC changes sign when any single patient is left out.   "
        "Right panel: red = RCC patients, blue = healthy patients, bar = mean.",
        ha="center", va="bottom", fontsize=7.2, color="#555555", linespacing=1.4,
    )

    fig.subplots_adjust(left=0.2, right=0.98, top=0.86, bottom=0.35)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()

    return stats_df

