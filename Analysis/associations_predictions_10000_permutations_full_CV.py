# -*- coding: utf-8 -*-
"""Associations (partial correlations) and cross-modal predictions only.
Extracted from aging_slopes(7).py; Module 5 now uses residual permutation p-values and global FDR.
Run after updating input paths in CONFIG.
"""
import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as student_t
from itertools import combinations, permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.cm as mcm
from matplotlib.colors import Normalize, TwoSlopeNorm, to_rgba, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from pathlib import Path
import re
import shutil
from urllib.request import Request, urlopen

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    explained_variance_score,
)
from statsmodels.stats.multitest import multipletests
from statsmodels.regression.linear_model import OLS
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.tools import add_constant
from nilearn import datasets, plotting

warnings.filterwarnings("ignore")

# Reliable hybrid-vector output: text/colorbars remain vector, while the
# dense 3D cortical meshes are rasterized at high resolution inside PDF/SVG.
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["pdf.compression"] = 9


# =============================================================================
# CONFIG
# =============================================================================
ATROPHY_FILE    = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\GM_HCP360_ses1.xlsx"
HRF_FILE        = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\CR_HCP360_ses1.xlsx"
FC_FILE         = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\FC_rest_HCP360_ses1.xlsx"
HCP_COORDS_FILE = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\hcp_roi_coordinates.xlsx"
OUTPUT_DIR      = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Results\Associations_and_Predictions"

DPI_OUT         = 300
MODALITIES      = ["ATROPHY", "HRF", "FC"]
MOD_LABEL       = {"ATROPHY": "GM", "HRF": "CR", "FC": "FC"}
PALETTE         = {"ATROPHY": "#1f77b4", "HRF": "#d62728", "FC": "#2ca02c"}
MOD_NAMES_LONG  = {
    "ATROPHY": "Grey Matter (Atrophy)",
    "HRF":     "Cerebrovascular Response",
    "FC":      "Functional Connectivity"
}
MOD_SUFFIX      = {"ATROPHY": "A", "HRF": "H", "FC": "FC"}

# Surface maps — Nilearn improved style
SURF_TEMPLATE          = "fsaverage5"
SURF_SCALE_PERCENTILE  = 98.0
SURF_BG_ON_DATA        = False  # preserve strong parcel colors
SURF_DARKNESS          = 0.46   # anatomical sulcal contrast
SURF_ALPHA             = 1.0
SURF_SAVE_SVG          = True
SURF_SAVE_PDF          = True
SURF_SAVE_INDIVIDUAL   = False
SURF_VABS              = {"ATROPHY": None, "HRF": None, "FC": None}
SURF_CORR_FIXED_VABS   = 0.40   # fixed Module 5 scale: -0.40 to +0.40
SURF_VECTOR_DPI        = 400    # raster resolution of 3D meshes inside PDF/SVG
SURF_FIGSIZE_2X2       = (8.2, 6.2)
SURF_BG_FACE           = "white"

# Dark violet → near-white → dark orange; values outside ±0.20 are clipped.
SURF_CMAP = LinearSegmentedColormap.from_list(
    "violet_white_orange",
    ["#542788", "#F7F7F7", "#D95F02"],
    N=256,
)
SURF_CORR_CMAP = "PuOr_r"

# Extra figure: age histogram
AGE_HIST_COLOR         = "#B7A1E5"
AGE_HIST_BINS          = 20

MIN_N_ROI       = 20
N_CORR_PERMUTATIONS = 10000
CORR_PERM_SEED = 20261118
CORR_PERM_BATCH = 256

# Fig0 and Fig2 are redesigned with an additional 20% reduction in width and 40% reduction in height from the current compact version, with matching
# near-square dimensions so they can still sit neatly side by side if needed.
AGE_HIST_FIGSIZE = (2.56, 1.62)
FIG2_FIGSIZE = (2.56, 1.62)
FIRST_FIG_DPI = 300

# Compact scatter design for the smaller Fig2 canvas. Points are deliberately
# 30% smaller than the previous revision, while remaining less transparent.
FIG2_POINT_SIZE = 2.5
FIG2_POINT_ALPHA = 0.30
FIG2_LINE_WIDTH = 1.2

# Module 5 display threshold: do not show parcels with weak partial
# correlations in the surface figures.
PARTIAL_CORR_MIN_ABS_DISPLAY = 0.0  # no effect-size filtering; FDR only

# Surface rendering can be slow or stall in some Spyder/Matplotlib environments.
# Statistical Module 5 outputs are still produced when this is False, and the
# script continues directly to the cross-modal prediction analyses.
RUN_MODULE5_SURFACE_PLOTS = True
BRAIN_RENDER_BACKEND = "pyvista"
BRAIN_RENDER_RESOLUTION = (1000, 690)
BRAIN_SAVE_DPI = 300
ATLAS_FOLDER = str(Path(HCP_COORDS_FILE).parent / "HCP_MMP1_fsLR32k")
DOWNLOAD_MISSING_ATLAS = True

# Cross-prediction: out-of-sample evaluation and display settings.
CROSSVAL_FOLDS        = 10
CROSSVAL_RANDOM_STATE = 42

# Subject-level predictive significance. Sign-flip permutations preserve the
# 360-ROI profile within each participant and avoid treating subject x ROI rows
# as independent observations.
SIGNIFICANCE_PERMUTATIONS = 10000
PREDICTOR_PERMUTATIONS = 10000  # full 10-fold CV refit under source null
PREDICTOR_PERM_SEED = 20261118
SIGNIFICANCE_RANDOM_STATE = 2026
SIGNIFICANCE_ALPHA        = 0.05

# Direction-level paired TOST equivalence inference. Each pair is one
# subject's mean CV error across ROIs. The margin is a percentage of the
# mean baseline CV MSE and should be justified a priori.
TOST_ALPHA                 = 0.05
EQUIVALENCE_MARGIN_PERCENT = 1.0

SCATTER_MSE_MIN       = 0.50
SCATTER_MSE_MAX       = 1.00
SCATTER_DISPLAY_SHIFT = 0.02  # display-only vertical dodge; raw MSE unchanged

os.makedirs(OUTPUT_DIR, exist_ok=True)
MNE_SUBJECTS_DIR = os.path.join(OUTPUT_DIR, "mne_subjects")
os.makedirs(MNE_SUBJECTS_DIR, exist_ok=True)


# =============================================================================
# HELPERS
# =============================================================================
def save_fig(fig, name, dpi=DPI_OUT, save_svg=True, save_pdf=False):
    """Save PNG plus optional true-vector SVG and PDF."""
    base = os.path.join(OUTPUT_DIR, name)
    fig.savefig(base + ".png", dpi=dpi, bbox_inches="tight", facecolor="white")
    saved = [".png"]
    if save_svg:
        fig.savefig(base + ".svg", format="svg", bbox_inches="tight", facecolor="white")
        saved.append(".svg")
    if save_pdf:
        fig.savefig(base + ".pdf", format="pdf", bbox_inches="tight", facecolor="white")
        saved.append(".pdf")
    print(f"  Saved: {name}" + " + ".join(saved))
    plt.close(fig)


def save_module5_surface_hybrid(fig, name, dpi_png=DPI_OUT, dpi_vector=SURF_VECTOR_DPI):
    """Save Module 5 surfaces as reliable hybrid PDF/SVG files.

    The cortical Poly3DCollection objects are rasterized at high resolution,
    while titles, labels and the colorbar remain vector elements. This avoids
    corrupted or extremely large fully-vector 3D surface files.
    """
    base = os.path.join(OUTPUT_DIR, name)

    # Always keep a conventional high-resolution PNG.
    fig.savefig(
        base + ".png",
        dpi=dpi_png,
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )

    # Rasterize only artists belonging to 3D surface axes.
    for ax in fig.axes:
        if getattr(ax, "name", "") != "3d":
            continue

        # Rasterize the cortical mesh and sulcal/background collections.
        for artist in list(ax.collections):
            try:
                artist.set_rasterized(True)
            except Exception:
                pass

        # Compatibility with artists represented as images.
        for artist in list(ax.images):
            try:
                artist.set_rasterized(True)
            except Exception:
                pass

    # Force a draw before vector export so the 3D projection is finalized.
    fig.canvas.draw()

    fig.savefig(
        base + ".pdf",
        format="pdf",
        dpi=dpi_vector,
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )
    fig.savefig(
        base + ".svg",
        format="svg",
        dpi=dpi_vector,
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )

    print(f"  Saved safely: {name}.png + .pdf + .svg")
    plt.close(fig)


def pstr(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def add_fdr(df, p_col="p", alpha=0.05):
    df = df.copy()
    ok = df[p_col].notna()
    df["p_fdr"]   = np.nan
    df["sig_fdr"] = False
    if ok.sum() > 0:
        df.loc[ok, "p_fdr"]   = multipletests(df.loc[ok, p_col], method="fdr_bh")[1]
        df.loc[ok, "sig_fdr"] = df.loc[ok, "p_fdr"] < alpha
    return df


def partial_corr(x, y, covars_df):
    """Partial correlation of x and y removing linear effect of covars_df."""
    tmp = pd.concat([
        pd.Series(x, name="x"),
        pd.Series(y, name="y"),
        covars_df.reset_index(drop=True)
    ], axis=1).dropna()
    if len(tmp) < 3:
        return np.nan, np.nan
    X = add_constant(tmp[covars_df.columns], has_constant="add")
    res_x = OLS(tmp["x"], X, missing="drop").fit().resid
    res_y = OLS(tmp["y"], X, missing="drop").fit().resid
    if np.nanstd(res_x) == 0 or np.nanstd(res_y) == 0:
        return np.nan, np.nan
    return pearsonr(res_x, res_y)


def safe_name(x):
    import re
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(x))


def regression_performance(y_true, y_pred):
    """Return out-of-sample regression metrics for matched observations.

    Metrics are computed after removing non-finite observed/predicted pairs.
    MAPE is intentionally omitted because ROI targets are z-scored and can be
    zero or negative, making percentage errors unstable and misleading.
    """
    pair = pd.DataFrame({
        "observed": pd.to_numeric(pd.Series(y_true), errors="coerce"),
        "predicted": pd.to_numeric(pd.Series(y_pred), errors="coerce"),
    }).replace([np.inf, -np.inf], np.nan).dropna()

    n = len(pair)
    empty = {
        "n_predictions": int(n),
        "mse": np.nan,
        "rmse": np.nan,
        "mae": np.nan,
        "median_absolute_error": np.nan,
        "r2": np.nan,
        "pearson_r_observed_predicted": np.nan,
        "explained_variance": np.nan,
        "mean_error_predicted_minus_observed": np.nan,
        "residual_sd": np.nan,
        "normalized_rmse_target_sd": np.nan,
    }
    if n == 0:
        return empty

    observed = pair["observed"].to_numpy(dtype=float)
    predicted = pair["predicted"].to_numpy(dtype=float)
    residual = predicted - observed

    mse = float(mean_squared_error(observed, predicted))
    target_sd = float(np.std(observed, ddof=1)) if n > 1 else np.nan

    if n > 1 and np.std(observed) > 0 and np.std(predicted) > 0:
        pearson_r_value = float(pearsonr(observed, predicted)[0])
    else:
        pearson_r_value = np.nan

    return {
        "n_predictions": int(n),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(observed, predicted)),
        "median_absolute_error": float(
            median_absolute_error(observed, predicted)
        ),
        "r2": float(r2_score(observed, predicted)) if n > 1 else np.nan,
        "pearson_r_observed_predicted": pearson_r_value,
        "explained_variance": float(
            explained_variance_score(observed, predicted)
        ) if n > 1 else np.nan,
        "mean_error_predicted_minus_observed": float(np.mean(residual)),
        "residual_sd": float(np.std(residual, ddof=1)) if n > 1 else np.nan,
        "normalized_rmse_target_sd": (
            float(np.sqrt(mse) / target_sd)
            if np.isfinite(target_sd) and target_sd > 0 else np.nan
        ),
    }



def cross_validated_predictions_foldwise_z(
    age, sex, source_raw, target_raw,
    n_splits=CROSSVAL_FOLDS,
    random_state=CROSSVAL_RANDOM_STATE,
):
    """Return leakage-free held-out predictions for one ROI.

    The target, source modality and age are standardized separately inside each
    training fold. The held-out observations are transformed using training-fold
    parameters only. Sex remains coded as 0/1. A null model predicts the mean of
    the standardized target in the training fold.
    """
    age = np.asarray(age, dtype=float)
    sex = np.asarray(sex, dtype=float)
    source_raw = np.asarray(source_raw, dtype=float)
    target_raw = np.asarray(target_raw, dtype=float)

    n = len(target_raw)
    observed_z = np.full(n, np.nan, dtype=float)
    pred_null = np.full(n, np.nan, dtype=float)
    pred_base = np.full(n, np.nan, dtype=float)
    pred_full = np.full(n, np.nan, dtype=float)

    n_splits = int(min(n_splits, n))
    if n_splits < 2:
        return observed_z, pred_null, pred_base, pred_full, n_splits

    cv = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    eps = np.finfo(float).eps
    for train_idx, test_idx in cv.split(np.arange(n)):
        y_train_raw = target_raw[train_idx]
        y_test_raw = target_raw[test_idx]

        y_mean = float(np.mean(y_train_raw))
        y_sd = float(np.std(y_train_raw, ddof=0))
        if not np.isfinite(y_sd) or y_sd <= eps:
            continue

        y_train = (y_train_raw - y_mean) / y_sd
        y_test = (y_test_raw - y_mean) / y_sd

        source_mean = float(np.mean(source_raw[train_idx]))
        source_sd = float(np.std(source_raw[train_idx], ddof=0))
        if not np.isfinite(source_sd) or source_sd <= eps:
            source_train = np.zeros(len(train_idx), dtype=float)
            source_test = np.zeros(len(test_idx), dtype=float)
        else:
            source_train = (source_raw[train_idx] - source_mean) / source_sd
            source_test = (source_raw[test_idx] - source_mean) / source_sd

        age_mean = float(np.mean(age[train_idx]))
        age_sd = float(np.std(age[train_idx], ddof=0))
        if not np.isfinite(age_sd) or age_sd <= eps:
            age_train = np.zeros(len(train_idx), dtype=float)
            age_test = np.zeros(len(test_idx), dtype=float)
        else:
            age_train = (age[train_idx] - age_mean) / age_sd
            age_test = (age[test_idx] - age_mean) / age_sd

        X_base_train = np.column_stack([age_train, sex[train_idx]])
        X_base_test = np.column_stack([age_test, sex[test_idx]])
        X_full_train = np.column_stack([
            age_train, sex[train_idx], source_train
        ])
        X_full_test = np.column_stack([
            age_test, sex[test_idx], source_test
        ])

        baseline_model = LinearRegression().fit(X_base_train, y_train)
        full_model = LinearRegression().fit(X_full_train, y_train)

        observed_z[test_idx] = y_test
        pred_null[test_idx] = float(np.mean(y_train))
        pred_base[test_idx] = baseline_model.predict(X_base_test)
        pred_full[test_idx] = full_model.predict(X_full_test)

    return observed_z, pred_null, pred_base, pred_full, n_splits


def paired_sign_flip_test(
    paired_differences,
    n_permutations=SIGNIFICANCE_PERMUTATIONS,
    random_state=SIGNIFICANCE_RANDOM_STATE,
    alternative="greater",
    chunk_size=1000,
):
    """One-sample paired sign-flip permutation test on subject-level differences.

    Positive differences must represent better performance of the model in the
    chosen comparison, for example null MSE minus model MSE or baseline MSE minus
    full-model MSE.
    """
    d = pd.to_numeric(
        pd.Series(paired_differences), errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)

    result = {
        "n_pairs": int(len(d)),
        "mean_paired_difference": np.nan,
        "median_paired_difference": np.nan,
        "p_permutation": np.nan,
        "n_permutations": int(n_permutations),
        "alternative": alternative,
    }
    if len(d) < 3:
        return result

    observed = float(np.mean(d))
    rng = np.random.default_rng(random_state)
    extreme = 0
    completed = 0
    tolerance = np.finfo(float).eps * max(1.0, abs(observed)) * 10.0

    while completed < n_permutations:
        batch = min(chunk_size, n_permutations - completed)
        signs = rng.choice((-1.0, 1.0), size=(batch, len(d)))
        permuted_means = np.mean(signs * d[None, :], axis=1)

        if alternative == "greater":
            extreme += int(np.sum(permuted_means >= observed - tolerance))
        elif alternative == "less":
            extreme += int(np.sum(permuted_means <= observed + tolerance))
        elif alternative == "two-sided":
            extreme += int(
                np.sum(np.abs(permuted_means) >= abs(observed) - tolerance)
            )
        else:
            raise ValueError(
                "alternative must be 'greater', 'less', or 'two-sided'"
            )
        completed += batch

    result.update({
        "mean_paired_difference": observed,
        "median_paired_difference": float(np.median(d)),
        "p_permutation": float((extreme + 1) / (n_permutations + 1)),
    })
    return result


def paired_tost_equivalence(baseline_errors, full_errors,
                            equivalence_margin_percent=EQUIVALENCE_MARGIN_PERCENT,
                            alpha=TOST_ALPHA):
    """
    Paired two-one-sided-tests (TOST) equivalence analysis.

    Parameters
    ----------
    baseline_errors, full_errors : array-like
        Matched Baseline and Full squared errors. Pairing can represent subjects
        (direction-level analysis) or ROIs within one subject (subject-level
        sensitivity analysis).
    equivalence_margin_percent : float
        Symmetric equivalence bound as a percentage of the mean Baseline error.
    alpha : float
        One-sided alpha. alpha=0.05 corresponds to a 90% equivalence CI.

    Interpretation
    --------------
    Difference is defined as Baseline - Full. Equivalence is supported when
    p_tost_equivalence < alpha, meaning the mean paired difference is contained
    within [-margin, +margin].
    """
    pair = pd.DataFrame({
        "baseline": pd.to_numeric(pd.Series(baseline_errors), errors="coerce"),
        "full": pd.to_numeric(pd.Series(full_errors), errors="coerce"),
    }).dropna()

    n = len(pair)
    empty_result = {
        "n_pairs": int(n),
        "mean_baseline_error": np.nan,
        "mean_full_error": np.nan,
        "mean_difference_baseline_minus_full": np.nan,
        "mean_difference_percent_baseline": np.nan,
        "sd_paired_difference": np.nan,
        "se_paired_difference": np.nan,
        "equivalence_margin_percent": float(equivalence_margin_percent),
        "equivalence_margin_raw": np.nan,
        "equivalence_lower_bound": np.nan,
        "equivalence_upper_bound": np.nan,
        "ci90_difference_low": np.nan,
        "ci90_difference_high": np.nan,
        "tost_t_lower": np.nan,
        "tost_p_lower": np.nan,
        "tost_t_upper": np.nan,
        "tost_p_upper": np.nan,
        "p_tost_equivalence": np.nan,
        "equivalent_within_margin": False,
    }
    if n < 3:
        return empty_result

    baseline = pair["baseline"].to_numpy(dtype=float)
    full = pair["full"].to_numpy(dtype=float)
    difference = baseline - full

    mean_baseline = float(np.mean(baseline))
    mean_full = float(np.mean(full))
    mean_diff = float(np.mean(difference))
    sd_diff = float(np.std(difference, ddof=1))
    se_diff = sd_diff / np.sqrt(n) if sd_diff > 0 else 0.0
    df = n - 1

    mean_diff_pct = (
        100.0 * mean_diff / mean_baseline if mean_baseline != 0 else np.nan
    )
    margin_raw = abs(equivalence_margin_percent / 100.0 * mean_baseline)
    lower_bound = -margin_raw
    upper_bound = margin_raw

    # A paired TOST at alpha uses the (1 - 2*alpha) confidence interval.
    # With alpha=0.05, this is a 90% CI.
    if se_diff > 0:
        crit_equiv = float(student_t.ppf(1.0 - alpha, df))
        ci90_low = mean_diff - crit_equiv * se_diff
        ci90_high = mean_diff + crit_equiv * se_diff
    else:
        ci90_low = mean_diff
        ci90_high = mean_diff

    # Lower one-sided test: H0 mean_diff <= lower_bound.
    # Upper one-sided test: H0 mean_diff >= upper_bound.
    if se_diff > 0 and margin_raw > 0:
        t_lower = (mean_diff - lower_bound) / se_diff
        p_lower = 1.0 - float(student_t.cdf(t_lower, df))
        t_upper = (mean_diff - upper_bound) / se_diff
        p_upper = float(student_t.cdf(t_upper, df))
        p_tost = max(p_lower, p_upper)
    elif margin_raw > 0:
        inside = lower_bound < mean_diff < upper_bound
        t_lower = np.inf if mean_diff > lower_bound else -np.inf
        t_upper = -np.inf if mean_diff < upper_bound else np.inf
        p_lower = 0.0 if mean_diff > lower_bound else 1.0
        p_upper = 0.0 if mean_diff < upper_bound else 1.0
        p_tost = 0.0 if inside else 1.0
    else:
        t_lower = p_lower = t_upper = p_upper = p_tost = np.nan

    equivalent = bool(
        np.isfinite(p_tost)
        and p_tost < alpha
        and ci90_low > lower_bound
        and ci90_high < upper_bound
    )

    return {
        "n_pairs": int(n),
        "mean_baseline_error": mean_baseline,
        "mean_full_error": mean_full,
        "mean_difference_baseline_minus_full": mean_diff,
        "mean_difference_percent_baseline": mean_diff_pct,
        "sd_paired_difference": sd_diff,
        "se_paired_difference": se_diff,
        "equivalence_margin_percent": float(equivalence_margin_percent),
        "equivalence_margin_raw": float(margin_raw),
        "equivalence_lower_bound": float(lower_bound),
        "equivalence_upper_bound": float(upper_bound),
        "ci90_difference_low": float(ci90_low),
        "ci90_difference_high": float(ci90_high),
        "tost_t_lower": float(t_lower),
        "tost_p_lower": float(p_lower),
        "tost_t_upper": float(t_upper),
        "tost_p_upper": float(p_upper),
        "p_tost_equivalence": float(p_tost),
        "equivalent_within_margin": equivalent,
    }

# =============================================================================
# STEP 0 — LOAD DATA
# =============================================================================
print("=" * 65)
print("STEP 0 — Loading data")
print("=" * 65)


def load_brain(path):
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df["ID"] = df["ID"].astype(str).str.strip()
    roi_cols = sorted(
        [c for c in df.columns if c.startswith("ROI_")],
        key=lambda x: int(x.replace("ROI_", ""))
    )
    df[roi_cols] = df[roi_cols].apply(pd.to_numeric, errors="coerce")
    return df.set_index("ID"), roi_cols


at_df,  roi_at  = load_brain(ATROPHY_FILE)
hrf_df, roi_hrf = load_brain(HRF_FILE)
fc_df,  roi_fc  = load_brain(FC_FILE)

common_ids = sorted(
    set(at_df.index) & set(hrf_df.index) & set(fc_df.index)
)
common_rois = sorted(
    set(roi_at) & set(roi_hrf) & set(roi_fc),
    key=lambda x: int(x.replace("ROI_", ""))
)
print(f"  Subjects: {len(common_ids)}  |  ROIs: {len(common_rois)}")

at_sub  = at_df.loc[common_ids,  common_rois].apply(pd.to_numeric, errors="coerce")
hrf_sub = hrf_df.loc[common_ids, common_rois].apply(pd.to_numeric, errors="coerce")
fc_sub  = fc_df.loc[common_ids,  common_rois].apply(pd.to_numeric, errors="coerce")

master = pd.DataFrame({
    "ID":  common_ids,
    "Age": pd.to_numeric(at_df.loc[common_ids, "Age"], errors="coerce").values,
    "Sex": at_df.loc[common_ids, "Sex"].astype(str).str.lower()
            .map({"m":1,"male":1,"f":0,"female":0,"hombre":1,"mujer":0}).values
}).dropna(subset=["Age", "Sex"]).reset_index(drop=True)
print(f"  Age: {master['Age'].min():.0f}–{master['Age'].max():.0f}  "
      f"Sex: {master['Sex'].mean()*100:.1f}% male")

hcp_coords = pd.read_excel(HCP_COORDS_FILE)
hcp_coords.columns = hcp_coords.columns.str.strip()
hcp_coords["hemi"] = hcp_coords["atlas_label"].apply(
    lambda x: "lh" if str(x).startswith("L_") else "rh"
)


# =============================================================================
# STEP 1 — Z-SCORE PER ROI + BUILD WIDE DF FOR PARTIAL CORR & CROSS-PRED
# =============================================================================
print("\nSTEP 1 — Z-scoring per ROI")

ROI_Z = {}
for mod, mat in zip(MODALITIES, [at_sub, hrf_sub, fc_sub]):
    z = StandardScaler().fit_transform(mat.values)
    ROI_Z[mod] = pd.DataFrame(z, index=mat.index, columns=mat.columns)

for mod in MODALITIES:
    master[f"brain_{mod}"] = ROI_Z[mod].loc[master["ID"]].mean(axis=1).values

# Wide df with raw AND z-scored ROI columns (needed for partial corr and cross-pred)
# Partial corr uses raw values (same as reference script with _std actually z-scored)
# Cross-pred uses z-scored values
wide = pd.DataFrame({
    "ID":          master["ID"].values,
    "Age":         master["Age"].values,
    "sex_encoded": master["Sex"].values,
})
for mod in MODALITIES:
    suffix = MOD_SUFFIX[mod]
    raw_mat = {"ATROPHY": at_sub, "HRF": hrf_sub, "FC": fc_sub}[mod]
    for roi in common_rois:
        # Raw column (for partial corr — mirrors reference script ROI_{suffix})
        wide[f"{roi}_{suffix}"] = raw_mat.loc[master["ID"], roi].values
        # Z-scored column (for cross-pred — mirrors reference script ROI_{suffix}_std)
        wide[f"{roi}_{suffix}_std"] = ROI_Z[mod].loc[master["ID"], roi].values
wide = wide.reset_index(drop=True)
print(f"  Wide df: {wide.shape[0]} rows × {wide.shape[1]} cols")


# MÓDULO 5 — PARTIAL CORRELATIONS (lógica exacta del script de referencia)
# ROI-wise pairwise partial correlations between modality pairs
# Covariates: Age+sex_encoded  y  sex_encoded only
# Uses raw ROI columns ROI_{suffix} — same as reference script
# =============================================================================
print("\nMÓDULO 5 — Partial Pearson correlations; permutation p-values")

covariate_sets = {
    "age_sex": ["Age", "sex_encoded"],
    "sex": ["sex_encoded"],
}


def partial_corr_permutation(x, y, covariates, permutations, seed, batch_size=256):
    """Partial Pearson r; null generated BEFORE partial correlation.

    Fit y ~ covariates, permute its residuals at the SUBJECT level,
    reconstruct y*=fitted_y+permuted_residuals, and calculate partial
    Pearson r(x,y* | covariates). Two-sided Monte Carlo p-value.

    Validity relies on exchangeability of the residuals under the null.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    c = np.asarray(covariates, dtype=float)
    if c.ndim == 1:
        c = c[:, None]
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(c).all(axis=1)
    x, y, c = x[valid], y[valid], c[valid]
    n = len(x)
    if n < MIN_N_ROI:
        return np.nan, np.nan, n
    design = np.column_stack((np.ones(n), c))
    q, _ = np.linalg.qr(design, mode='reduced')
    if np.linalg.matrix_rank(design) != design.shape[1]:
        return np.nan, np.nan, n
    rx = x - q @ (q.T @ x)
    ry = y - q @ (q.T @ y)
    sx = np.linalg.norm(rx)
    sy = np.linalg.norm(ry)
    if sx <= 1e-12 or sy <= 1e-12:
        return np.nan, np.nan, n
    r_obs = float(np.clip(np.dot(rx, ry) / (sx * sy), -1, 1))
    fitted_y = q @ (q.T @ y)
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, permutations, batch_size):
        k = min(batch_size, permutations - start)
        perm_indices = np.argsort(rng.random((k, n)), axis=1)
        y_star = fitted_y[None, :] + ry[perm_indices]
        # Recalculate partial correlation for EVERY permuted dataset.
        ry_star = y_star - (y_star @ q) @ q.T
        denominator = sx * np.linalg.norm(ry_star, axis=1)
        r_star = np.divide(ry_star @ rx, denominator,
                           out=np.zeros(k), where=denominator > 1e-12)
        extreme += int(np.count_nonzero(np.abs(r_star) >= abs(r_obs) - 1e-12))
    p_perm = (extreme + 1) / (permutations + 1)
    return r_obs, float(p_perm), n


pairwise_corr_outputs = {}
all_corr_results = []
for cov_index, (cov_name, cov_cols) in enumerate(covariate_sets.items()):
    for pair_index, (mod1, mod2) in enumerate(combinations(MODALITIES, 2)):
        suffix1, suffix2 = MOD_SUFFIX[mod1], MOD_SUFFIX[mod2]
        for roi_index, roi in enumerate(common_rois):
            col1, col2 = f"{roi}_{suffix1}", f"{roi}_{suffix2}"
            if col1 not in wide.columns or col2 not in wide.columns:
                continue
            tmp = wide[cov_cols + [col1, col2]].dropna()
            if len(tmp) < MIN_N_ROI:
                continue
            # Deterministic, distinct random stream for each ROI and contrast.
            seed = CORR_PERM_SEED + cov_index * 1000000 + pair_index * 100000 + roi_index
            r, p, n_used = partial_corr_permutation(
                tmp[col1].to_numpy(), tmp[col2].to_numpy(),
                tmp[cov_cols].to_numpy(), N_CORR_PERMUTATIONS,
                seed, CORR_PERM_BATCH)
            all_corr_results.append({
                "pair": f"{mod1}_vs_{mod2}", "modality_1": mod1,
                "modality_2": mod2, "ROI": roi, "N": n_used,
                "r": r, "p": p, "p_perm": p,
                "covariates": cov_name,
                "n_permutations": N_CORR_PERMUTATIONS,
            })
        print(f"  Permutations complete: {cov_name} {mod1} vs {mod2}", flush=True)

if all_corr_results:
    all_df = pd.DataFrame(all_corr_results)
    # One FDR family across all three pairs and both adjustment conditions.
    all_df = add_fdr(all_df, p_col="p_perm", alpha=0.05)
    all_df["fdr_family"] = "all ROI x modality pairs x adjustment conditions"
    all_df.sort_values(["p_fdr", "p_perm"]).to_excel(
        os.path.join(OUTPUT_DIR, "03_ALL_partial_corr_permutation_GLOBAL_FDR.xlsx"),
        index=False)
    for cov_name, cov_df in all_df.groupby("covariates", sort=False):
        pairwise_corr_outputs[cov_name] = cov_df.copy()
        cov_df.to_excel(os.path.join(
            OUTPUT_DIR, f"03_ALL_partial_corr_{cov_name}_pairwise.xlsx"), index=False)
        for pair_name, pair_df in cov_df.groupby("pair", sort=False):
            pair_df = pair_df.sort_values(["p_fdr", "p_perm"])
            pair_df.to_excel(os.path.join(
                OUTPUT_DIR, f"03_partial_corr_{cov_name}_{pair_name}.xlsx"), index=False)
            print(f"  {cov_name} {pair_name}: "
                  f"{int(pair_df['sig_fdr'].sum())} FDR-sig / {len(pair_df)}", flush=True)
else:
    print("  No valid ROI correlation results.")


# =============================================================================

# ============================================================================
# HCP-MMP1.0 / fs_LR 32k PyVista cortical rendering (from BrainAging script)
# Exact ROI name mapping, never centroid-based Voronoi approximation.
# ============================================================================
R = 360
ROI_NAMES = [f"ROI_{i}" for i in range(1, R + 1)]
FILE_COORDINATES = HCP_COORDS_FILE
LEFT_MESH = RIGHT_MESH = LEFT_LABELS = RIGHT_LABELS = ""
LEFT_SULC = RIGHT_SULC = ""
ROI_LABEL_MAPPING_CSV = ""
BRAIN_CMAP = SURF_CORR_CMAP

ATLAS_URLS = {
    'LEFT_MESH': ('L.inflated.32k_fs_LR.surf.gii',
                  'https://raw.githubusercontent.com/DiedrichsenLab/fs_LR_32/master/fs_LR.32k.L.inflated.surf.gii'),
    'RIGHT_MESH': ('R.inflated.32k_fs_LR.surf.gii',
                   'https://raw.githubusercontent.com/DiedrichsenLab/fs_LR_32/master/fs_LR.32k.R.inflated.surf.gii'),
    'LEFT_LABELS': ('L.HCP-MMP1.32k_fs_LR.label.gii',
                    'https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/master/Atlases_and_parcellations/2016_Glasser_Nature_HumanConnectomeParcellation/Glasser_2016.32k.L.label.gii'),
    'RIGHT_LABELS': ('R.HCP-MMP1.32k_fs_LR.label.gii',
                     'https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/master/Atlases_and_parcellations/2016_Glasser_Nature_HumanConnectomeParcellation/Glasser_2016.32k.R.label.gii'),
}


def load_roi_reference(path):
    """Use atlas_label, not numeric ROI index, as anatomical identity."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'HCP ROI coordinate file missing: {path}')
    ref = pd.read_excel(path) if path.suffix.lower() in ('.xlsx', '.xls') else pd.read_csv(path)
    ref.columns = [str(c).strip().lower() for c in ref.columns]
    needed = {'roi_id', 'atlas_index', 'atlas_label', 'x', 'y', 'z'}
    if not needed.issubset(ref.columns):
        raise ValueError(f'Coordinate workbook missing {sorted(needed - set(ref.columns))}')
    ref['roi_id'] = ref['roi_id'].astype(str).str.strip().str.upper().str.replace(
        r'^ROI_0*([0-9]+)$', r'ROI_\1', regex=True)
    ref['atlas_label'] = ref['atlas_label'].astype(str).str.strip()
    ref['atlas_index'] = pd.to_numeric(ref['atlas_index'], errors='raise').astype(int)
    if len(ref) != R or ref.roi_id.duplicated().any() or set(ref.roi_id) != set(ROI_NAMES):
        raise ValueError('Coordinate workbook must define exactly ROI_1 ... ROI_360 once each.')
    ref = ref.set_index('roi_id').loc[ROI_NAMES].reset_index()
    if not np.array_equal(ref.atlas_index.to_numpy(), np.arange(1, R + 1)):
        raise ValueError('atlas_index does not match ROI number; review source ordering.')
    ref['hemi'] = ref.atlas_label.str.extract(r'^([LR])_', expand=False)
    if ref.hemi.isna().any() or ref.atlas_label.duplicated().any():
        raise ValueError('Atlas labels must be unique, prefixed L_ or R_.')
    if (ref.hemi.value_counts().reindex(['L','R'], fill_value=0) != 180).any():
        raise ValueError('Expected precisely 180 HCP ROIs in each hemisphere.')
    for col in ('x', 'y', 'z'):
        ref[col] = pd.to_numeric(ref[col], errors='raise')
    if not np.isfinite(ref[['x', 'y', 'z']].to_numpy()).all():
        raise ValueError('Invalid ROI centroids.')
    return ref

ROI_REFERENCE = load_roi_reference(FILE_COORDINATES) if RUN_MODULE5_SURFACE_PLOTS else None

# ======================================================================
# STEP 0: DOWNLOAD / VERIFY HCP-MMP1.0 SURFACES BEFORE THE STATISTICS
# ======================================================================
def _atlas_normalize(name):
    x = str(name).strip().replace(' ', '').casefold()
    return re.sub(r'(?i)(?:_roi|\.label)$', '', x)


def _check_atlas(paths, reference):
    """Validate 32k vertex identity and one-to-one anatomical name mapping."""
    import nibabel as nib
    records = []
    for hemi, prefix in [('L', 'LEFT'), ('R', 'RIGHT')]:
        surface = nib.load(str(paths[prefix + '_MESH']))
        label_file = nib.load(str(paths[prefix + '_LABELS']))
        if len(surface.darrays) != 2:
            raise ValueError(f'{hemi}: expected mesh vertices and triangles')
        vertex_count = int(surface.darrays[0].data.shape[0])
        faces = np.asarray(surface.darrays[1].data)
        vertex_labels = np.asarray(label_file.agg_data()).ravel().astype(int)
        if vertex_count != 32492 or len(vertex_labels) != vertex_count or faces.shape[1] != 3:
            raise ValueError(f'{hemi}: mesh and label arrays are not matching 32k vertices')
        if faces.min() < 0 or faces.max() >= vertex_count:
            raise ValueError(f'{hemi}: invalid mesh faces')
        name_table = {}
        if label_file.labeltable is None:
            raise ValueError(f'{hemi}: missing label names')
        for entry in label_file.labeltable.labels:
            key = _atlas_normalize(entry.label)
            if key in name_table:
                raise ValueError(f'{hemi}: duplicate label name {entry.label}')
            name_table[key] = int(entry.key)
        subset = reference.loc[reference.hemi == hemi]
        if len(subset) != 180:
            raise ValueError(f'{hemi}: expected 180 workbook ROIs')
        seen_ids = set()
        for row in subset.itertuples(index=False):
            name = _atlas_normalize(row.atlas_label)
            if name not in name_table:
                raise ValueError(f'{row.roi_id}: missing anatomical label {row.atlas_label}')
            code = name_table[name]
            if code in seen_ids or np.count_nonzero(vertex_labels == code) == 0:
                raise ValueError(f'{row.roi_id}: duplicate or empty label {code}')
            seen_ids.add(code)
            records.append({'roi_id':row.roi_id,'atlas_label':row.atlas_label,
                            'hemisphere':hemi,'surface_label_id':code,
                            'n_surface_vertices':int(np.count_nonzero(vertex_labels == code))})
        print(f'ATLAS VALIDATED {hemi}: 180 anatomical ROIs, 32492 mesh vertices',flush=True)
    if len(records) != 360:
        raise ValueError('Atlas ROI count different from 360')
    return pd.DataFrame(records)


def _download_atlas(url, destination):
    tmp = destination.with_name(destination.name + '.part')
    try:
        req = Request(url, headers={'User-Agent': 'Mozilla/5.0 (BrainAging-HCP-MMP1)'})
        with urlopen(req, timeout=120) as stream, tmp.open('wb') as fd:
            shutil.copyfileobj(stream, fd)
        if tmp.stat().st_size < 10000:
            raise ValueError(f'Atlas download too small: {destination.name}')
        tmp.replace(destination)
    finally:
        if tmp.exists():
            tmp.unlink()


def prepare_atlas():
    global LEFT_MESH, RIGHT_MESH, LEFT_LABELS, RIGHT_LABELS
    folder = Path(ATLAS_FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key,(filename,url) in ATLAS_URLS.items():
        path = folder / filename
        if not path.exists() or path.stat().st_size < 10000:
            if not DOWNLOAD_MISSING_ATLAS:
                raise FileNotFoundError(f'Atlas missing: {path}')
            print(f'DOWNLOADING {filename}...',flush=True)
            try:
                _download_atlas(url, path)
            except Exception as exc:
                raise RuntimeError(f'Could not download atlas {filename} from {url}. '
                                   'Check internet/firewall and try again.') from exc
        else:
            print(f'ATLAS CACHE: {filename}',flush=True)
        paths[key] = path
    try:
        audit = _check_atlas(paths, ROI_REFERENCE)
    except Exception as exc:
        raise RuntimeError('Atlas downloaded but anatomical validation failed. '
                           'Do not proceed with brain rendering.') from exc
    audit.to_csv(folder / 'HCP360_atlas_validation.csv',index=False)
    LEFT_MESH, RIGHT_MESH = str(paths['LEFT_MESH']), str(paths['RIGHT_MESH'])
    LEFT_LABELS, RIGHT_LABELS = str(paths['LEFT_LABELS']), str(paths['RIGHT_LABELS'])
    print('ATLAS READY: 360/360 labels verified before fitting',flush=True)
    return audit

ATLAS_VALIDATION = prepare_atlas() if RUN_MODULE5_SURFACE_PLOTS else None





def get_path(p):
    return Path(p).expanduser() if str(p).strip() else None


def load_vertex_labels(filename):
    """Return (vertex label codes, name->code dictionary or None)."""
    import nibabel as nib
    filename = Path(filename)
    if filename.suffix.lower() == '.npy':
        labels = np.load(filename)
        name_to_code = None
    elif filename.name.lower().endswith('.annot'):
        labels, _, names = nib.freesurfer.read_annot(str(filename), orig_ids=False)
        name_to_code = {name.decode('utf-8') if isinstance(name, bytes) else str(name): i
                        for i, name in enumerate(names)}
    elif filename.name.lower().endswith('.gii'):
        img = nib.load(str(filename))
        labels = img.agg_data()
        table = getattr(img, 'labeltable', None)
        name_to_code = ({str(item.label): int(item.key) for item in table.labels}
                        if table is not None and table.labels else None)
    else:
        raise ValueError(f'Unsupported label format: {filename}')
    labels = np.asarray(labels).squeeze()
    if labels.ndim != 1:
        raise ValueError(f'Label file must have exactly one vertex label array: {filename}')
    return labels.astype(int), name_to_code


def normalized_atlas_name(name):
    """Normalize harmless annotation suffixes only; never substitute anatomy."""
    name = str(name).strip().replace(' ', '')
    name = re.sub(r'(?i)(?:_ROI|\.label)$', '', name)
    return name.casefold()


def derive_surface_mapping(reference, left_info, right_info, manual_mapping):
    """Require bijective anatomical name match with the reference workbook."""
    info = {'L': left_info, 'R': right_info}
    override = None
    if manual_mapping is not None:
        override = pd.read_csv(manual_mapping)
        override.columns = [str(c).strip().lower() for c in override.columns]
        required = {'roi_id', 'hemi', 'label_id', 'atlas_label'}
        if not required.issubset(override.columns):
            raise ValueError('Override CSV requires roi_id,hemi,label_id,atlas_label.')
        override['roi_id'] = override.roi_id.astype(str).str.strip().str.upper()
        if len(override) != R or set(override.roi_id) != set(ROI_NAMES) or override.roi_id.duplicated().any():
            raise ValueError('Override must contain all 360 distinct ROI IDs.')
        override = override.set_index('roi_id')
    records = []
    for row in reference.itertuples(index=False):
        hemi = row.hemi
        vertex_codes, names = info[hemi]
        if names:
            name_candidates = {}
            for label_name, code in names.items():
                # Prefix annotations may be L_... or use native short names.
                key = normalized_atlas_name(label_name)
                name_candidates.setdefault(key, []).append((label_name, int(code)))
            required_names = [row.atlas_label, row.atlas_label[2:]]
            candidates = []
            for label_name in required_names:
                candidates.extend(name_candidates.get(normalized_atlas_name(label_name), []))
            candidates = list({(nm, code) for nm, code in candidates})
            if len(candidates) != 1:
                raise ValueError(f'{row.roi_id} ({row.atlas_label}, {hemi}): '
                                 f'expected one exact named surface match, found {candidates}.')
            source_name, code = candidates[0]
        else:
            if override is None:
                raise ValueError(f'{hemi} labels have no names: provide a verified '
                                 'ROI_LABEL_MAPPING_CSV including atlas_label.')
            entry = override.loc[row.roi_id]
            if str(entry.hemi).strip().upper() != hemi or str(entry.atlas_label).strip() != row.atlas_label:
                raise ValueError(f'Mapping annotation mismatch: {row.roi_id}')
            code = int(entry.label_id)
            source_name = str(entry.atlas_label)
        count = int(np.count_nonzero(vertex_codes == code))
        if count <= 0:
            raise ValueError(f'No vertices for {row.roi_id} -> {row.atlas_label} (code {code}).')
        records.append({'roi_id': row.roi_id, 'atlas_index': row.atlas_index,
                        'atlas_label': row.atlas_label, 'hemi': hemi,
                        'surface_label_name': source_name, 'label_id': code,
                        'n_surface_vertices': count, 'x': row.x, 'y': row.y, 'z': row.z,
                        'validation': 'MATCHED_BY_NAME' if names else 'VERIFIED_MANUAL_MAPPING'})
    mapping = pd.DataFrame(records)
    if mapping[['hemi', 'label_id']].duplicated().any():
        raise ValueError('Multiple source ROIs map to the same surface label.')
    return mapping


def load_optional_background(filename):
    import nibabel as nib
    filename = get_path(filename)
    if filename is None:
        return None
    if filename.suffix.lower() == '.npy':
        return np.load(filename)
    if filename.name.lower().endswith('.gii'):
        return nib.load(str(filename)).agg_data()
    return nib.freesurfer.read_morph_data(str(filename))


def _matplotlib_brain_view(mesh_path, data, hemisphere, view, bg_map, norm):
    """Fallback: old-style Nilearn 3D view, compatible with Nilearn 0.14+."""
    import nilearn.plotting as plotting
    fig = plt.figure(figsize=(6.6, 4.4), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')
    plotting.plot_surf_stat_map(
        str(mesh_path), data, hemi=('left' if hemisphere == 'L' else 'right'),
        view=view, bg_map=bg_map, cmap=BRAIN_CMAP,
        symmetric_cbar=True, vmin=norm.vmin, vmax=norm.vmax,
        colorbar=False, axes=ax, figure=fig, engine='matplotlib')
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba()).copy()[:, :, :3]
    plt.close(fig)
    return buf


def _pyvista_brain_view(mesh_path, data, hemisphere, view, norm):
    """Offscreen, high-resolution render with light/shadow and a fitted camera.

    Uses inflated cortex to make gyri/sulci and ROI differences visible.
    No spatial smoothing is applied: every vertex receives its ROI's exact beta.
    """
    import nibabel as nib
    import pyvista as pv
    img = nib.load(str(mesh_path))
    xyz = np.asarray(img.darrays[0].data, dtype=float)
    tri = np.asarray(img.darrays[1].data, dtype=np.int64)
    # PyVista uses padded connectivity: [3, v1, v2, v3, ...].
    faces = np.column_stack((np.full(len(tri), 3), tri)).ravel()
    mesh = pv.PolyData(xyz, faces)
    cmap = plt.get_cmap(BRAIN_CMAP)
    normalized = norm(np.nan_to_num(data, nan=0.))
    rgba = cmap(np.clip(normalized, 0, 1))
    colors = np.asarray(np.round(255*rgba[:, :3]), dtype=np.uint8)
    # Gray for medial-wall/unparcellated cortex.
    colors[~np.isfinite(data)] = (174, 174, 174)
    mesh.point_data['rgb_values'] = colors
    plotter = pv.Plotter(off_screen=True, window_size=BRAIN_RENDER_RESOLUTION)
    try:
        plotter.set_background('white')
        plotter.enable_anti_aliasing('ssaa')
        plotter.add_mesh(mesh, scalars='rgb_values', rgb=True,
                         smooth_shading=True, show_edges=False,
                         ambient=.30, diffuse=.70, specular=.09,
                         specular_power=18, lighting=True)
        center = np.array(mesh.center, dtype=float)
        bounds = mesh.bounds
        extent_y = bounds[3]-bounds[2]
        extent_z = bounds[5]-bounds[4]
        extent_x = bounds[1]-bounds[0]
        distance = max(extent_y, extent_z, extent_x)*4
        # The chosen side determines whether the outer/inner cortex is seen.
        outer_sign = -1 if hemisphere == 'L' else 1
        sign = outer_sign if view == 'lateral' else -outer_sign
        camera = (center + np.array([sign*distance, 0, 0])).tolist()
        plotter.camera_position = [camera, center.tolist(), [0, 0, 1]]
        plotter.camera.parallel_projection = True
        # Camera fit accounts for actual cortical aspect ratio and panel aspect.
        panel_aspect = BRAIN_RENDER_RESOLUTION[0] / BRAIN_RENDER_RESOLUTION[1]
        plotter.camera.parallel_scale = .58 * max(extent_z, extent_y/panel_aspect)
        plotter.reset_camera_clipping_range()
        snap = plotter.screenshot(return_img=True)
    finally:
        plotter.close()
    return np.asarray(snap)[..., :3]




def plot_module5_parcellated_surface(stats_df, output_name, title_prefix, stat_col="r"):
    """Render 4 anatomical HCP-MMP1.0 32k cortical views with PyVista."""
    left_info = load_vertex_labels(LEFT_LABELS)
    right_info = load_vertex_labels(RIGHT_LABELS)
    mapping = derive_surface_mapping(ROI_REFERENCE, left_info, right_info, None)
    vertex_labels = {'L': left_info[0], 'R': right_info[0]}
    mesh_paths = {'L': LEFT_MESH, 'R': RIGHT_MESH}
    # Explicitly gray all non-significant parcels and the medial wall.
    vertex_data = {h: np.full(len(vertex_labels[h]), np.nan) for h in ('L', 'R')}
    roi_values = stats_df.set_index('ROI')[stat_col].to_dict()
    for row in mapping.itertuples(index=False):
        val = roi_values.get(row.roi_id, np.nan)
        if np.isfinite(val):
            vertex_data[row.hemi][vertex_labels[row.hemi] == row.label_id] = float(val)
    norm = TwoSlopeNorm(vmin=-SURF_CORR_FIXED_VABS, vcenter=0,
                        vmax=SURF_CORR_FIXED_VABS)
    views = [('L', 'lateral', 'Left lateral'),
             ('L', 'medial', 'Left medial'),
             ('R', 'lateral', 'Right lateral'),
             ('R', 'medial', 'Right medial')]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), facecolor='white')
    for ax, (hemi, view, label) in zip(axes.flat, views):
        if BRAIN_RENDER_BACKEND == 'pyvista':
            img = _pyvista_brain_view(mesh_paths[hemi], vertex_data[hemi], hemi, view, norm)
        elif BRAIN_RENDER_BACKEND == 'matplotlib':
            img = _matplotlib_brain_view(mesh_paths[hemi], vertex_data[hemi],
                                         hemi, view, None, norm)
        else:
            raise ValueError('BRAIN_RENDER_BACKEND must be pyvista or matplotlib')
        ax.imshow(img, interpolation='lanczos')
        ax.set_title(label, fontsize=11, pad=1)
        ax.axis('off')
    fig.subplots_adjust(left=.015, right=.985, top=.90, bottom=.105,
                        wspace=.015, hspace=.055)
    fig.suptitle(title_prefix, fontsize=14, y=.965)
    sm = ScalarMappable(norm=norm, cmap=BRAIN_CMAP)
    sm.set_array([])
    cax = fig.add_axes([.285, .067, .43, .018])
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_ticks([-.4, -.2, 0, .2, .4])
    cb.set_label('Partial Pearson r (permutation p, global FDR < 0.05)', fontsize=10)
    base = Path(OUTPUT_DIR) / output_name
    for ext in ('png', 'pdf'):
        fig.savefig(str(base) + '.' + ext, dpi=BRAIN_SAVE_DPI,
                    bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'    Saved {output_name}.png and .pdf')


if RUN_MODULE5_SURFACE_PLOTS:
    covariate_title = {'age_sex': 'Age, Sex', 'sex': 'Sex'}
    for cov_name, combined_df in pairwise_corr_outputs.items():
        for pair_name in sorted(combined_df['pair'].unique()):
            tmp_pair = combined_df[combined_df['pair'] == pair_name].copy()
            tmp_pair = tmp_pair.merge(
                hcp_coords[['roi_id', 'atlas_label', 'hemi']],
                left_on='ROI', right_on='roi_id', how='left')
            sig_df = tmp_pair[tmp_pair['sig_fdr'] == True].copy()
            sig_df = sig_df.dropna(subset=['atlas_label', 'hemi', 'r'])
            if sig_df.empty:
                print(f'    No FDR-sig for {pair_name} | {cov_name}')
                continue
            plot_module5_parcellated_surface(
                sig_df,
                output_name=f'03_surface_partial_corr_{cov_name}_{pair_name}_HCP32k_PyVista',
                title_prefix=f'Partial correlation ({pair_name.replace("_vs_", " vs ")} | '
                             f'{covariate_title.get(cov_name, cov_name)})',
            )
else:
    print('  Surface plots disabled; continuing to cross-prediction.')

# MÓDULO 6 — CROSS-PREDICTION
# =============================================================================
# For each ordered source→target direction:
#   Baseline: target_z ~ Age + Sex
#   Full:     target_z ~ Age + Sex + source_z
#
# Prediction performance is evaluated out of sample with shuffled K-fold
# cross-validation. Equivalence is evaluated with paired TOST at two levels:
#   1) direction level: paired subject-mean errors across subjects;
#   2) subject level: paired ROI errors within each subject (sensitivity analysis).
# The incremental source effect is additionally tested ROI-wise in the complete
# sample with a nested-model F test.
# =============================================================================
print("\nMÓDULO 6 — Cross-prediction analysis")

cross_prediction_csv = os.path.join(
    OUTPUT_DIR,
    "04_cross_prediction_errors_CV_AGE_SEX_vs_AGE_SEX_SOURCE_ordered_pairs.csv"
)
if os.path.exists(cross_prediction_csv):
    os.remove(cross_prediction_csv)

first_write             = True
age_association_rows    = []
summary_rows            = []
direction_tost_rows     = []
plot_subject_rows_all   = []
roi_scatter_frames      = []
model_performance_rows  = []
performance_wide_rows   = []

for source_mod, target_mod in permutations(MODALITIES, 2):
    source_suffix = MOD_SUFFIX[source_mod]
    target_suffix = MOD_SUFFIX[target_mod]
    direction     = f"{source_mod}_to_{target_mod}"
    print(f"  {direction}")

    direction_error_chunks = []
    direction_roi_summary  = []

    for roi in common_rois:
        # Use raw ROI columns here. Standardization is performed separately
        # inside each training fold by cross_validated_predictions_foldwise_z().
        source_col = f"{roi}_{source_suffix}"
        target_col = f"{roi}_{target_suffix}"

        needed = ["ID", "Age", "sex_encoded", source_col, target_col]
        if not all(c in wide.columns for c in needed):
            continue

        tmp = wide[needed].dropna().copy()
        if len(tmp) < MIN_N_ROI:
            continue

        tmp = tmp.rename(columns={
            source_col: "source_value",
            target_col: "target_value",
        })

        try:
            age_values = tmp["Age"].to_numpy(dtype=float)
            sex_values = tmp["sex_encoded"].to_numpy(dtype=float)
            source_raw = tmp["source_value"].to_numpy(dtype=float)
            target_raw = tmp["target_value"].to_numpy(dtype=float)

            # Leakage-free held-out predictions. Source, target and age are
            # standardized using the training subjects in each fold only.
            y, pred_null, pred_base, pred_full, n_splits = (
                cross_validated_predictions_foldwise_z(
                    age=age_values,
                    sex=sex_values,
                    source_raw=source_raw,
                    target_raw=target_raw,
                    n_splits=CROSSVAL_FOLDS,
                    random_state=CROSSVAL_RANDOM_STATE,
                )
            )

            valid_cv = (
                np.isfinite(y)
                & np.isfinite(pred_null)
                & np.isfinite(pred_base)
                & np.isfinite(pred_full)
            )
            if valid_cv.sum() < MIN_N_ROI:
                continue

            # All folds should normally cover every row. This safeguard keeps
            # downstream arrays aligned if a zero-variance training fold occurs.
            tmp = tmp.loc[valid_cv].reset_index(drop=True)
            y = y[valid_cv]
            pred_null = pred_null[valid_cv]
            pred_base = pred_base[valid_cv]
            pred_full = pred_full[valid_cv]
            age_values = age_values[valid_cv]
            sex_values = sex_values[valid_cv]
            source_raw = source_raw[valid_cv]
            target_raw = target_raw[valid_cv]

            err_null = (y - pred_null) ** 2
            err_base = (y - pred_base) ** 2
            err_full = (y - pred_full) ** 2
            improvement = err_base - err_full

            mse_base = float(np.mean(err_base))
            mse_full = float(np.mean(err_full))
            delta = mse_base - mse_full
            pct = 100.0 * delta / mse_base if mse_base > 0 else np.nan

            # Nested-model inference on the complete sample. This tests whether
            # source_value explains target variance beyond Age+Sex.
            infer_df = pd.DataFrame({
                "Age": age_values,
                "sex_encoded": sex_values,
                "source_value": source_raw,
                "target_value": target_raw,
            })
            infer_df[["source_value", "target_value"]] = StandardScaler().fit_transform(
                infer_df[["source_value", "target_value"]]
            )
            X_base_sm = add_constant(
                infer_df[["Age", "sex_encoded"]], has_constant="add"
            )
            X_full_sm = add_constant(
                infer_df[["Age", "sex_encoded", "source_value"]],
                has_constant="add",
            )
            fit_base = OLS(infer_df["target_value"], X_base_sm).fit()
            fit_full = OLS(infer_df["target_value"], X_full_sm).fit()
            f_incremental, p_incremental, df_incremental = (
                fit_full.compare_f_test(fit_base)
            )

            p_source = float(fit_full.pvalues.get("source_value", np.nan))
            p_age = float(fit_base.pvalues.get("Age", np.nan))

            try:
                delta_model = OLS(
                    improvement, np.ones((len(improvement), 1))
                ).fit()
                beta_imp = float(delta_model.params[0])
                p_imp = float(delta_model.pvalues[0])
            except Exception:
                beta_imp = np.nan
                p_imp = np.nan

            try:
                imp_df = pd.DataFrame({
                    "delta_error_improvement": improvement,
                    "Age": tmp["Age"].to_numpy(dtype=float),
                    "sex_encoded": tmp["sex_encoded"].to_numpy(dtype=float),
                })
                imp_model = OLS.from_formula(
                    "delta_error_improvement ~ Age + sex_encoded",
                    data=imp_df,
                ).fit()
                beta_age_imp = float(imp_model.params.get("Age", np.nan))
                p_age_imp = float(imp_model.pvalues.get("Age", np.nan))
            except Exception:
                beta_age_imp = np.nan
                p_age_imp = np.nan

            err_long = pd.DataFrame({
                "direction": direction,
                "source_modality": source_mod,
                "target_modality": target_mod,
                "ROI": roi,
                "ID": tmp["ID"].values,
                "Age": age_values,
                "sex_encoded": sex_values,
                "source_value_raw": source_raw,
                "observed_target_foldwise_z": y,
                "observed_target": y,
                "pred_null_cv": pred_null,
                "pred_age_sex_cv": pred_base,
                "pred_age_sex_source_cv": pred_full,
                "squared_error_null_cv": err_null,
                "squared_error_age_sex_cv": err_base,
                "squared_error_age_sex_source_cv": err_full,
                "delta_error_improvement_cv": improvement,
            })
            err_long.to_csv(
                cross_prediction_csv,
                mode="w" if first_write else "a",
                header=first_write,
                index=False,
            )
            first_write = False

            direction_error_chunks.append(
                err_long[[
                    "direction", "source_modality", "target_modality",
                    "ROI", "ID", "Age",
                    "observed_target",
                    "pred_null_cv",
                    "pred_age_sex_cv",
                    "pred_age_sex_source_cv",
                    "squared_error_null_cv",
                    "squared_error_age_sex_cv",
                    "squared_error_age_sex_source_cv",
                    "delta_error_improvement_cv",
                ]]
            )

            age_association_rows.append({
                "direction": direction,
                "source_modality": source_mod,
                "target_modality": target_mod,
                "ROI": roi,
                "N": len(tmp),
                "cv_folds": n_splits,
                "mse_age_sex_cv": mse_base,
                "mse_age_sex_source_cv": mse_full,
                "delta_mse_improvement_cv": delta,
                "percent_mse_improvement_cv": pct,
                "f_incremental_source": float(f_incremental),
                "df_incremental_source": float(df_incremental),
                "p_incremental_source": float(p_incremental),
                "p_source_coefficient": p_source,
                "p_age_baseline": p_age,
                "beta_error_improvement_cv": beta_imp,
                "p_error_improvement_cv": p_imp,
                "beta_age_improvement_cv": beta_age_imp,
                "p_age_improvement_cv": p_age_imp,
                "baseline_intercept": float(fit_base.params.get("const", np.nan)),
                "baseline_age_coef": float(fit_base.params.get("Age", np.nan)),
                "baseline_sex_coef": float(fit_base.params.get("sex_encoded", np.nan)),
                "full_intercept": float(fit_full.params.get("const", np.nan)),
                "full_age_coef": float(fit_full.params.get("Age", np.nan)),
                "full_sex_coef": float(fit_full.params.get("sex_encoded", np.nan)),
                "full_source_coef": float(fit_full.params.get("source_value", np.nan)),
            })

            direction_roi_summary.append({
                "ROI": roi,
                "N": len(tmp),
                "mse_age_sex_cv": mse_base,
                "mse_age_sex_source_cv": mse_full,
                "delta_mse_improvement_cv": delta,
                "percent_mse_improvement_cv": pct,
                "p_incremental_source": float(p_incremental),
                "p_age_baseline": p_age,
            })

        except Exception as e:
            print(f"    Skipping {direction} | {roi}: {e}")
            continue

    if not direction_error_chunks:
        continue

    dir_errors = pd.concat(direction_error_chunks, ignore_index=True)

    # -------------------------------------------------------------------------
    # Direction-level model-performance table. Metrics are calculated from all
    # held-out subject × ROI predictions pooled within each ordered direction.
    # This produces two directly comparable rows per direction: Baseline and Full.
    # -------------------------------------------------------------------------
    direction_label = (
        f"{MOD_LABEL[source_mod]} \u2192 {MOD_LABEL[target_mod]}"
    )
    model_specs = [
        ("Baseline", "Age + Sex", "pred_age_sex_cv"),
        ("Full", "Age + Sex + source modality",
         "pred_age_sex_source_cv"),
    ]
    direction_metrics = {}

    for model_name, predictors, prediction_col in model_specs:
        perf = regression_performance(
            dir_errors["observed_target"],
            dir_errors[prediction_col],
        )
        perf.update({
            "direction": direction,
            "direction_label": direction_label,
            "source_modality": source_mod,
            "source_label": MOD_LABEL[source_mod],
            "target_modality": target_mod,
            "target_label": MOD_LABEL[target_mod],
            "model": model_name,
            "predictors": predictors,
            "evaluation": (
                f"{CROSSVAL_FOLDS}-fold shuffled cross-validation; "
                "training-fold z-scaling; pooled held-out subject x ROI predictions"
            ),
            "n_subjects": int(dir_errors["ID"].nunique()),
            "n_rois": int(dir_errors["ROI"].nunique()),
        })
        model_performance_rows.append(perf)
        direction_metrics[model_name] = perf

    baseline_perf = direction_metrics["Baseline"]
    full_perf = direction_metrics["Full"]

    def _percent_reduction(baseline_value, full_value):
        return (
            100.0 * (baseline_value - full_value) / baseline_value
            if np.isfinite(baseline_value) and baseline_value != 0
            else np.nan
        )

    performance_wide_rows.append({
        "direction": direction,
        "direction_label": direction_label,
        "source_modality": source_mod,
        "source_label": MOD_LABEL[source_mod],
        "target_modality": target_mod,
        "target_label": MOD_LABEL[target_mod],
        "n_subjects": baseline_perf["n_subjects"],
        "n_rois": baseline_perf["n_rois"],
        "n_predictions": baseline_perf["n_predictions"],
        "baseline_mse": baseline_perf["mse"],
        "full_mse": full_perf["mse"],
        "delta_mse_baseline_minus_full": (
            baseline_perf["mse"] - full_perf["mse"]
        ),
        "percent_mse_improvement": _percent_reduction(
            baseline_perf["mse"], full_perf["mse"]
        ),
        "baseline_rmse": baseline_perf["rmse"],
        "full_rmse": full_perf["rmse"],
        "delta_rmse_baseline_minus_full": (
            baseline_perf["rmse"] - full_perf["rmse"]
        ),
        "percent_rmse_improvement": _percent_reduction(
            baseline_perf["rmse"], full_perf["rmse"]
        ),
        "baseline_mae": baseline_perf["mae"],
        "full_mae": full_perf["mae"],
        "delta_mae_baseline_minus_full": (
            baseline_perf["mae"] - full_perf["mae"]
        ),
        "percent_mae_improvement": _percent_reduction(
            baseline_perf["mae"], full_perf["mae"]
        ),
        "baseline_median_absolute_error": baseline_perf[
            "median_absolute_error"
        ],
        "full_median_absolute_error": full_perf[
            "median_absolute_error"
        ],
        "baseline_r2": baseline_perf["r2"],
        "full_r2": full_perf["r2"],
        "delta_r2_full_minus_baseline": (
            full_perf["r2"] - baseline_perf["r2"]
        ),
        "baseline_pearson_r": baseline_perf[
            "pearson_r_observed_predicted"
        ],
        "full_pearson_r": full_perf[
            "pearson_r_observed_predicted"
        ],
        "delta_pearson_r_full_minus_baseline": (
            full_perf["pearson_r_observed_predicted"]
            - baseline_perf["pearson_r_observed_predicted"]
        ),
        "baseline_explained_variance": baseline_perf[
            "explained_variance"
        ],
        "full_explained_variance": full_perf[
            "explained_variance"
        ],
        "delta_explained_variance_full_minus_baseline": (
            full_perf["explained_variance"]
            - baseline_perf["explained_variance"]
        ),
        "baseline_bias_predicted_minus_observed": baseline_perf[
            "mean_error_predicted_minus_observed"
        ],
        "full_bias_predicted_minus_observed": full_perf[
            "mean_error_predicted_minus_observed"
        ],
        "baseline_normalized_rmse": baseline_perf[
            "normalized_rmse_target_sd"
        ],
        "full_normalized_rmse": full_perf[
            "normalized_rmse_target_sd"
        ],
    })

    subj_plot_df = dir_errors.groupby(
        ["direction", "source_modality", "target_modality", "ID", "Age"],
        observed=True,
    ).agg(
        squared_error_null_cv=("squared_error_null_cv", "mean"),
        squared_error_age_sex_cv=("squared_error_age_sex_cv", "mean"),
        squared_error_age_sex_source_cv=(
            "squared_error_age_sex_source_cv", "mean"
        ),
        delta_error_improvement_cv=("delta_error_improvement_cv", "mean"),
        n_rois=("ROI", "nunique"),
    ).reset_index()

    # Subject-level predictive significance. Each participant contributes one
    # mean squared error across ROIs, preserving the within-subject dependence.
    baseline_vs_null_test = paired_sign_flip_test(
        subj_plot_df["squared_error_null_cv"]
        - subj_plot_df["squared_error_age_sex_cv"],
        random_state=(
            SIGNIFICANCE_RANDOM_STATE
            + sum(ord(ch) for ch in direction + "_baseline")
        ),
        alternative="greater",
    )
    full_vs_null_test = paired_sign_flip_test(
        subj_plot_df["squared_error_null_cv"]
        - subj_plot_df["squared_error_age_sex_source_cv"],
        random_state=(
            SIGNIFICANCE_RANDOM_STATE
            + sum(ord(ch) for ch in direction + "_full")
        ),
        alternative="greater",
    )
    full_vs_baseline_test = paired_sign_flip_test(
        subj_plot_df["squared_error_age_sex_cv"]
        - subj_plot_df["squared_error_age_sex_source_cv"],
        random_state=(
            SIGNIFICANCE_RANDOM_STATE
            + sum(ord(ch) for ch in direction + "_incremental")
        ),
        alternative="greater",
    )

    subject_null_mse = float(subj_plot_df["squared_error_null_cv"].mean())
    for model_name, model_error_col, test_result in [
        ("Baseline", "squared_error_age_sex_cv", baseline_vs_null_test),
        ("Full", "squared_error_age_sex_source_cv", full_vs_null_test),
    ]:
        model_subject_mse = float(subj_plot_df[model_error_col].mean())
        direction_metrics[model_name].update({
            "subject_mean_null_mse": subject_null_mse,
            "subject_mean_model_mse": model_subject_mse,
            "subject_mean_mse_reduction_vs_null": (
                subject_null_mse - model_subject_mse
            ),
            "subject_percent_mse_reduction_vs_null": (
                100.0 * (subject_null_mse - model_subject_mse) / subject_null_mse
                if subject_null_mse > 0 else np.nan
            ),
            "p_model_better_than_null": test_result["p_permutation"],
            "model_vs_null_n_subjects": test_result["n_pairs"],
            "model_vs_null_n_permutations": test_result["n_permutations"],
            "model_significance_test": (
                "one-sided paired subject-level sign-flip permutation test; "
                "null MSE minus model MSE"
            ),
        })

    performance_wide_rows[-1].update({
        "subject_mean_null_mse": subject_null_mse,
        "baseline_subject_mean_mse": float(
            subj_plot_df["squared_error_age_sex_cv"].mean()
        ),
        "full_subject_mean_mse": float(
            subj_plot_df["squared_error_age_sex_source_cv"].mean()
        ),
        "baseline_p_model_better_than_null": baseline_vs_null_test[
            "p_permutation"
        ],
        "full_p_model_better_than_null": full_vs_null_test[
            "p_permutation"
        ],
        "p_full_better_than_baseline": full_vs_baseline_test[
            "p_permutation"
        ],
        "mean_subject_mse_improvement_full_vs_baseline": (
            full_vs_baseline_test["mean_paired_difference"]
        ),
        "median_subject_mse_improvement_full_vs_baseline": (
            full_vs_baseline_test["median_paired_difference"]
        ),
        "significance_n_subjects": full_vs_baseline_test["n_pairs"],
        "significance_n_permutations": full_vs_baseline_test[
            "n_permutations"
        ],
        "incremental_significance_test": (
            "one-sided paired subject-level sign-flip permutation test; "
            "Baseline MSE minus Full MSE"
        ),
    })

    plot_subject_rows_all.append(subj_plot_df)
    subj_plot_df.to_excel(
        os.path.join(
            OUTPUT_DIR,
            f"04c_cross_prediction_subject_mean_errors_{safe_name(direction)}.xlsx",
        ),
        index=False,
    )

    if direction_roi_summary:
        roi_mse_df = pd.DataFrame(direction_roi_summary).copy()
        roi_mse_df["direction"] = direction
        roi_mse_df["source_modality"] = source_mod
        roi_mse_df["target_modality"] = target_mod
        roi_scatter_frames.append(roi_mse_df.copy())
        roi_mse_df.to_excel(
            os.path.join(
                OUTPUT_DIR,
                f"04d_scatter_MSE_values_{safe_name(direction)}_ROImean.xlsx",
            ),
            index=False,
        )

    # Direction-level TOST: each pair is one subject's mean error across ROIs.
    direction_tost = paired_tost_equivalence(
        subj_plot_df["squared_error_age_sex_cv"],
        subj_plot_df["squared_error_age_sex_source_cv"],
        equivalence_margin_percent=EQUIVALENCE_MARGIN_PERCENT,
        alpha=TOST_ALPHA,
    )
    direction_tost.update({
        "analysis_level": "direction_across_subjects",
        "direction": direction,
        "source_modality": source_mod,
        "target_modality": target_mod,
    })
    direction_tost_rows.append(direction_tost)
    performance_wide_rows[-1].update({
        "p_tost_equivalence": direction_tost["p_tost_equivalence"],
        "equivalent_within_margin_raw": direction_tost[
            "equivalent_within_margin"
        ],
        "equivalence_margin_percent": direction_tost[
            "equivalence_margin_percent"
        ],
    })

    summary_rows.append({
        "direction": direction,
        "source_modality": source_mod,
        "target_modality": target_mod,
        "mean_mse_age_sex_cv": float(
            subj_plot_df["squared_error_age_sex_cv"].mean()
        ),
        "mean_mse_age_sex_source_cv": float(
            subj_plot_df["squared_error_age_sex_source_cv"].mean()
        ),
        "mean_delta_error_improvement_cv": float(
            subj_plot_df["delta_error_improvement_cv"].mean()
        ),
        "median_delta_error_improvement_cv": float(
            subj_plot_df["delta_error_improvement_cv"].median()
        ),
        "n_subjects": int(subj_plot_df["ID"].nunique()),
        "mean_n_rois_per_subject": float(subj_plot_df["n_rois"].mean()),
        "n_rois_with_results": len(direction_roi_summary),
        "direction_tost_mean_difference_baseline_minus_full": direction_tost[
            "mean_difference_baseline_minus_full"
        ],
        "direction_tost_mean_difference_percent_baseline": direction_tost[
            "mean_difference_percent_baseline"
        ],
        "direction_tost_ci90_difference_low": direction_tost[
            "ci90_difference_low"
        ],
        "direction_tost_ci90_difference_high": direction_tost[
            "ci90_difference_high"
        ],
        "equivalence_margin_percent": direction_tost[
            "equivalence_margin_percent"
        ],
        "direction_tost_equivalence_margin_raw": direction_tost[
            "equivalence_margin_raw"
        ],
        "direction_p_tost_equivalence": direction_tost[
            "p_tost_equivalence"
        ],
        "direction_equivalent_within_margin": direction_tost[
            "equivalent_within_margin"
        ],
    })

if model_performance_rows:
    performance_long_df = pd.DataFrame(model_performance_rows)
    performance_long_cols = [
        "direction_label", "direction",
        "source_label", "source_modality",
        "target_label", "target_modality",
        "model", "predictors", "evaluation",
        "n_subjects", "n_rois", "n_predictions",
        "mse", "rmse", "mae", "median_absolute_error",
        "r2", "pearson_r_observed_predicted", "explained_variance",
        "mean_error_predicted_minus_observed", "residual_sd",
        "normalized_rmse_target_sd",
        "subject_mean_null_mse", "subject_mean_model_mse",
        "subject_mean_mse_reduction_vs_null",
        "subject_percent_mse_reduction_vs_null",
        "p_model_better_than_null",
        "model_vs_null_n_subjects", "model_vs_null_n_permutations",
        "model_significance_test",
    ]

    # FDR across the 12 reported model rows (6 directions x 2 models).
    performance_long_df["p_fdr_model_better_than_null"] = np.nan
    performance_long_df["significant_fdr_model_better_than_null"] = False
    p_model = pd.to_numeric(
        performance_long_df["p_model_better_than_null"], errors="coerce"
    )
    ok_model = p_model.notna()
    if ok_model.sum() > 0:
        p_model_fdr = multipletests(
            p_model.loc[ok_model], method="fdr_bh"
        )[1]
        performance_long_df.loc[
            ok_model, "p_fdr_model_better_than_null"
        ] = p_model_fdr
        performance_long_df.loc[
            ok_model, "significant_fdr_model_better_than_null"
        ] = p_model_fdr < SIGNIFICANCE_ALPHA

    # Keep the adjusted columns adjacent to the raw predictive p-value.
    raw_p_idx = performance_long_cols.index("p_model_better_than_null")
    performance_long_cols[raw_p_idx + 1:raw_p_idx + 1] = [
        "p_fdr_model_better_than_null",
        "significant_fdr_model_better_than_null",
    ]

    performance_long_df = performance_long_df[performance_long_cols].sort_values(
        ["target_label", "source_label", "model"]
    ).reset_index(drop=True)

    performance_wide_df = pd.DataFrame(performance_wide_rows).sort_values(
        ["target_label", "source_label"]
    ).reset_index(drop=True)

    # FDR across the six Full-vs-Baseline incremental tests.
    performance_wide_df["p_fdr_full_better_than_baseline"] = np.nan
    performance_wide_df["significant_fdr_full_better_than_baseline"] = False
    p_incremental = pd.to_numeric(
        performance_wide_df["p_full_better_than_baseline"], errors="coerce"
    )
    ok_incremental = p_incremental.notna()
    if ok_incremental.sum() > 0:
        p_incremental_fdr = multipletests(
            p_incremental.loc[ok_incremental], method="fdr_bh"
        )[1]
        performance_wide_df.loc[
            ok_incremental, "p_fdr_full_better_than_baseline"
        ] = p_incremental_fdr
        performance_wide_df.loc[
            ok_incremental, "significant_fdr_full_better_than_baseline"
        ] = p_incremental_fdr < SIGNIFICANCE_ALPHA

    # FDR across the six TOST equivalence tests, also retained in this workbook.
    performance_wide_df["p_fdr_tost_equivalence"] = np.nan
    performance_wide_df["equivalent_fdr_within_margin"] = False
    p_tost_perf = pd.to_numeric(
        performance_wide_df["p_tost_equivalence"], errors="coerce"
    )
    ok_tost_perf = p_tost_perf.notna()
    if ok_tost_perf.sum() > 0:
        p_tost_fdr = multipletests(
            p_tost_perf.loc[ok_tost_perf], method="fdr_bh"
        )[1]
        performance_wide_df.loc[
            ok_tost_perf, "p_fdr_tost_equivalence"
        ] = p_tost_fdr
        performance_wide_df.loc[
            ok_tost_perf, "equivalent_fdr_within_margin"
        ] = p_tost_fdr < TOST_ALPHA

    # Bring the model-vs-null adjusted p-values into the six-row comparison table.
    model_inference = performance_long_df[[
        "direction", "model",
        "p_model_better_than_null",
        "p_fdr_model_better_than_null",
        "significant_fdr_model_better_than_null",
    ]].copy()
    baseline_inference = model_inference[
        model_inference["model"] == "Baseline"
    ].drop(columns="model").rename(columns={
        "p_model_better_than_null": "baseline_p_model_better_than_null_check",
        "p_fdr_model_better_than_null": "baseline_p_fdr_model_better_than_null",
        "significant_fdr_model_better_than_null": (
            "baseline_significant_fdr_model_better_than_null"
        ),
    })
    full_inference = model_inference[
        model_inference["model"] == "Full"
    ].drop(columns="model").rename(columns={
        "p_model_better_than_null": "full_p_model_better_than_null_check",
        "p_fdr_model_better_than_null": "full_p_fdr_model_better_than_null",
        "significant_fdr_model_better_than_null": (
            "full_significant_fdr_model_better_than_null"
        ),
    })
    performance_wide_df = performance_wide_df.merge(
        baseline_inference, on="direction", how="left"
    ).merge(full_inference, on="direction", how="left")
    performance_wide_df = performance_wide_df.drop(columns=[
        "baseline_p_model_better_than_null_check",
        "full_p_model_better_than_null_check",
    ])

    performance_output = os.path.join(
        OUTPUT_DIR,
        "04g_cross_prediction_model_performance_baseline_vs_full.xlsx",
    )
    with pd.ExcelWriter(performance_output) as writer:
        performance_long_df.to_excel(
            writer, sheet_name="Performance_long", index=False
        )
        performance_wide_df.to_excel(
            writer, sheet_name="Baseline_vs_Full", index=False
        )
        pd.DataFrame({
            "item": [
                "Model significance",
                "Incremental significance",
                "FDR families",
                "Independence unit",
                "Preprocessing",
            ],
            "description": [
                (
                    "Baseline and Full are each compared with a fold-specific "
                    "mean-prediction null model using a one-sided paired sign-flip "
                    "test on subject-mean MSE."
                ),
                (
                    "Full is compared with Baseline using a one-sided paired "
                    "sign-flip test on subject-mean MSE."
                ),
                (
                    "Benjamini-Hochberg FDR is applied across 12 model-vs-null "
                    "tests, across 6 Full-vs-Baseline tests, and separately across "
                    "6 TOST equivalence tests."
                ),
                (
                    "Each participant contributes one mean MSE across available "
                    "ROIs; pooled subject x ROI predictions are not treated as "
                    "independent for inference."
                ),
                (
                    "Target, source and age are standardized using training-fold "
                    "parameters only; held-out subjects do not inform scaling."
                ),
            ],
        }).to_excel(writer, sheet_name="Inference_notes", index=False)

    performance_long_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "04g_cross_prediction_model_performance_long.csv",
        ),
        index=False,
    )
    performance_wide_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "04g_cross_prediction_model_performance_wide.csv",
        ),
        index=False,
    )

    print(
        "  Saved: 04g_cross_prediction_model_performance_baseline_vs_full.xlsx"
    )
    print("\n  Cross-prediction model performance (held-out CV):")
    print(
        performance_wide_df[[
            "direction_label",
            "baseline_mse", "full_mse", "percent_mse_improvement",
            "baseline_r2", "full_r2",
            "baseline_pearson_r", "full_pearson_r",
            "baseline_p_fdr_model_better_than_null",
            "full_p_fdr_model_better_than_null",
            "p_fdr_full_better_than_baseline",
        ]].round(4).to_string(index=False)
    )

if age_association_rows:
    cp_roi_df = pd.DataFrame(age_association_rows)

    # Direction-wise FDR is the relevant family for each source→target test.
    for out_prefix, p_col in [
        ("source_incremental", "p_incremental_source"),
        ("age_baseline", "p_age_baseline"),
        ("error_improvement_cv", "p_error_improvement_cv"),
        ("age_improvement_cv", "p_age_improvement_cv"),
    ]:
        cp_roi_df[f"p_fdr_{out_prefix}"] = np.nan
        cp_roi_df[f"sig_fdr_{out_prefix}"] = False
        for direction, idx in cp_roi_df.groupby("direction").groups.items():
            pvals_dir = pd.to_numeric(
                cp_roi_df.loc[idx, p_col], errors="coerce"
            )
            ok = pvals_dir.notna()
            if ok.sum() == 0:
                continue
            corrected = multipletests(pvals_dir.loc[ok], method="fdr_bh")[1]
            cp_roi_df.loc[pvals_dir.loc[ok].index, f"p_fdr_{out_prefix}"] = corrected
            cp_roi_df.loc[
                pvals_dir.loc[ok].index, f"sig_fdr_{out_prefix}"
            ] = corrected < 0.05

    cp_roi_df = cp_roi_df.sort_values(
        ["direction", "p_fdr_source_incremental", "p_incremental_source"]
    ).reset_index(drop=True)
    cp_roi_df.to_excel(
        os.path.join(
            OUTPUT_DIR,
            "04_cross_prediction_ROI_level_CV_AGE_SEX_vs_AGE_SEX_SOURCE.xlsx",
        ),
        index=False,
    )
    print(
        "  Saved: "
        "04_cross_prediction_ROI_level_CV_AGE_SEX_vs_AGE_SEX_SOURCE.xlsx"
    )

if plot_subject_rows_all:
    pd.concat(plot_subject_rows_all, ignore_index=True).to_excel(
        os.path.join(OUTPUT_DIR, "04b_cross_prediction_ALL_subject_errors.xlsx"),
        index=False,
    )

if direction_tost_rows:
    # Main equivalence inference: paired subject-mean CV errors by direction.
    direction_tost_df = pd.DataFrame(direction_tost_rows)

    # FDR correction across the six ordered source→target directions.
    pvals = pd.to_numeric(
        direction_tost_df["p_tost_equivalence"], errors="coerce"
    )
    ok = pvals.notna()
    direction_tost_df["p_fdr_tost_equivalence"] = np.nan
    direction_tost_df["equivalent_fdr_within_margin"] = False
    if ok.sum() > 0:
        corrected = multipletests(pvals.loc[ok], method="fdr_bh")[1]
        direction_tost_df.loc[ok, "p_fdr_tost_equivalence"] = corrected
        direction_tost_df.loc[
            ok, "equivalent_fdr_within_margin"
        ] = corrected < TOST_ALPHA

    direction_tost_df.to_excel(
        os.path.join(
            OUTPUT_DIR,
            "04_TOST_equivalence_by_direction_subject_mean_MSE.xlsx",
        ),
        index=False,
    )
    print(
        "  Saved: 04_TOST_equivalence_by_direction_subject_mean_MSE.xlsx"
    )

if summary_rows:
    cp_sum_df = pd.DataFrame(summary_rows)
    cp_sum_df["percent_improvement_cv"] = (
        100.0
        * cp_sum_df["mean_delta_error_improvement_cv"]
        / cp_sum_df["mean_mse_age_sex_cv"]
    )

    if age_association_rows:
        sig_counts = (
            cp_roi_df.groupby("direction")["sig_fdr_source_incremental"]
            .agg(["sum", "count"])
            .reset_index()
            .rename(columns={
                "sum": "n_rois_source_incremental_fdr",
                "count": "n_rois_source_tested",
            })
        )
        cp_sum_df = cp_sum_df.merge(sig_counts, on="direction", how="left")

    if direction_tost_rows:
        direction_merge_cols = [
            "direction",
            "p_fdr_tost_equivalence",
            "equivalent_fdr_within_margin",
        ]
        cp_sum_df = cp_sum_df.merge(
            direction_tost_df[direction_merge_cols],
            on="direction",
            how="left",
        )

    cp_sum_df.to_excel(
        os.path.join(OUTPUT_DIR, "04f_cross_prediction_direction_summary.xlsx"),
        index=False,
    )

# -----------------------------------------------------------------------------
# Three combined target-wise MSE figures.
#
# The plotted vertical shift is a DISPLAY DODGE ONLY. Raw MSE values, tests, and
# Excel outputs are never shifted. It separates two almost coincident modality
# clouds while retaining a 0.5–1.0 MSE frame on both axes.
# -----------------------------------------------------------------------------
if roi_scatter_frames:
    roi_scatter_all = pd.concat(roi_scatter_frames, ignore_index=True)

    scatter_specs = {
        "ATROPHY": ["FC", "HRF"],
        "HRF": ["FC", "ATROPHY"],
        "FC": ["ATROPHY", "HRF"],
    }
    scatter_size = (2.94, 2.94)

    for target_mod in ["ATROPHY", "HRF", "FC"]:
        sub = roi_scatter_all[
            roi_scatter_all["target_modality"] == target_mod
        ].copy()
        if sub.empty:
            continue

        fig_ms, ax_ms = plt.subplots(figsize=scatter_size)
        fig_ms.patch.set_facecolor("white")

        source_order = scatter_specs[target_mod]
        source_offsets = {
            source_order[0]: +SCATTER_DISPLAY_SHIFT,
            source_order[1]: -SCATTER_DISPLAY_SHIFT,
        }

        n_clipped_total = 0
        for source_mod in source_order:
            dat = sub[sub["source_modality"] == source_mod].copy()
            if dat.empty:
                continue

            x_raw = pd.to_numeric(dat["mse_age_sex_cv"], errors="coerce")
            y_raw = pd.to_numeric(
                dat["mse_age_sex_source_cv"], errors="coerce"
            )
            finite = np.isfinite(x_raw) & np.isfinite(y_raw)
            x_raw = x_raw.loc[finite]
            y_raw = y_raw.loc[finite]
            if len(x_raw) == 0:
                continue

            offset = source_offsets[source_mod]
            y_display = y_raw + offset

            visible = (
                (x_raw >= SCATTER_MSE_MIN)
                & (x_raw <= SCATTER_MSE_MAX)
                & (y_display >= SCATTER_MSE_MIN)
                & (y_display <= SCATTER_MSE_MAX)
            )
            n_clipped = int((~visible).sum())
            n_clipped_total += n_clipped

            ax_ms.scatter(
                x_raw.loc[visible],
                y_display.loc[visible],
                s=34,
                marker="o",
                facecolors=PALETTE[source_mod],
                edgecolors=PALETTE[source_mod],
                linewidths=0.7,
                alpha=0.62,
                label=MOD_LABEL[source_mod],
                zorder=3,
            )

            # Shifted identity line matching the display dodge for this source.
            line_x = np.array([SCATTER_MSE_MIN, SCATTER_MSE_MAX])
            line_y = line_x + offset
            ax_ms.plot(
                line_x, line_y,
                color=PALETTE[source_mod],
                linewidth=1.5,
                linestyle="--",
                alpha=0.95,
                zorder=2,
            )

        ax_ms.set_xlim(SCATTER_MSE_MIN, SCATTER_MSE_MAX)
        ax_ms.set_ylim(SCATTER_MSE_MIN, SCATTER_MSE_MAX)
        ax_ms.set_aspect("equal", adjustable="box")
        ax_ms.set_xlabel("Baseline CV MSE: Age + Sex", fontsize=11)
        ax_ms.set_ylabel(
            f"Full CV MSE: target {MOD_LABEL[target_mod]}\n(display offset only)",
            fontsize=11,
        )
        ax_ms.grid(False)
        ax_ms.spines[["top", "right"]].set_visible(False)
        ax_ms.legend(frameon=False, fontsize=9, loc="upper left")
        ax_ms.tick_params(labelsize=9)
        ax_ms.text(
            0.98, 0.02,
            f"visual shift ±{SCATTER_DISPLAY_SHIFT:.3f}",
            transform=ax_ms.transAxes,
            ha="right", va="bottom", fontsize=7, color="gray",
        )
        plt.tight_layout()

        save_fig(
            fig_ms,
            f"04e_scatter_MSE_target_{safe_name(target_mod)}_display_dodged",
        )

        if n_clipped_total > 0:
            print(
                f"    {target_mod}: {n_clipped_total} points outside "
                f"the fixed [{SCATTER_MSE_MIN:.2f}, {SCATTER_MSE_MAX:.2f}] axes"
            )

print(f"  Saved cross-prediction CSV: {cross_prediction_csv}")



# =============================================================================
# ADDITIONAL PREDICTOR-PERMUTATION TEST: full 10-fold CV retraining
# =============================================================================
# Tests whether a source modality carries predictive information beyond Age+Sex.
# Permute the source's Age+Sex-adjusted SUBJECT-WIDE 360-ROI residual profiles,
# reconstruct the source with its covariate-fitted component, and retrain the
# full predictive model in each fold. Never permute target, age, sex or ROI labels.
# The original sign-flip tests and their outputs are retained unchanged.
# NOTE: residual exchangeability under H0 is an assumption; this is a
# conditional residual-permutation test, not an exact unconditional randomization.

def _predictor_cv_mse_improvement(source, target, age, sex, folds):
    """Re-fit baseline and full OLS per ROI in each CV fold, foldwise target z.

    Frisch-Waugh-Lovell computes the full fit exactly as OLS with
    [intercept, Age, Sex, source] and is invariant to source z-scaling.
    Returns pooled held-out baseline MSE minus full MSE.
    """
    total_base = 0.0
    total_full = 0.0
    n_predictions = 0
    for train, test in folds:
        a_train = np.column_stack((np.ones(len(train)), age[train], sex[train]))
        a_test = np.column_stack((np.ones(len(test)), age[test], sex[test]))
        pinv = np.linalg.pinv(a_train)
        ym = target[train].mean(axis=0)
        ys = target[train].std(axis=0)
        if np.any(ys <= 1e-12):
            raise ValueError('Target ROI with zero training-fold SD')
        y_train = (target[train] - ym) / ys
        y_test = (target[test] - ym) / ys
        by = pinv @ y_train
        pred_base = a_test @ by
        sx = source[train]
        bs = pinv @ sx
        sx_res = sx - a_train @ bs
        sy_res = y_train - a_train @ by
        den = np.sum(sx_res**2, axis=0)
        beta = np.divide(np.sum(sx_res * sy_res, axis=0), den,
                         out=np.zeros(source.shape[1]), where=den > 1e-15)
        pred_full = pred_base + (source[test] - a_test @ bs) * beta
        total_base += float(np.sum((y_test - pred_base)**2))
        total_full += float(np.sum((y_test - pred_full)**2))
        n_predictions += y_test.size
    return (total_base - total_full) / n_predictions


def predictor_modality_permutation_test(source_mod, target_mod, seed):
    source_cols = [f'{roi}_{MOD_SUFFIX[source_mod]}' for roi in common_rois]
    target_cols = [f'{roi}_{MOD_SUFFIX[target_mod]}' for roi in common_rois]
    cols = ['Age', 'sex_encoded'] + source_cols + target_cols
    valid = wide[cols].notna().all(axis=1)
    d = wide.loc[valid, cols]
    n = len(d)
    if n < max(MIN_N_ROI, CROSSVAL_FOLDS):
        raise ValueError(f'{source_mod}->{target_mod}: insufficient complete subjects ({n})')
    age = d['Age'].to_numpy(float)
    sex = d['sex_encoded'].to_numpy(float)
    source = d[source_cols].to_numpy(float)
    target = d[target_cols].to_numpy(float)
    cov = np.column_stack((np.ones(n), age, sex))
    fitted = cov @ (np.linalg.pinv(cov) @ source)
    residual = source - fitted
    folds = list(KFold(n_splits=min(CROSSVAL_FOLDS, n), shuffle=True,
                       random_state=CROSSVAL_RANDOM_STATE).split(np.arange(n)))
    observed = _predictor_cv_mse_improvement(source, target, age, sex, folds)
    rng = np.random.default_rng(seed)
    extremes = 0
    null_sum = 0.0
    null_sum_sq = 0.0
    for b in range(PREDICTOR_PERMUTATIONS):
        # One row permutation shared by all ROIs, preserving spatial dependence.
        source_star = fitted + residual[rng.permutation(n)]
        delta = _predictor_cv_mse_improvement(source_star, target, age, sex, folds)
        extremes += (delta >= observed - 1e-12)
        null_sum += delta
        null_sum_sq += delta**2
        if (b + 1) % 1000 == 0:
            print(f'  {source_mod}->{target_mod}: {b+1}/{PREDICTOR_PERMUTATIONS} '
                  f'predictor permutations', flush=True)
    mean_null = null_sum / PREDICTOR_PERMUTATIONS
    return {
        'direction': f'{source_mod}_to_{target_mod}',
        'source_modality': source_mod, 'target_modality': target_mod,
        'n_subjects_complete_360': n, 'n_rois': len(common_rois),
        'cv_folds': len(folds), 'observed_delta_mse_baseline_minus_full': observed,
        'permuted_delta_mse_mean': mean_null,
        'permuted_delta_mse_sd': np.sqrt(max(0.0, null_sum_sq / PREDICTOR_PERMUTATIONS - mean_null**2)),
        'p_predictor_permutation_one_sided': (extremes + 1) / (PREDICTOR_PERMUTATIONS + 1),
        'n_permutations': PREDICTOR_PERMUTATIONS,
        'permutation_scheme': 'Age+Sex residual subject-row permutation; reconstruct source; refit full 10-fold CV',
        'sample_note': 'complete cases across all 360 ROIs for both modalities; may differ from original per-ROI CV',
    }

print('\nMÓDULO 6b — 10,000 source-permutation CV refits per direction', flush=True)
predictor_permutation_rows = []
for perm_i, (src, dst) in enumerate(permutations(MODALITIES, 2)):
    predictor_permutation_rows.append(predictor_modality_permutation_test(
        src, dst, PREDICTOR_PERM_SEED + perm_i))
predictor_permutation_df = pd.DataFrame(predictor_permutation_rows)
predictor_permutation_df['p_fdr_predictor_permutation_6_directions'] = multipletests(
    predictor_permutation_df['p_predictor_permutation_one_sided'], method='fdr_bh')[1]
predictor_permutation_df['significant_fdr05'] = (
    predictor_permutation_df['p_fdr_predictor_permutation_6_directions'] < 0.05)
predictor_permutation_df.to_excel(
    os.path.join(OUTPUT_DIR, '04_predictor_modality_10000_permutations_full_CV.xlsx'), index=False)
predictor_permutation_df.to_csv(
    os.path.join(OUTPUT_DIR, '04_predictor_modality_10000_permutations_full_CV.csv'), index=False)
print(predictor_permutation_df[['direction', 'observed_delta_mse_baseline_minus_full',
      'p_predictor_permutation_one_sided', 'p_fdr_predictor_permutation_6_directions']].to_string(index=False), flush=True)

print("\nDONE — Associations and Predictions only")
print(f"Output: {OUTPUT_DIR}")
print(f"Subjects: {len(master)} | ROIs: {len(common_rois)}")
for cov_name, cdf in pairwise_corr_outputs.items():
    print(f"Partial correlations {cov_name}: {cdf['sig_fdr'].sum()}/{len(cdf)} FDR-significant")
print(f"Cross-prediction directions: {len(summary_rows)}")
