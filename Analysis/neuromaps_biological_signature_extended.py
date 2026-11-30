#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
HCP-MMP360 age-beta maps vs selected public neuromaps annotations.

FINAL 14-MAP VERSION
--------------------
Removed:
- CMRglc — Raichle
- MEG intrinsic timescale
- MEG alpha

Retained / added:
1. CBF — Raichle
2. CBV — Raichle
3. CMRO2 — Raichle
4. CMRglc — Castrillon 2023
5. GABA-A — Flumazenil
6. mGluR5 — ABP688
7. NMDA — GE-179
8. 5-HT2A — CIMBI36
9. D1 — SCH23390
10. Evolutionary cortical expansion — Hill 2010 (RH only)
11. Developmental cortical expansion — Hill 2010 (RH only)
12. Intersubject functional variability — Mueller 2013
13. FC gradient 1 — Margulies
14. Sensory-association axis — Sydnor 2021

Regional model:
    z(ROI) ~ Age + Sex

Similarity:
- Pearson r
- Spearman rho
- Alexander-Bloch spatial spin p-values
- global BH-FDR correction across 42 tests

Plots:
- one global-FDR heatmap for the main analysis

Color = Spearman rho, PuOr_r, fixed scale -0.65 to +0.65.
Cells are square, with each side equal to 75% of the size used in the previous square-cell version.
"""

# =============================================================================
# 0. CONNECTOME WORKBENCH — DIRECT PATH
# =============================================================================

import os
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlretrieve
import warnings

WB_EXE = Path(
    r"C:\Users\rglez\Documents\Ra\Programs\workbench\bin_windows64\wb_command.exe"
)

if not WB_EXE.exists():
    raise FileNotFoundError(
        "wb_command.exe was not found at:\n"
        f"{WB_EXE}\n\n"
        "Check the Workbench installation path."
    )

os.environ["PATH"] = str(WB_EXE.parent) + os.pathsep + os.environ.get("PATH", "")

resolved = shutil.which("wb_command")
if resolved is None:
    raise RuntimeError(
        "wb_command.exe exists, but Python cannot resolve 'wb_command'."
    )

print("Connectome Workbench found:")
print(resolved)

test = subprocess.run(
    [str(WB_EXE), "-version"],
    capture_output=True,
    text=True
)

if test.returncode != 0:
    raise RuntimeError(
        "wb_command.exe was found but could not be executed.\n\n"
        f"STDOUT:\n{test.stdout}\n\nSTDERR:\n{test.stderr}"
    )

print("Workbench version:")
print((test.stdout or test.stderr).strip())
print("=" * 70)


# =============================================================================
# 1. IMPORTS
# =============================================================================

import numpy as np
import pandas as pd
import nibabel as nib
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import matplotlib.pyplot as plt

# -------------------------------------------------------------------------
# VECTOR EXPORT / ILLUSTRATOR COMPATIBILITY
# -------------------------------------------------------------------------
# Embed TrueType fonts in PDF so Illustrator recognizes editable text.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# Keep SVG labels as text rather than paths.
plt.rcParams["svg.fonttype"] = "none"

# Arial works well in Illustrator on Windows.
plt.rcParams["font.family"] = "Arial"

from matplotlib.colors import TwoSlopeNorm
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

from neuromaps.datasets import fetch_annotation
from neuromaps.parcellate import Parcellater
from neuromaps import nulls, transforms


# =============================================================================
# 2. USER SETTINGS
# =============================================================================

GM_XLSX = Path(
    r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\GM_HCP360_ses1.xlsx"
)

FC_XLSX = Path(
    r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\FC_rest_HCP360_ses1.xlsx"
)

CVR_XLSX = Path(
    r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\CR_HCP360_ses1.xlsx"
)

OUTDIR = Path(
    r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Results\neuromaps_global_fdr_extended"
)
OUTDIR.mkdir(parents=True, exist_ok=True)

N_SPINS = 10_000
SEED = 1234
STANDARDIZE_OUTCOME = True

RUN_AGE_WINDOWS = False
AGE_WINDOWS = {
    "full_6_85": (6, 85),
}

# -------------------------------------------------------------------------
# MULTIPLE-COMPARISON CORRECTION
# -------------------------------------------------------------------------
# Global Benjamini-Hochberg FDR across all 42 primary comparisons
# (14 neuromaps x 3 modalities) in the full-range analysis.
FDR_METHOD = "fdr_bh"
FDR_ALPHA = 0.05


# =============================================================================
# 3. THE 14 SELECTED NEUROMAPS
# =============================================================================

ANNOTATIONS = {
    "CBF_Raichle": {
        "source": "raichle",
        "desc": "cbf",
        "space": "fsLR",
        "den": "164k",
    },
    "CBV_Raichle": {
        "source": "raichle",
        "desc": "cbv",
        "space": "fsLR",
        "den": "164k",
    },
    "CMRO2_Raichle": {
        "source": "raichle",
        "desc": "cmr02",
        "space": "fsLR",
        "den": "164k",
    },
    "CMRglc_Castrillon2023": {
        "source": "castrillon2023",
        "desc": "cmrglc",
        "space": "MNI152",
        "res": "3mm",
    },
    "FC_Gradient1_Margulies": {
        "source": "margulies2016",
        "desc": "fcgradient01",
        "space": "fsLR",
        "den": "32k",
    },
    "SAaxis_Sydnor2021": {
        "source": "sydnor2021",
        "desc": "SAaxis",
        "space": "fsLR",
        "den": "32k",
    },
    "GABAA_Flumazenil": {
        "source": "norgaard2021",
        "desc": "flumazenil",
        "space": "fsaverage",
        "den": "164k",
    },
    "mGluR5_ABP688": {
        "source": "dubois2015",
        "desc": "abp688",
        "space": "MNI152",
        "res": "1mm",
    },
    "5HT2A_CIMBI36": {
        "source": "beliveau2017",
        "desc": "cimbi36",
        "space": "fsaverage",
        "den": "164k",
    },
    "D1_SCH23390": {
        "source": "kaller2017",
        "desc": "sch23390",
        "space": "MNI152",
        "res": "3mm",
    },
    "NMDA_GE179": {
        "source": "galovic2021",
        "desc": "ge179",
        "space": "MNI152",
        "res": "1mm",
    },
    "EvolutionaryExpansion_Hill2010": {
        "source": "hill2010",
        "desc": "evoexp",
        "space": "fsLR",
        "den": "164k",
        "rh_only": True,
    },
    "DevelopmentalExpansion_Hill2010": {
        "source": "hill2010",
        "desc": "devexp",
        "space": "fsLR",
        "den": "164k",
        "rh_only": True,
    },
    "FunctionalVariability_Mueller2013": {
        "source": "mueller2013",
        "desc": "intersubjvar",
        "space": "fsLR",
        "den": "164k",
    },
}


# =============================================================================
# 4. HCP-MMP1 fsLR-32k PARCELLATION
# =============================================================================

ATLAS_DIR = OUTDIR / "hcp_mmp1_fslr32k"
ATLAS_DIR.mkdir(parents=True, exist_ok=True)

HCP_L = ATLAS_DIR / "Glasser_2016.32k.L.label.gii"
HCP_R = ATLAS_DIR / "Glasser_2016.32k.R.label.gii"
HCP_R_UNIQUE = ATLAS_DIR / "Glasser_2016.32k.R.unique181_360.label.gii"

HCP_URLS = {
    HCP_L:
        "https://raw.githubusercontent.com/DiedrichsenLab/fs_LR_32/master/"
        "Glasser_2016.32k.L.label.gii",
    HCP_R:
        "https://raw.githubusercontent.com/DiedrichsenLab/fs_LR_32/master/"
        "Glasser_2016.32k.R.label.gii",
}


def _make_right_hemi_ids_unique(right_in, right_out, offset=180):
    """
    Shift right-hemisphere parcel IDs from 1..180 to 181..360.
    Background stays 0.
    """
    img = nib.load(str(right_in))

    if len(img.darrays) == 0:
        raise RuntimeError(f"No data arrays found in {right_in}")

    old_da = img.darrays[0]
    data = np.asarray(old_da.data).copy()

    positive = data > 0
    data[positive] = data[positive] + offset

    new_img = nib.gifti.GiftiImage()

    try:
        new_img.meta = img.meta
    except Exception:
        pass

    new_da = nib.gifti.GiftiDataArray(
        data=data.astype(old_da.data.dtype),
        intent=old_da.intent,
        datatype=old_da.datatype,
        encoding=old_da.encoding,
        endian=old_da.endian,
        coordsys=old_da.coordsys,
        meta=old_da.meta,
    )
    new_img.add_gifti_data_array(new_da)

    for extra_da in img.darrays[1:]:
        new_img.add_gifti_data_array(extra_da)

    new_table = nib.gifti.GiftiLabelTable()

    for lab in img.labeltable.labels:
        new_lab = nib.gifti.GiftiLabel()
        old_key = int(lab.key)
        new_lab.key = old_key + offset if old_key > 0 else old_key
        new_lab.label = lab.label

        for attr in ("red", "green", "blue", "alpha"):
            try:
                setattr(new_lab, attr, getattr(lab, attr))
            except Exception:
                pass

        new_table.labels.append(new_lab)

    new_img.labeltable = new_table
    nib.save(new_img, str(right_out))


def _check_hcp_unique_ids(left_path, right_path):
    l_img = nib.load(str(left_path))
    r_img = nib.load(str(right_path))

    ldat = np.asarray(l_img.darrays[0].data).astype(int)
    rdat = np.asarray(r_img.darrays[0].data).astype(int)

    l_ids = np.unique(ldat[ldat > 0])
    r_ids = np.unique(rdat[rdat > 0])

    print(
        f"HCP-MMP parcel IDs: "
        f"LH {l_ids.min()}-{l_ids.max()} ({len(l_ids)} IDs); "
        f"RH {r_ids.min()}-{r_ids.max()} ({len(r_ids)} IDs)"
    )

    if len(l_ids) != 180:
        raise RuntimeError(
            f"Expected 180 LH parcel IDs, found {len(l_ids)}."
        )

    if len(r_ids) != 180:
        raise RuntimeError(
            f"Expected 180 RH parcel IDs, found {len(r_ids)}."
        )

    if np.intersect1d(l_ids, r_ids).size != 0:
        raise RuntimeError(
            "LH and RH parcel IDs still overlap."
        )


def download_hcp_mmp():
    for path, url in HCP_URLS.items():
        if not path.exists():
            print(f"Downloading {path.name}")
            urlretrieve(url, path)

    if not HCP_R_UNIQUE.exists():
        print(
            "Creating right-hemisphere HCP-MMP labels "
            "with unique IDs 181-360..."
        )
        _make_right_hemi_ids_unique(
            HCP_R,
            HCP_R_UNIQUE,
            offset=180
        )

    _check_hcp_unique_ids(HCP_L, HCP_R_UNIQUE)

    return (
        str(HCP_L),
        str(HCP_R_UNIQUE)
    )


# =============================================================================
# 5. LOAD DATA
# =============================================================================

def load_data():
    gm = pd.read_excel(
        GM_XLSX,
        sheet_name="Atrophy_with_demo_fixed"
    )
    fc = pd.read_excel(
        FC_XLSX,
        sheet_name="Sheet1"
    )
    cvr = pd.read_excel(
        CVR_XLSX,
        sheet_name="delays"
    )
    roi_dict = pd.read_excel(
        CVR_XLSX,
        sheet_name="roi_dictionary"
    )

    roi_cols = [f"ROI_{i}" for i in range(1, 361)]

    for name, df in {
        "GM": gm,
        "FC": fc,
        "CVR": cvr,
    }.items():
        missing = [
            r for r in roi_cols
            if r not in df.columns
        ]
        if missing:
            raise ValueError(
                f"{name}: missing ROI columns: "
                f"{missing[:10]}"
            )

    if roi_dict["roi_id"].astype(str).tolist() != roi_cols:
        raise ValueError(
            "roi_dictionary order does not match "
            "ROI_1 ... ROI_360."
        )

    labels = roi_dict["atlas_label"].astype(str)

    if not labels.iloc[:180].str.startswith("L_").all():
        raise ValueError(
            "First 180 parcels are not all left hemisphere."
        )

    if not labels.iloc[180:].str.startswith("R_").all():
        raise ValueError(
            "Last 180 parcels are not all right hemisphere."
        )

    for df, name in [(gm, "GM"), (cvr, "CVR")]:
        df["Sex_binary"] = (
            df["Sex"]
            .astype(str)
            .str.strip()
            .str.upper()
            .map({"F": 0, "M": 1})
        )

        if df["Sex_binary"].isna().any():
            bad = df.loc[
                df["Sex_binary"].isna(),
                "Sex"
            ].unique()

            raise ValueError(
                f"{name}: unexpected Sex values: {bad}"
            )

    demo = gm[
        ["ID", "Age", "Sex", "Sex_binary"]
    ].drop_duplicates("ID")

    fc = fc.merge(
        demo,
        on="ID",
        how="left",
        validate="many_to_one"
    )

    if fc["Age"].isna().any():
        warnings.warn(
            f"FC: {fc['Age'].isna().sum()} rows "
            "have no demographics after ID merge."
        )

    return gm, fc, cvr, roi_dict, roi_cols


# =============================================================================
# 6. REGIONAL AGE-BETA MAPS
# =============================================================================

def age_beta_map(
    df,
    roi_cols,
    age_min=None,
    age_max=None
):
    work = df.copy()

    if age_min is not None:
        work = work.loc[
            work["Age"] >= age_min
        ].copy()

    if age_max is not None:
        work = work.loc[
            work["Age"] <= age_max
        ].copy()

    out = []

    for roi in roi_cols:
        d = work[
            ["Age", "Sex_binary", roi]
        ].copy()

        d[roi] = pd.to_numeric(
            d[roi],
            errors="coerce"
        )

        d = (
            d.replace(
                [np.inf, -np.inf],
                np.nan
            )
            .dropna()
        )

        if len(d) < 20:
            out.append({
                "ROI": roi,
                "beta_age": np.nan,
                "SE": np.nan,
                "t": np.nan,
                "p": np.nan,
                "N": len(d),
            })
            continue

        y = d[roi].astype(float).to_numpy()

        if STANDARDIZE_OUTCOME:
            sd = np.std(y, ddof=1)

            if not np.isfinite(sd) or sd == 0:
                out.append({
                    "ROI": roi,
                    "beta_age": np.nan,
                    "SE": np.nan,
                    "t": np.nan,
                    "p": np.nan,
                    "N": len(d),
                })
                continue

            y = (
                y - np.mean(y)
            ) / sd

        X = pd.DataFrame({
            "Age": d["Age"].astype(float).to_numpy(),
            "Sex": d["Sex_binary"].astype(float).to_numpy(),
        })

        X = add_constant(
            X,
            has_constant="add"
        )

        fit = OLS(
            y,
            X
        ).fit()

        out.append({
            "ROI": roi,
            "beta_age": fit.params["Age"],
            "SE": fit.bse["Age"],
            "t": fit.tvalues["Age"],
            "p": fit.pvalues["Age"],
            "N": int(fit.nobs),
        })

    return pd.DataFrame(out)


def estimate_all_beta_maps(
    gm,
    fc,
    cvr,
    roi_cols
):
    windows = (
        AGE_WINDOWS
        if RUN_AGE_WINDOWS
        else {"full_6_85": (6, 85)}
    )

    beta_maps = {}

    for window_name, (
        amin,
        amax
    ) in windows.items():

        print(
            f"\nEstimating age-beta maps: "
            f"{window_name} ({amin}-{amax} y)"
        )

        for modality, df in {
            "CVR": cvr,
            "GM": gm,
            "FC": fc,
        }.items():

            res = age_beta_map(
                df,
                roi_cols,
                amin,
                amax
            )

            beta_maps[
                (window_name, modality)
            ] = res

            print(
                f"  {modality}: "
                f"median N/ROI="
                f"{int(np.nanmedian(res['N']))}; "
                f"beta range=("
                f"{np.nanmin(res.beta_age):.4f}, "
                f"{np.nanmax(res.beta_age):.4f})"
            )

    return beta_maps


def save_beta_maps_early(
    beta_maps,
    roi_dict
):
    wide = pd.DataFrame({
        "ROI": roi_dict["roi_id"].to_numpy(),
        "atlas_label":
            roi_dict["atlas_label"].to_numpy(),
    })

    long_parts = []

    for (
        window,
        modality
    ), df in beta_maps.items():

        wide[
            f"{window}_{modality}_beta"
        ] = df["beta_age"].to_numpy()

        tmp = df.copy()
        tmp["window"] = window
        tmp["modality"] = modality
        tmp["atlas_label"] = (
            roi_dict["atlas_label"].to_numpy()
        )
        long_parts.append(tmp)

    long_df = pd.concat(
        long_parts,
        ignore_index=True
    )

    wide.to_csv(
        OUTDIR / "regional_age_beta_maps.csv",
        index=False
    )

    long_df.to_csv(
        OUTDIR / "regional_age_beta_models_long.csv",
        index=False
    )

    with pd.ExcelWriter(
        OUTDIR / "regional_age_beta_maps.xlsx",
        engine="openpyxl"
    ) as writer:

        wide.to_excel(
            writer,
            sheet_name="beta_maps",
            index=False
        )

        long_df.to_excel(
            writer,
            sheet_name="models_long",
            index=False
        )

    print(
        "\nBeta maps saved before neuromaps:\n"
        f"{OUTDIR / 'regional_age_beta_maps.xlsx'}"
    )


# =============================================================================
# 7. FETCH + PARCELLATE NEUROMAPS
# =============================================================================

def fetch_one_annotation(spec):
    kwargs = {
        "source": spec["source"],
        "desc": spec["desc"],
        "space": spec["space"],
    }

    if "den" in spec:
        kwargs["den"] = spec["den"]

    if "res" in spec:
        kwargs["res"] = spec["res"]

    return fetch_annotation(**kwargs)


def parcellate_hill_right_hemisphere(
    annotation
):
    """
    Hill 2010 evoexp/devexp are distributed as RIGHT-HEMISPHERE-ONLY maps.

    Procedure:
    1. Resample the RH fsLR map to fsLR-32k with neuromaps.
    2. Read the 32k RH HCP-MMP label file.
    3. Average Hill values within HCP-MMP parcel IDs 181..360.

    Returns
    -------
    values_rh : np.ndarray, shape (180,)
        Values for the 180 right-hemisphere HCP-MMP parcels only.
    """
    # fetch_annotation may return a path or a 1-item tuple/list
    if isinstance(annotation, (tuple, list)):
        valid = [
            x for x in annotation
            if x not in ({}, None, "")
        ]

        if len(valid) != 1:
            raise RuntimeError(
                "Hill RH annotation should contain exactly one valid file. "
                f"Received: {annotation}"
            )

        annotation = valid[0]

    print(
        f"  Hill RH source file: {annotation}"
    )

    # Explicit single-hemisphere resampling:
    # fsLR-164k RH -> fsLR-32k RH
    resampled = transforms.fslr_to_fslr(
        annotation,
        target_density="32k",
        hemi="R",
        method="linear"
    )

    if not isinstance(
        resampled,
        (tuple, list)
    ):
        resampled = (
            resampled,
        )

    if len(resampled) != 1:
        raise RuntimeError(
            "Expected one RH surface after resampling, "
            f"received {len(resampled)}."
        )

    rh_img = resampled[0]

    if isinstance(
        rh_img,
        (str, os.PathLike)
    ):
        rh_img = nib.load(
            str(rh_img)
        )

    rh_data = np.asarray(
        rh_img.agg_data()
    ).squeeze()

    label_img = nib.load(
        str(HCP_R_UNIQUE)
    )

    rh_labels = np.asarray(
        label_img.darrays[0].data
    ).astype(int).squeeze()

    print(
        f"  Hill RH resampled vertices: {rh_data.size}"
    )
    print(
        f"  HCP-MMP RH label vertices:  {rh_labels.size}"
    )

    if rh_data.ndim != 1:
        raise RuntimeError(
            f"Hill RH data are not 1D: {rh_data.shape}"
        )

    if rh_labels.ndim != 1:
        raise RuntimeError(
            f"HCP RH labels are not 1D: {rh_labels.shape}"
        )

    if rh_data.size != rh_labels.size:
        raise RuntimeError(
            "RH vertex mismatch after explicit resampling: "
            f"Hill={rh_data.size}, HCP labels={rh_labels.size}"
        )

    values_rh = np.full(
        180,
        np.nan,
        dtype=float
    )

    for j, parcel_id in enumerate(
        range(
            181,
            361
        )
    ):
        mask = (
            rh_labels == parcel_id
        )

        if not np.any(mask):
            raise RuntimeError(
                f"HCP-MMP RH parcel {parcel_id} has no vertices."
            )

        vals = rh_data[
            mask
        ]

        vals = vals[
            np.isfinite(vals)
        ]

        if vals.size:
            values_rh[j] = float(
                np.mean(vals)
            )

    if np.isnan(
        values_rh
    ).any():
        missing = np.where(
            ~np.isfinite(values_rh)
        )[0] + 181

        raise RuntimeError(
            "Hill RH parcellation produced missing parcels: "
            f"{missing[:20].tolist()}"
        )

    print(
        "  Hill RH parcellation complete: "
        f"{values_rh.size} parcels"
    )

    return values_rh


def parcellate_annotations(
    hcp_labels,
    roi_dict
):
    """
    Standard maps are parcellated bilaterally to 360 HCP-MMP parcels.

    Hill 2010 maps are RH-only and are therefore stored as:
        LH parcels 1..180   = NaN
        RH parcels 181..360 = actual Hill values

    Their correlations are later computed EXPLICITLY using only RH.
    """
    parcellater = Parcellater(
        hcp_labels,
        space="fsLR",
        resampling_target="parcellation"
    )

    table = pd.DataFrame({
        "ROI": roi_dict["roi_id"],
        "atlas_label": roi_dict["atlas_label"],
    })

    coverage_rows = []

    for name, spec in ANNOTATIONS.items():
        print(
            f"\nFetching/parcellating: {name}"
        )

        annotation = fetch_one_annotation(
            spec
        )

        if spec.get(
            "rh_only",
            False
        ):
            values_rh = parcellate_hill_right_hemisphere(
                annotation
            )

            values = np.full(
                360,
                np.nan,
                dtype=float
            )

            # HCP-MMP order:
            # first 180 = LH
            # last 180  = RH
            values[180:] = values_rh

            print(
                f"  {name}: RH-only, "
                f"N parcels={np.isfinite(values).sum()}"
            )

        else:
            values = parcellater.fit_transform(
                annotation,
                space=spec["space"],
                ignore_background_data=True
            )

            values = np.asarray(
                values
            ).squeeze()

            print(
                f"  {name}: "
                f"shape={values.shape}, "
                f"size={values.size}"
            )

            if values.size != 360:
                raise RuntimeError(
                    f"{name}: expected 360 parcels, "
                    f"got {values.size}."
                )

        table[name] = values.reshape(
            -1
        )

        coverage_rows.append({
            "annotation": name,
            "RH_only": bool(
                spec.get(
                    "rh_only",
                    False
                )
            ),
            "N_parcels": int(
                np.isfinite(values).sum()
            ),
        })

    coverage = pd.DataFrame(
        coverage_rows
    )

    table.to_csv(
        OUTDIR / "neuromaps_annotations_HCP360.csv",
        index=False
    )

    table.to_excel(
        OUTDIR / "neuromaps_annotations_HCP360.xlsx",
        index=False,
        engine="openpyxl"
    )

    coverage.to_csv(
        OUTDIR / "neuromaps_annotation_coverage.csv",
        index=False
    )

    coverage.to_excel(
        OUTDIR / "neuromaps_annotation_coverage.xlsx",
        index=False,
        engine="openpyxl"
    )

    print(
        "\nAnnotation coverage:"
    )
    print(
        coverage.to_string(
            index=False
        )
    )

    return table


# =============================================================================
# 8. SPATIAL NULLS + SIMILARITY
# =============================================================================

def spin_beta_map(
    beta_vector,
    hcp_labels
):
    return nulls.alexander_bloch(
        np.asarray(
            beta_vector,
            dtype=float
        ),
        atlas="fsLR",
        density="32k",
        parcellation=hcp_labels,
        n_perm=N_SPINS,
        seed=SEED,
    )


def spatial_pvalue(
    beta,
    annotation,
    beta_nulls
):
    """
    Spatial-spin p-value for arrays that are already restricted to the
    intended parcel set.

    For standard maps:
        beta / annotation / beta_nulls = 360 bilateral parcels

    For Hill maps:
        beta / annotation / beta_nulls = 180 RIGHT-HEMISPHERE parcels only
    """
    beta = np.asarray(
        beta,
        dtype=float
    )

    annotation = np.asarray(
        annotation,
        dtype=float
    )

    beta_nulls = np.asarray(
        beta_nulls,
        dtype=float
    )

    good = (
        np.isfinite(beta)
        & np.isfinite(annotation)
    )

    if good.sum() < 3:
        raise RuntimeError(
            "Too few valid parcels for spatial correlation."
        )

    obs = pearsonr(
        beta[good],
        annotation[good]
    ).statistic

    null_r = np.full(
        beta_nulls.shape[1],
        np.nan
    )

    for j in range(
        beta_nulls.shape[1]
    ):
        bnull = beta_nulls[
            :,
            j
        ]

        good_j = (
            np.isfinite(bnull)
            & np.isfinite(annotation)
        )

        if good_j.sum() >= 3:
            null_r[j] = pearsonr(
                bnull[good_j],
                annotation[good_j]
            ).statistic

    valid = np.isfinite(
        null_r
    )

    p_spin = (
        1
        + np.sum(
            np.abs(
                null_r[valid]
            ) >= abs(obs)
        )
    ) / (
        1
        + valid.sum()
    )

    return float(obs), float(p_spin)


def compare_maps(
    beta_maps,
    annotation_table,
    hcp_labels
):
    rows = []

    for (
        window_name,
        modality
    ), beta_df in beta_maps.items():

        beta_full = beta_df[
            "beta_age"
        ].to_numpy(
            dtype=float
        )

        if np.isnan(
            beta_full
        ).any():
            raise ValueError(
                f"{window_name}/{modality}: "
                "beta vector contains NaNs."
            )

        print(
            f"\nGenerating {N_SPINS} bilateral spins: "
            f"{window_name} / {modality}"
        )

        # Generate the standard bilateral spin nulls once.
        # Alexander-Bloch rotations preserve hemispheric topology.
        beta_nulls_full = spin_beta_map(
            beta_full,
            hcp_labels
        )

        if beta_nulls_full.shape[0] != 360:
            raise RuntimeError(
                "Expected bilateral null map with 360 parcels, "
                f"got {beta_nulls_full.shape}."
            )

        for ann_name, ann_spec in ANNOTATIONS.items():
            ann_full = annotation_table[
                ann_name
            ].to_numpy(
                dtype=float
            )

            # ---------------------------------------------------------
            # HILL 2010: RIGHT HEMISPHERE ONLY
            # ---------------------------------------------------------
            if ann_spec.get(
                "rh_only",
                False
            ):
                beta = beta_full[
                    180:
                ]

                ann = ann_full[
                    180:
                ]

                beta_nulls = beta_nulls_full[
                    180:,
                    :
                ]

                if beta.size != 180:
                    raise RuntimeError(
                        f"{ann_name}: expected 180 RH beta parcels."
                    )

                if ann.size != 180:
                    raise RuntimeError(
                        f"{ann_name}: expected 180 RH annotation parcels."
                    )

                if beta_nulls.shape[0] != 180:
                    raise RuntimeError(
                        f"{ann_name}: expected RH nulls with 180 rows, "
                        f"got {beta_nulls.shape}."
                    )

                hemisphere = "R"
                n_expected = 180

            # ---------------------------------------------------------
            # ALL OTHER MAPS: BILATERAL
            # ---------------------------------------------------------
            else:
                beta = beta_full
                ann = ann_full
                beta_nulls = beta_nulls_full

                hemisphere = "bilateral"
                n_expected = 360

            good = (
                np.isfinite(beta)
                & np.isfinite(ann)
            )

            if good.sum() != n_expected:
                raise RuntimeError(
                    f"{ann_name}/{modality}: expected "
                    f"{n_expected} finite parcels for {hemisphere}, "
                    f"got {good.sum()}."
                )

            pr = pearsonr(
                beta[good],
                ann[good]
            )

            sr = spearmanr(
                beta[good],
                ann[good]
            )

            _, p_spin = spatial_pvalue(
                beta,
                ann,
                beta_nulls
            )

            print(
                f"  {ann_name}: "
                f"{hemisphere}, N={good.sum()}, "
                f"rho={sr.statistic:.3f}, "
                f"spin p={p_spin:.4f}"
            )

            rows.append({
                "window": window_name,
                "modality": modality,
                "annotation": ann_name,
                "hemisphere": hemisphere,
                "N_parcels": int(
                    good.sum()
                ),
                "pearson_r": float(
                    pr.statistic
                ),
                "pearson_p_parametric":
                    float(
                        pr.pvalue
                    ),
                "spearman_rho": float(
                    sr.statistic
                ),
                "spearman_p_parametric":
                    float(
                        sr.pvalue
                    ),
                "spin_p": float(
                    p_spin
                ),
            })

    res = pd.DataFrame(
        rows
    )

    # Global FDR across ALL 42 primary tests:
    # 14 annotations x 3 modalities.
    res[
        "spin_p_FDR_global42"
    ] = np.nan

    for _, idx in res.groupby(
        ["window"]
    ).groups.items():

        idx = list(
            idx
        )

        pvals = res.loc[
            idx,
            "spin_p"
        ].to_numpy()

        res.loc[
            idx,
            "spin_p_FDR_global42"
        ] = multipletests(
            pvals,
            alpha=FDR_ALPHA,
            method=FDR_METHOD
        )[1]

    return res


# =============================================================================
# 9. SAVE RESULTS
# =============================================================================

def save_results(
    beta_maps,
    annotation_table,
    similarity,
    roi_dict
):
    similarity.to_csv(
        OUTDIR / "neuromaps_similarity_results.csv",
        index=False
    )

    similarity.to_excel(
        OUTDIR / "neuromaps_similarity_results.xlsx",
        index=False,
        engine="openpyxl"
    )

    for window_name in similarity["window"].drop_duplicates():
        sub = similarity.query(
            "window == @window_name"
        ).copy()

        rmat = sub.pivot(
            index="annotation",
            columns="modality",
            values="pearson_r"
        )

        rhomat = sub.pivot(
            index="annotation",
            columns="modality",
            values="spearman_rho"
        )

        pmat = sub.pivot(
            index="annotation",
            columns="modality",
            values="spin_p"
        )

        qmat_global = sub.pivot(
            index="annotation",
            columns="modality",
            values="spin_p_FDR_global42"
        )

        rmat.to_csv(
            OUTDIR / f"{window_name}_Pearson_r_matrix.csv"
        )
        rhomat.to_csv(
            OUTDIR / f"{window_name}_Spearman_rho_matrix.csv"
        )
        pmat.to_csv(
            OUTDIR / f"{window_name}_spin_p_matrix.csv"
        )
        qmat_global.to_csv(
            OUTDIR / f"{window_name}_spin_FDR_global42_matrix.csv"
        )

        print(f"\nWindow: {window_name}")
        print("\nSpearman rho:")
        print(rhomat.round(3))
        print("\nSpatial-spin p:")
        print(pmat.round(4))
        print("\nGLOBAL FDR q across 42 tests:")
        print(qmat_global.round(4))


# =============================================================================
# 10. HEATMAP — GLOBAL FDR ONLY
# =============================================================================

def _significance_stars(p):
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def make_similarity_heatmap(
    similarity,
    window_name,
    filename_stem
):
    sub = similarity.query(
        "window == @window_name"
    ).copy()

    modality_order = ["CVR", "GM", "FC"]

    annotation_order = [
        "CBF_Raichle",
        "CBV_Raichle",
        "CMRO2_Raichle",
        "CMRglc_Castrillon2023",
        "GABAA_Flumazenil",
        "mGluR5_ABP688",
        "NMDA_GE179",
        "5HT2A_CIMBI36",
        "D1_SCH23390",
        "FC_Gradient1_Margulies",
        "SAaxis_Sydnor2021",
        "FunctionalVariability_Mueller2013",
        "DevelopmentalExpansion_Hill2010",
        "EvolutionaryExpansion_Hill2010",
    ]

    xlabels = [
        "Cerebral blood flow",
        "Cerebral blood volume",
        "Oxygen metabolism",
        "Glucose metabolism",
        "GABA receptor",
        "mGluR5 receptor",
        "NMDA receptor",
        "Serotonin receptor",
        "Dopamine receptor",
        "Functional hierarchy",
        "Sensory-to-association gradient",
        "Intersubject variability",
        "Developmental expansion (RH)",
        "Evolutionary expansion (RH)",
    ]

    rho = sub.pivot(
        index="modality",
        columns="annotation",
        values="spearman_rho"
    ).loc[modality_order, annotation_order]

    global_fdr = sub.pivot(
        index="modality",
        columns="annotation",
        values="spin_p_FDR_global42"
    ).loc[modality_order, annotation_order]

    # Same square-cell side length as the previous version.
    # Width expanded only because there are now 14 columns.
    fig = plt.figure(
        figsize=(11.0, 4.0),
        dpi=300
    )

    ax = fig.add_axes(
        [0.065, 0.50, 0.55, 0.323]
    )

    norm = TwoSlopeNorm(
        vmin=-0.65,
        vcenter=0,
        vmax=0.65
    )

    im = ax.imshow(
        rho.values,
        cmap="PuOr_r",
        norm=norm,
        aspect="equal",
        interpolation="nearest"
    )

    ax.set_xticks(
        np.arange(len(annotation_order))
    )
    ax.set_yticks(
        np.arange(len(modality_order))
    )

    ax.set_xticklabels(
        xlabels,
        fontsize=7.2,
        rotation=40,
        ha="right",
        rotation_mode="anchor"
    )
    ax.set_yticklabels(
        ["CR", "GM", "FC"],
        fontsize=9.2
    )

    ax.set_xticks(
        np.arange(-0.5, len(annotation_order), 1),
        minor=True
    )
    ax.set_yticks(
        np.arange(-0.5, len(modality_order), 1),
        minor=True
    )
    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=1.0
    )
    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    for xpos in [3.5, 8.5, 11.5]:
        ax.axvline(
            x=xpos,
            color="#8C8C8C",
            linewidth=1.4
        )

    # Asterisks intentionally unchanged:
    # black and exactly centered in each cell.
    for i in range(rho.shape[0]):
        for j in range(rho.shape[1]):
            s = _significance_stars(
                float(global_fdr.iloc[i, j])
            )
            if s:
                ax.text(
                    j,
                    i,
                    s,
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold",
                    color="black"
                )

    # Colorbar explicitly outside the heatmap.
    cax = fig.add_axes(
        [0.68, 0.50, 0.018, 0.323]
    )
    cbar = fig.colorbar(
        im,
        cax=cax
    )
    cbar.set_label(
        "Spearman ρ",
        fontsize=8.0
    )
    cbar.ax.tick_params(
        labelsize=7.5
    )

    png = OUTDIR / f"{filename_stem}.png"
    pdf = OUTDIR / f"{filename_stem}.pdf"
    svg = OUTDIR / f"{filename_stem}.svg"

    fig.savefig(
        png,
        dpi=600,
        bbox_inches="tight"
    )

    # PDF with embedded TrueType text for Illustrator
    fig.savefig(
        pdf,
        bbox_inches="tight"
    )

    # SVG with text preserved as text
    fig.savefig(
        svg,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved plot: {png}")
    print(f"Saved plot: {pdf}")
    print(f"Saved plot: {svg}")


# =============================================================================
# 11. MAIN
# =============================================================================

def main():
    print("=" * 70)
    print(
        "HCP-MMP360 vs neuromaps — "
        "14 maps / 10,000 spins / global FDR42"
    )
    print("=" * 70)

    print("\nAge windows:")
    for win, bounds in AGE_WINDOWS.items():
        print(f"  {win}: {bounds}")

    print("\n[1/7] Loading Excel files...")
    gm, fc, cvr, roi_dict, roi_cols = load_data()

    print("\nDataset sizes:")
    print(f"  GM : {len(gm)}")
    print(f"  FC : {len(fc)}")
    print(f"  CVR: {len(cvr)}")

    print("\n[2/7] Estimating regional age-beta maps...")
    beta_maps = estimate_all_beta_maps(
        gm,
        fc,
        cvr,
        roi_cols
    )

    print("\n[3/7] Saving beta maps...")
    save_beta_maps_early(
        beta_maps,
        roi_dict
    )

    print("\n[4/7] Preparing HCP-MMP atlas...")
    hcp_labels = download_hcp_mmp()

    print("\n[5/7] Fetching and parcellating neuromaps...")
    annotation_table = parcellate_annotations(
        hcp_labels,
        roi_dict
    )

    print("\n[6/7] Comparing beta maps with neuromaps...")
    similarity = compare_maps(
        beta_maps,
        annotation_table,
        hcp_labels
    )

    print("\n[7/7] Saving results + plots...")
    save_results(
        beta_maps,
        annotation_table,
        similarity,
        roi_dict
    )

    make_similarity_heatmap(
        similarity,
        "full_6_85",
        "neuromaps_similarity_14maps_REORDERED_GLOBAL_FDR42_HILL_RH_ONLY_EDITABLE"
    )

    print("\nDONE")
    print(f"Results folder:\n{OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
