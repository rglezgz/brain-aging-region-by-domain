#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
THREE-MODALITY BRAIN AGING: MODEL SELECTION + LMM + CORTICAL MAPS
=================================================================

Run in Spyder (Python >= 3.10): update SETTINGS and press F5.

ANALYSIS 1: On the IDENTICAL common three-modality sample, fit linear,
quadratic and cubic age trends using the same crossed random-effects
covariance. Export ML logLik, AIC, BIC, nested LRT, approximate marginal /
conditional R2, and 10-fold subject-wise CV. The CV assesses held-out
fixed-effect trends, NOT a fully refitted mixed model.

ANALYSIS 2: Linear Gaussian crossed LMM on CR, GM, FC rest. Test all
three age slopes against zero and all three pairwise age slopes; two
separate BH-FDR families. Preserve the original individual-subject figure
with age fits and CI. NO permutations in Analysis 2.

ANALYSIS 3: Estimate sex-adjusted age beta in EACH of the 360 ROI for
each modality, after per-modality/per-ROI z-scoring. Cortical surfaces
use the supplied HCP ROI coordinates workbook (roi_id, atlas_index, atlas_label)
as the anatomical authority. Surface annotation label NAMES are matched exactly.
Pairwise spatial maps are compared by 5000 within-sex, subject-level
permutations of age using the RMS of ROI beta differences. Permutation
p-values are also available for each ROI difference and BH-FDR corrected.

IMPORTANT: Matched subjects, z-scoring, Age/Sex, and ROI labels are
consistent across analyses. FC rest is NODAL STRENGTH, not FC active.

Installation (Spyder IPython console):
    %pip install numpy scipy scikit-learn matplotlib pandas openpyxl
For cortical renders:
    %pip install nibabel nilearn pyvista
The bootstrap spatial pattern test needs no neuromaps or spherical spin test.

HCP cortical rendering requirements: provide four surface files (left/right
mesh and left/right named annotations). The HCP ROI coordinates workbook
provides the authoritative 360 ROI -> atlas_label mapping. .annot or
.label.gii files with annotation label names support automatic safe matching.
Unnamed .npy labels require an external CSV with roi_id,hemi,label_id,atlas_label
that is verified against the coordinate workbook. No guessing numeric labels.
Surface files are automatically downloaded and anatomically validated before model fitting.
If downloads or anatomical validation fail, stop with an explicit error; never silently skip renders.
"""

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import json
import re
import time
import warnings
import shutil
from urllib.request import Request, urlopen
from pathlib import Path
from tqdm import tqdm
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, norm, t as student_t, pearsonr, spearmanr
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.cm import ScalarMappable

# ======================================================================
# SETTINGS: edit the three input paths, output folder, and atlas paths
# ======================================================================
FILE_CR = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\CR_HCP360_ses1.xlsx"
FILE_GM = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\GM_HCP360_ses1.xlsx"
FILE_FC_REST = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\FC_rest_HCP360_ses1.xlsx"
FILE_COORDINATES = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen\hcp_roi_coordinates.xlsx"
OUTPUT_FOLDER = r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\BrainAging_magnitud_spatial-pattern"

# Atlas HCP-MMP1.0 / fs_LR 32k: automatic download, local cache and ROI audit.
# Do not need to enter four paths manually.
ATLAS_FOLDER = str(Path(FILE_COORDINATES).parent / 'HCP_MMP1_fsLR32k')
DOWNLOAD_MISSING_ATLAS = True
REQUIRE_BRAIN_RENDERS = True  # stop on any download/mapping/render failure
LEFT_MESH = ''
RIGHT_MESH = ''
LEFT_LABELS = ''
RIGHT_LABELS = ''
ROI_LABEL_MAPPING_CSV = ''  # named GIFTI annotations; no manual mapping
LEFT_SULC = ''
RIGHT_SULC = ''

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

CHECK_INPUTS_ONLY = False
SHOW_PLOTS = True
MAX_ITERATIONS = 180
N_CV_FOLDS = 10
N_MAP_PERMUTATIONS = 5000   # original subject-wise RMS test, retained separately
N_PATTERN_BOOTSTRAP = 5000  # paired subject bootstrap for patterns
PATTERN_BOOTSTRAP_SEED = 20261106
PATTERN_BOOTSTRAP_BATCH = 32   # limits temporary memory usage
PATTERN_CELL_GREY = '#E4E4E4'  # identical fill in all three matrix cells
PATTERN_CELL_BORDER = '#202020'  # square cell outlines
PATTERN_MAX_DISTANCE = 2.0  # standardized pattern distance: 0 identical, 2 opposite
PATTERN_SAVE_NULL_DISTRIBUTIONS = True
RANDOM_SEED = 20261105
MAP_FDR_ALPHA = 0.05

# Cortical figures: high-resolution PyVista surface shading (VTK) with
# Matplotlib-only fallback. No changes to statistical estimation.
BRAIN_RENDER_BACKEND = 'pyvista'  # 'pyvista' (recommended) or 'matplotlib'
BRAIN_RENDER_RESOLUTION = (1000, 690)  # pixels per anatomical view
BRAIN_MAP_PERCENTILE = 98.0  # common robust clipping across modalities
# Relative-magnitude maps are normalized by within-modality cortical SD.
# This is a dimensionless shared display scale, NOT SD/10 years.
BRAIN_RELATIVE_FIXED_LIMIT = 2.0
BRAIN_ABSOLUTE_FIXED_LIMIT = None
BRAIN_MAPS_RELATIVE = True  # (|age beta| - mean cortical |age beta|) / SD_cortex(|age beta|)
BRAIN_MAP_SHOW_PLOTS = False  # files are always saved; avoid opening many plots
BRAIN_CMAP = 'PuOr_r'  # purple = negative, orange = positive
BRAIN_SAVE_DPI = 300


MODS = ['CR', 'GM', 'FC rest']
# Magnitude-only analysis of regional age effects:
#   |beta_regional| - mean_cortex(|beta|)
# This intentionally treats increasing and decreasing associations as equally
# strong in magnitude. The original signed slopes remain unchanged elsewhere.
COLORS = ['#d32f2f', '#1976d2', '#228b22']
SHEETS = ['delays', 'Atrophy_with_demo_fixed', 'Sheet1']
R = 360
M = len(MODS)
START = time.monotonic()
OUT = Path(OUTPUT_FOLDER).expanduser()
FILES = [Path(x).expanduser() for x in (FILE_CR, FILE_GM, FILE_FC_REST)]
ROI_NAMES = [f'ROI_{i}' for i in range(1, R + 1)]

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

ROI_REFERENCE = load_roi_reference(FILE_COORDINATES)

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

ATLAS_VALIDATION = prepare_atlas()




def say(*args):
    print(*args, flush=True)


def pformat(p):
    if not np.isfinite(p):
        return 'NA'
    if p == 0:
        return '<1e-300'
    return f'{p:.3e}' if p < .001 else f'{p:.4f}'


def bh(p):
    p = np.asarray(p, dtype=float)
    ans = np.full(len(p), np.nan)
    good = np.flatnonzero(np.isfinite(p))
    if not len(good):
        return ans
    values = p[good]
    order = np.argsort(values)
    sorted_q = np.minimum.accumulate(
        (values[order] * len(values) / np.arange(1, len(values) + 1))[::-1]
    )[::-1]
    ans[good[order]] = np.clip(sorted_q, 0, 1)
    return ans


def standardized_outcome(x):
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True, ddof=0)
    if not (np.isfinite(sd).all() and (sd > 0).all()):
        raise ValueError('At least one ROI has zero variance or invalid data.')
    return (x - mu) / sd


def normalize_id(x):
    if pd.isna(x):
        return ''
    st = str(x).strip()
    # Excel sometimes converts numeric IDs to strings ending in .0.
    if re.fullmatch(r'\d+\.0', st):
        st = st[:-2]
    return st


def normalize_sex(x):
    st = str(x).strip().upper()
    if st in ('F', 'FEMALE', 'MUJER', 'WOMAN', '0'):
        return 'F'
    if st in ('M', 'MALE', 'HOMBRE', 'MAN', '1'):
        return 'M'
    return ''


def load_workbook(path, expected_sheet):
    """Load 360 numeric ROI columns, ID and optional Age/Sex (one row per ID).

    Uses openpyxl read_only to avoid storing wide workbook internals.
    """
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    if expected_sheet not in wb.sheetnames:
        raise ValueError(f'{path.name}: sheet {expected_sheet!r} missing. '
                         f'Available: {wb.sheetnames}')
    ws = wb[expected_sheet]
    row_iter = ws.iter_rows(values_only=True)
    headers = [str(x).strip() if x is not None else '' for x in next(row_iter)]
    index = {name.lower(): i for i, name in enumerate(headers)}
    sid_col = next((index[k] for k in ('id', 'subject_id', 'subject') if k in index), None)
    if sid_col is None:
        raise ValueError(f'{path.name}: missing ID or subject_id column.')
    roi_indices = []
    for roiname in ROI_NAMES:
        number = int(roiname.split('_')[1])
        ix = next((index[k] for k in (f'roi_{number}', f'roi_{number:03d}') if k in index), None)
        if ix is None:
            raise ValueError(f'{path.name}: missing {roiname} column.')
        roi_indices.append(ix)
    ageix = index.get('age')
    sexix = index.get('sex')
    data = {}
    audit = {'rows': 0, 'incomplete_ROI': 0, 'missing_ID': 0, 'duplicates': 0}
    maxix = max([sid_col] + roi_indices + [i for i in (ageix, sexix) if i is not None])
    for row in row_iter:
        audit['rows'] += 1
        if len(row) <= maxix:
            row = tuple(row) + (None,) * (maxix + 1 - len(row))
        ident = normalize_id(row[sid_col])
        if not ident:
            audit['missing_ID'] += 1
            continue
        if ident in data:
            audit['duplicates'] += 1
            raise ValueError(f'{path.name}: duplicate ID {ident!r}. '
                             'Each subject must have one selected session.')
        try:
            values = np.array([float(row[j]) for j in roi_indices], dtype=float)
        except (ValueError, TypeError):
            audit['incomplete_ROI'] += 1
            continue
        if not np.isfinite(values).all():
            audit['incomplete_ROI'] += 1
            continue
        try:
            age = float(row[ageix]) if ageix is not None else np.nan
        except (ValueError, TypeError):
            age = np.nan
        sex = normalize_sex(row[sexix]) if sexix is not None else ''
        data[ident] = (values, age, sex)
    wb.close()
    return data, audit


for name, path in zip(MODS, FILES):
    if not path.is_file():
        raise FileNotFoundError(f'{name}: file not found: {path}')
    if path.suffix.lower() != '.xlsx':
        raise ValueError(f'{name}: expected .xlsx file.')
if CHECK_INPUTS_ONLY:
    say('All three input workbooks exist. Sheets are verified during full run.')
    raise SystemExit(0)
OUT.mkdir(parents=True, exist_ok=True)
say('\n=== THREE-MODALITY BRAIN AGING ===')
say('Results:', OUT)

all_data = {}
audit_rows = []
for name, path, sheet in zip(MODS, FILES, SHEETS):
    data, audit = load_workbook(path, sheet)
    all_data[name] = data
    audit_rows.append({'modality': name, 'file': str(path), 'retained_complete_ROI': len(data), **audit})
    say('READ', name, len(data), 'valid 360-ROI participants;', audit,
        'elapsed', round(time.monotonic() - START, 1), 's')

common_ids = sorted(set.intersection(*(set(all_data[name]) for name in MODS)))
ids, ages, sexes = [], [], []
demo_excluded = []
for ident in common_ids:
    _, ac, sc = all_data['CR'][ident]
    _, ag, sg = all_data['GM'][ident]
    if not (np.isfinite(ac) and np.isfinite(ag) and sc and sg):
        demo_excluded.append({'ID': ident, 'reason': 'Missing Age or Sex in CR or GM'})
        continue
    if not np.isclose(ac, ag, rtol=0, atol=1e-8) or sc != sg:
        raise ValueError(f'Age or Sex conflict between CR and GM for ID={ident}')
    ids.append(ident)
    ages.append(ac)
    sexes.append(sc)
n = len(ids)
if n < 50:
    raise ValueError(f'Only {n} complete matched subjects; check files, IDs and sheets.')
age = np.asarray(ages, float)
sex = np.asarray([s == 'M' for s in sexes], float)
raw = np.stack([[all_data[name][ident][0] for ident in ids] for name in MODS], axis=1)
assert raw.shape == (n, M, R)
Y = standardized_outcome(raw)
Yavg = Y.mean(axis=2)
age_mean = age.mean()
a = (age - age_mean) / 20.0
NOBS = n * M * R
say('COMMON SAMPLE:', n, 'subjects; age', round(age.min(), 2), '-', round(age.max(), 2),
    ';', NOBS, 'measurements.')
pd.DataFrame({'ID': ids, 'Age': age, 'Sex': sexes}).to_csv(
    OUT / 'included_subjects_common3.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(audit_rows).to_csv(OUT / 'input_audit.csv', index=False)
pd.DataFrame(demo_excluded).to_csv(OUT / 'demographic_exclusions.csv', index=False)

# ======================================================================
# EXACT BALANCED GAUSSIAN MARGINAL LIKELIHOOD
# Fixed terms: 0+Modality+Age:Modality+[Age^2,Age^3]:Modality+Sex
# Random: (0+Modality|Subject) + (1+Age|ROI:Modality)
# ======================================================================
U = np.column_stack([np.ones(n), a])
Q, _ = np.linalg.qr(U)
Z = Q.T @ U
Ymean = np.sqrt(R) * Yavg
Yq = Q.T @ Ymean
Yo = Ymean - Q @ Yq
Ycenter = Y - Yavg[:, :, None]
TP = np.einsum('ni,nmr->imr', Q, Ycenter, optimize=True)
SSperp = float(np.sum(Ycenter ** 2) - np.sum(TP ** 2))
Sproj = np.einsum('imr,jmr->mij', TP, TP, optimize=True)
del Ycenter, TP

pairs_L = [(i, j) for i in range(M) for j in range(i)]
q_cov = M + len(pairs_L)


def subject_cov(th):
    LL = np.zeros((M, M))
    LL[np.diag_indices(M)] = np.exp(th[:M])
    for k, (i, j) in enumerate(pairs_L):
        LL[i, j] = th[M + k]
    return LL @ LL.T


def roi_cov(th):
    LL = np.array([[np.exp(th[0]), 0.], [th[2], np.exp(th[1])]])
    return LL @ LL.T


def design(aa, ss, degree, scale=np.sqrt(R)):
    nn = len(aa)
    pp = M * (degree + 1) + 1
    xx = np.zeros((nn, M, pp))
    for mi in range(M):
        xx[:, mi, mi] = scale
        for dd in range(1, degree + 1):
            xx[:, mi, dd * M + mi] = scale * aa ** dd
    xx[:, :, -1] = scale * ss[:, None]
    return xx


def pack_cov(G):
    LL = np.linalg.cholesky(G + np.eye(M) * 1e-10)
    return np.r_[np.log(np.diag(LL)), [LL[i, j] for i, j in pairs_L]]


def pack_roi(G):
    LL = np.linalg.cholesky(G + np.eye(2) * 1e-10)
    return np.array([np.log(LL[0, 0]), np.log(LL[1, 1]), LL[1, 0]])


Gs0 = np.cov(Yavg, rowvar=False) * .7 + np.eye(M) * .02
Gr0 = np.array([[1e-5, 0.], [0., .005]])
initial = np.r_[np.log(.5), pack_cov(Gs0), pack_roi(Gr0)]
bounds = ([(-8, 2)] + [(-18, 3)] * M + [(-4, 4)] * len(pairs_L)
          + [(-18, 3), (-18, 3), (-2, 2)])


def make_likelihood(X):
    pp = X.shape[-1]
    Xq = np.einsum('ni,nmp->imp', Q, X, optimize=True)
    Xo = X - np.einsum('ni,imp->nmp', Q, Xq, optimize=True)
    Xqflat = Xq.reshape(2 * M, pp)
    Yqflat = Yq.reshape(2 * M)

    def likelihood(th, details=False):
        sig = float(np.exp(th[0]))
        Gs = subject_cov(th[1:1 + q_cov])
        Gr = roi_cov(th[1 + q_cov:1 + q_cov + 3])
        K = Z @ Gr @ Z.T
        B = sig * np.eye(M) + R * Gs
        C = sig * np.eye(2) + K
        H = np.kron(np.eye(2), B) + np.kron(K, np.eye(M))
        signatures = [np.linalg.slogdet(w) for w in (B, C, H)]
        if any(item[0] <= 0 for item in signatures):
            return np.inf
        ldB, ldC, ldH = [item[1] for item in signatures]
        iB, iC, iH = np.linalg.inv(B), np.linalg.inv(C), np.linalg.inv(H)
        XtX = (np.einsum('nmp,mk,nkq->pq', Xo, iB, Xo, optimize=True)
               + Xqflat.T @ iH @ Xqflat)
        Xty = (np.einsum('nmp,mk,nk->p', Xo, iB, Yo, optimize=True)
               + Xqflat.T @ iH @ Yqflat)
        try:
            fixed_beta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            return np.inf
        Eo = Yo - np.einsum('nmp,p->nm', Xo, fixed_beta)
        Eq = Yqflat - Xqflat @ fixed_beta
        qmean = (np.einsum('nm,mk,nk->', Eo, iB, Eo, optimize=True)
                 + Eq @ iH @ Eq)
        qcent = SSperp / sig + np.einsum('ij,mji->', iC, Sproj, optimize=True)
        logdet = ((n - 2) * ldB + ldH
                  + (R - 1) * (M * (n - 2) * np.log(sig) + M * ldC))
        loss = .5 * (logdet + qmean + qcent) / NOBS
        if not details:
            return float(loss)
        ll = -loss * NOBS - .5 * NOBS * np.log(2 * np.pi)
        vb = np.linalg.inv(XtX)
        predicted_fixed = np.einsum('nmp,p->nm', X / np.sqrt(R), fixed_beta)
        var_fixed = float(np.var(predicted_fixed, ddof=0))
        var_random = float(np.mean(np.diag(Gs)) + np.mean(
            [np.array([1, av]) @ Gr @ np.array([1, av]) for av in a]))
        denominator = var_fixed + var_random + sig
        return {'loglik': float(ll), 'beta': fixed_beta, 'Vbeta': vb,
                'subject_cov': Gs, 'ROI_cov': Gr, 'residual_var': sig,
                'R2_marginal': var_fixed / denominator,
                'R2_conditional': (var_fixed + var_random) / denominator,
                'variance_fixed': var_fixed, 'variance_random': var_random,
                'min_eig_subject': float(np.linalg.eigvalsh(Gs).min()),
                'min_eig_ROI': float(np.linalg.eigvalsh(Gr).min())}
    return likelihood

# ======================================================================
# ANALYSIS 1: LINEAR / QUADRATIC / CUBIC + MODEL COMPARISON + CV
# ======================================================================
say('\nANALYSIS 1 - MODEL COMPARISON')
models = {}
for degree in (1, 2, 3):
    xx = design(a, sex, degree)
    like = make_likelihood(xx)
    say('Fitting degree', degree)
    fit = minimize(like, initial, method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': MAX_ITERATIONS, 'ftol': 4e-12,
                            'gtol': 2e-7, 'maxls': 30, 'maxcor': 15})
    if not fit.success:
        warnings.warn(f'Degree {degree} may not have converged: {fit.message}')
    md = like(fit.x, details=True)
    if not isinstance(md, dict):
        raise RuntimeError(f'Degree {degree}: failed likelihood evaluation.')
    md.update(degree=degree, p=xx.shape[-1], converged=bool(fit.success),
              optimizer_iterations=int(fit.nit), optimizer_message=str(fit.message),
              cov_params=fit.x.copy())
    models[degree] = md
    initial = fit.x.copy()
    say('degree=', degree, 'LL=', round(md['loglik'], 2),
        'R2m=', round(md['R2_marginal'], 5), 'converged=', fit.success)

model_rows = []
for d in (1, 2, 3):
    md = models[d]
    kk = md['p'] + len(md['cov_params'])
    model_rows.append({
        'degree': d, 'model': ['Linear', 'Quadratic', 'Cubic'][d - 1],
        'n_subjects': n, 'n_ROIs_per_modality': R, 'n_observations': NOBS,
        'fixed_parameters': md['p'], 'total_parameters': kk,
        'converged': md['converged'], 'iterations': md['optimizer_iterations'],
        'logLik_ML': md['loglik'], 'AIC': 2 * kk - 2 * md['loglik'],
        'BIC': kk * np.log(NOBS) - 2 * md['loglik'],
        'R2_marginal_approx': md['R2_marginal'],
        'R2_conditional_approx': md['R2_conditional'],
        'residual_variance': md['residual_var']})
for d in (2, 3):
    current = model_rows[d - 1]
    prior = model_rows[d - 2]
    statistic = max(0, 2 * (models[d]['loglik'] - models[d - 1]['loglik']))
    current.update({'LRT_vs_previous_chisq': statistic,
                    'LRT_vs_previous_df': M,
                    'LRT_vs_previous_p': float(chi2.sf(statistic, M)),
                    'Delta_AIC': current['AIC'] - prior['AIC'],
                    'Delta_BIC': current['BIC'] - prior['BIC'],
                    'Delta_R2m': current['R2_marginal_approx'] - prior['R2_marginal_approx'],
                    'Delta_R2c': current['R2_conditional_approx'] - prior['R2_conditional_approx']})

# Each fold has exactly the same train/test subjects for all polynomial degrees.
folds = list(KFold(n_splits=N_CV_FOLDS, shuffle=True,
                   random_state=RANDOM_SEED).split(age))
cv_rows = []
for d in (1, 2, 3):
    metrics = []
    for foldno, (itrain, itest) in enumerate(folds, 1):
        train_raw, test_raw = raw[itrain], raw[itest]
        mu = train_raw.mean(axis=0)
        sd = train_raw.std(axis=0, ddof=0)
        if (sd <= 0).any():
            raise ValueError('An ROI has zero SD in a training fold.')
        ztrain = (train_raw - mu) / sd
        ztest = (test_raw - mu) / sd
        meantrain, meantest = ztrain.mean(axis=2), ztest.mean(axis=2)
        Xtrain = design(a[itrain], sex[itrain], d, scale=1.)
        coefficients = np.linalg.lstsq(Xtrain.reshape(-1, Xtrain.shape[-1]),
                                         meantrain.reshape(-1), rcond=None)[0]
        prediction = np.einsum('nmp,p->nm',
                               design(a[itest], sex[itest], d, scale=1.), coefficients)
        mse_means = float(np.mean((meantest - prediction) ** 2))
        mse_rois = float(np.mean((ztest - prediction[:, :, None]) ** 2))
        baseline_means = float(np.mean((meantest - meantest.mean(axis=0)) ** 2))
        baseline_rois = float(np.mean((ztest - ztest.mean(axis=0, keepdims=True)) ** 2))
        rec = {'degree': d, 'fold': foldno, 'test_subjects': len(itest),
               'MSE_subject_mean': mse_means, 'MSE_all_ROI': mse_rois,
               'R2_subject_mean': 1 - mse_means / baseline_means if baseline_means > 0 else np.nan,
               'R2_all_ROI': 1 - mse_rois / baseline_rois if baseline_rois > 0 else np.nan,
               'variance_subject_mean': baseline_means, 'variance_all_ROI': baseline_rois}
        metrics.append(rec)
        cv_rows.append(rec)
    weights = np.array([x['test_subjects'] for x in metrics])
    row = model_rows[d - 1]
    for field in ('MSE_subject_mean', 'MSE_all_ROI'):
        row['CV_' + field] = float(np.average([x[field] for x in metrics], weights=weights))
    for outcome, variance in [('subject_mean', 'variance_subject_mean'),
                              ('all_ROI', 'variance_all_ROI')]:
        row['CV_R2_' + outcome] = float(1 - row['CV_MSE_' + outcome] /
            np.average([x[variance] for x in metrics], weights=weights))
for d in (2, 3):
    for outcome in ('subject_mean', 'all_ROI'):
        base = model_rows[0]['CV_MSE_' + outcome]
        model_rows[d - 1]['CV_delta_MSE_percent_vs_linear_' + outcome] = float(
            100 * (base - model_rows[d - 1]['CV_MSE_' + outcome]) / base)

plt.rcParams.update({'font.size': 11, 'axes.linewidth': .85, 'pdf.fonttype': 42})
xx_age = np.linspace(age.min(), age.max(), 300)
fig, axs = plt.subplots(1, 3, figsize=(14.3, 4.3), sharex=True)
for mi, (ax, mod, color) in enumerate(zip(axs, MODS, COLORS)):
    ax.scatter(age, Yavg[:, mi], s=8, alpha=.16, color=color, rasterized=False,
               edgecolors='none')
    for d, style, label in ((1, '-', 'Linear'), (2, '--', 'Quadratic'), (3, ':', 'Cubic')):
        xp = design((xx_age - age_mean) / 20, np.full(len(xx_age), sex.mean()), d, scale=1.)
        yp = np.einsum('nmp,p->nm', xp, models[d]['beta'])[:, mi]
        ax.plot(xx_age, yp, style, color=color, lw=2, label=label)
    ax.set_title(mod, fontweight='bold')
    ax.set_xlabel('Age (years)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
axs[0].set_ylabel('Mean within-ROI standardized score (z)')
fig.suptitle('Age model comparison: same random-effects covariance', fontsize=13)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'Analysis1_linear_quadratic_cubic.{ext}', dpi=50, bbox_inches='tight')
if SHOW_PLOTS:
    plt.show()
plt.close(fig)

# ======================================================================
# ANALYSIS 2: THREE-MODALITY LINEAR LMM SLOPES AND THREE CONTRASTS
# ======================================================================
say('\nANALYSIS 2 - LINEAR LMM (NO PERMUTATIONS)')
linear = models[1]
fixed_beta, fixed_vcov = linear['beta'], linear['Vbeta']
P = len(fixed_beta)


def test_contrast(w):
    effect = float(w @ fixed_beta)
    se = float(np.sqrt(max(0., w @ fixed_vcov @ w)))
    zstat = effect / se if se > 0 else np.nan
    pval = float(2 * norm.sf(abs(zstat))) if np.isfinite(zstat) else np.nan
    return {'beta_z_per_year': effect, 'beta_z_per_decade': 10 * effect,
            'SE_z_per_year': se, 'CI95_low': effect - 1.96 * se,
            'CI95_high': effect + 1.96 * se, 'z_stat': zstat, 'p_ML': pval,
            'p_ML_text': pformat(pval)}


slope_rows, pair_rows = [], []
for mi, mod in enumerate(MODS):
    w = np.zeros(P)
    w[M + mi] = 1 / 20
    slope_rows.append({'modality': mod, 'H0': 'age beta = 0', **test_contrast(w)})
for mi in range(M):
    for mj in range(mi + 1, M):
        w = np.zeros(P)
        w[M + mi] = 1 / 20
        w[M + mj] = -1 / 20
        pair_rows.append({'contrast': MODS[mi] + ' minus ' + MODS[mj],
                          'H0': 'difference in age slopes = 0', **test_contrast(w)})
for table in (slope_rows, pair_rows):
    adjusted = bh([row['p_ML'] for row in table])
    for row, qvalue in zip(table, adjusted):
        row['q_BH_FDR'] = float(qvalue)
        row['q_BH_FDR_text'] = pformat(qvalue)


# ADDITIONAL EXPORT ONLY: full linear-LMM coefficients and random covariance.
# The fitted model and all existing analyses remain unchanged.
fixed_rows = []
fixed_names = ([f'Intercept [{mod}]' for mod in MODS] +
               [f'Age x {mod} (per decade)' for mod in MODS] + ['Sex [male vs female]'])
for idx, term in enumerate(fixed_names):
    w = np.zeros(P)
    w[idx] = 0.5 if M <= idx < 2 * M else 1.0  # age was scaled by 20 years
    estimate = float(w @ fixed_beta)
    se = float(np.sqrt(max(0.0, w @ fixed_vcov @ w)))
    z = estimate / se if se > 0 else np.nan
    pval = float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan
    fixed_rows.append({'term': term, 'beta': estimate, 'SE': se,
                       'CI95_low': estimate - 1.96 * se,
                       'CI95_high': estimate + 1.96 * se,
                       'z_stat': z, 'p': pval, 'pFDR': np.nan,
                       'units': 'z-score per decade' if M <= idx < 2 * M
                                else 'z-score'})
# Preserve the two existing BH-FDR families for age slopes and contrasts.
for mi in range(M):
    fixed_rows[M + mi]['pFDR'] = slope_rows[mi]['q_BH_FDR']
fixed_df = pd.DataFrame(fixed_rows)

random_rows = []
Gs = linear['subject_cov']
Gr = linear['ROI_cov']
for i, mod in enumerate(MODS):
    random_rows.append({'group': 'Subject', 'term': f'Intercept [{mod}] variance',
                        'estimate': float(Gs[i, i]), 'units': 'z-score squared'})
for i in range(M):
    for j in range(i + 1, M):
        random_rows.append({'group': 'Subject',
                            'term': f'Intercept [{MODS[i]}] x [{MODS[j]}] covariance',
                            'estimate': float(Gs[i, j]), 'units': 'z-score squared'})
random_rows.extend([
    {'group': 'ROI within modality', 'term': 'Random intercept variance',
     'estimate': float(Gr[0, 0]), 'units': 'z-score squared'},
    {'group': 'ROI within modality', 'term': 'Random age slope variance (per year squared)',
     'estimate': float(Gr[1, 1] / 400), 'units': 'z-score squared / year squared'},
    {'group': 'ROI within modality', 'term': 'Intercept-age slope covariance (per year)',
     'estimate': float(Gr[0, 1] / 20), 'units': 'z-score squared / year'},
    {'group': 'Residual', 'term': 'Residual variance',
     'estimate': float(linear['residual_var']), 'units': 'z-score squared'}])
random_df = pd.DataFrame(random_rows)

# Figure exactly as requested: one point per person per modality.
fig, ax = plt.subplots(figsize=(11.4, 7))
for mi, (mod, color) in enumerate(zip(MODS, COLORS)):
    ax.scatter(age, Yavg[:, mi], s=25, color=color, alpha=.25,
               edgecolors='none', rasterized=False)
    xplot = design((xx_age - age_mean) / 20,
                   np.full(len(xx_age), sex.mean()), 1, scale=1.)
    pp = np.einsum('nmp,p->nm', xplot, fixed_beta)[:, mi]
    xp_this = xplot[:, mi, :]
    band = np.sqrt(np.clip(np.einsum('np,pq,nq->n', xp_this, fixed_vcov, xp_this),
                           0, np.inf))
    ax.plot(xx_age, pp, color=color, lw=3,
            label=f'{mod} (β={slope_rows[mi]["beta_z_per_year"]:+.4f}/year)')
    ax.fill_between(xx_age, pp - 1.96 * band, pp + 1.96 * band,
                    color=color, alpha=.30, lw=0)
ax.axhline(0, color='.55', lw=.9, ls='--')
ax.set(xlabel='Age (years)', ylabel='Mean within-ROI standardized score (z)',
       xlim=(age.min(), age.max()), ylim=(-1.5, 2.0),
       title='Age-related trajectories across three MRI modalities')
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'Analysis2_three_modalities_linear_LMM.{ext}',
                dpi=50, bbox_inches='tight')
if SHOW_PLOTS:
    plt.show()
plt.close(fig)

# ======================================================================
# ANALYSIS 3: AGE EFFECTS IN THE 360 ROI, EACH MODALITY
# ROI-specific adjusted OLS β and HC3 CI for clarity, not LMM BLUPs.
# Statistical inference treats SUBJECTS as observations.
# ======================================================================
say('\nANALYSIS 3 - ROI BETAS AND SPATIAL PERMUTATIONS')
Xreg = np.column_stack((np.ones(n), sex, age - age_mean))
XtX_inv = np.linalg.inv(Xreg.T @ Xreg)
Hdiag = np.einsum('ij,jk,ik->i', Xreg, XtX_inv, Xreg)
Breg = XtX_inv @ Xreg.T
age_projection = Breg[2]
hc3_weights = (age_projection / np.maximum(1 - Hdiag, 1e-10)) ** 2
Y_flat = Y.reshape(n, M * R)
B_all = Breg @ Y_flat
resid = Y_flat - Xreg @ B_all
roi_beta = B_all[2].reshape(M, R)             # z units / year
roi_se = np.sqrt(np.maximum(hc3_weights @ resid ** 2, 0)).reshape(M, R)
roi_t = np.divide(roi_beta, roi_se, out=np.zeros_like(roi_beta), where=roi_se > 0)
# Asymptotic t reference with n-3 df for HC3-adjusted single-ROI regressions.
roi_p = 2 * student_t.sf(np.abs(roi_t), df=n - 3)
roi_q = np.vstack([bh(roi_p[mi]) for mi in range(M)])

roi_rows = []
for mi, mod in enumerate(MODS):
    for ri, roiname in enumerate(ROI_NAMES):
        roi_rows.append({
            'modality': mod, 'roi_id': roiname,
            'atlas_label': ROI_REFERENCE.loc[ri, 'atlas_label'], 'N': n,
            'beta_age_z_per_year': float(roi_beta[mi, ri]),
            'beta_age_z_per_decade': float(10 * roi_beta[mi, ri]),
            'SE_HC3': float(roi_se[mi, ri]),
            'CI95_low_HC3': float(roi_beta[mi, ri] - 1.96 * roi_se[mi, ri]),
            'CI95_high_HC3': float(roi_beta[mi, ri] + 1.96 * roi_se[mi, ri]),
            't_HC3': float(roi_t[mi, ri]),
            'p_HC3': float(roi_p[mi, ri]),
            'q_BH_FDR_within_modality_360': float(roi_q[mi, ri]),
            'significant_FDR05': bool(roi_q[mi, ri] < MAP_FDR_ALPHA)})

# Each comparison is a SUBJECT-wise difference map (N x 360), which
# retains the subject pairing and spatial covariance between ROIs.
comparisons = [(0, 1), (0, 2), (1, 2)]
D = np.stack([Y[:, i, :] - Y[:, j, :] for i, j in comparisons], axis=1)
# Residualize all differences with respect to intercept and sex.
Xnull = np.column_stack([np.ones(n), sex])
Dn = D.reshape(n, -1)
Dn_resid = Dn - Xnull @ np.linalg.lstsq(Xnull, Dn, rcond=None)[0]
# Residualized age, same for original and any within-sex permutation.
a_resid = age - Xnull @ np.linalg.lstsq(Xnull, age, rcond=None)[0]
a_denom = float(a_resid @ a_resid)
if a_denom <= 0:
    raise ValueError('No age variation after adjusting for Sex.')
observed_diff = (a_resid @ Dn_resid / a_denom).reshape(3, R)
assert np.allclose(observed_diff,
                   np.stack([roi_beta[i] - roi_beta[j] for i, j in comparisons]),
                   atol=1e-9)
observed_rms = np.sqrt(np.mean(observed_diff ** 2, axis=1))

# Test the null: no sex-adjusted age association in the PAIRED
# modality-difference ROI map. Permute age across WHOLE SUBJECTS within
# each sex group; preserve the full 360-ROI map within each subject.
rng = np.random.default_rng(RANDOM_SEED)
groups = [np.flatnonzero(sex == val) for val in np.unique(sex)]
extreme_rms = np.zeros(3, dtype=np.int64)
extreme_roi = np.zeros((3, R), dtype=np.int64)
maxT_extreme = np.zeros(3, dtype=np.int64)
for iteration in range(N_MAP_PERMUTATIONS):
    age_perm = age.copy()
    for inds in groups:
        age_perm[inds] = rng.permutation(age[inds])
    # Within-sex permutations keep sex-group means unchanged.
    ar_perm = age_perm - Xnull @ np.linalg.lstsq(Xnull, age_perm, rcond=None)[0]
    beta_perm = (ar_perm @ Dn_resid / float(ar_perm @ ar_perm)).reshape(3, R)
    rms_perm = np.sqrt(np.mean(beta_perm ** 2, axis=1))
    extreme_rms += (rms_perm >= observed_rms - 1e-12)
    extreme_roi += (np.abs(beta_perm) >= np.abs(observed_diff) - 1e-12)
    maxT_extreme += (np.max(rms_perm) >= observed_rms - 1e-12)
    if (iteration + 1) % 1000 == 0:
        say(' Permutations', iteration + 1, '/', N_MAP_PERMUTATIONS)
p_global = (extreme_rms + 1) / (N_MAP_PERMUTATIONS + 1)
p_global_maxT = (maxT_extreme + 1) / (N_MAP_PERMUTATIONS + 1)
q_global_bh = bh(p_global)
p_each_roi = (extreme_roi + 1) / (N_MAP_PERMUTATIONS + 1)
q_each_roi = np.vstack([bh(p_each_roi[j]) for j in range(3)])

spatial_summary, spatial_roi_rows = [], []
for pi, (mi, mj) in enumerate(comparisons):
    rpear, _ = pearsonr(roi_beta[mi], roi_beta[mj])
    rspear, _ = spearmanr(roi_beta[mi], roi_beta[mj])
    aligned_signs = np.mean(np.sign(roi_beta[mi]) == np.sign(roi_beta[mj]))
    contrast_name = f'{MODS[mi]} minus {MODS[mj]}'
    spatial_summary.append({
        'contrast': contrast_name, 'n_subjects': n, 'n_ROIs': R,
        'observed_RMS_beta_difference_z_per_year': float(observed_rms[pi]),
        'observed_mean_beta_difference_z_per_year': float(observed_diff[pi].mean()),
        'observed_median_abs_beta_difference_z_per_year': float(np.median(np.abs(observed_diff[pi]))),
        'pearson_r_spatial_descriptive': float(rpear),
        'spearman_r_spatial_descriptive': float(rspear),
        'same_sign_fraction': float(aligned_signs),
        'permutation_p_global_RMS': float(p_global[pi]),
        'permutation_q_BH_3': float(q_global_bh[pi]),
        'permutation_p_maxT_FWER_3': float(p_global_maxT[pi]),
        'n_permutations': N_MAP_PERMUTATIONS,
        'permutation_null': 'sex-adjusted age effect on paired modality-difference ROI map = 0'})
    for ri, roi in enumerate(ROI_NAMES):
        spatial_roi_rows.append({
            'contrast': contrast_name, 'roi_id': roi,
            'atlas_label': ROI_REFERENCE.loc[ri, 'atlas_label'],
            'difference_age_beta_z_per_year': float(observed_diff[pi, ri]),
            'difference_age_beta_z_per_decade': float(10 * observed_diff[pi, ri]),
            'permutation_p': float(p_each_roi[pi, ri]),
            'q_BH_FDR_within_pair_360': float(q_each_roi[pi, ri]),
            'significant_FDR05': bool(q_each_roi[pi, ri] < MAP_FDR_ALPHA)})

# Convenient ROI × modality / contrast matrices as separate Excel sheets.
beta_wide = pd.DataFrame({'roi_id': ROI_NAMES, 'atlas_label': ROI_REFERENCE['atlas_label'], **{
    mod: roi_beta[i] for i, mod in enumerate(MODS)}})
diff_wide = pd.DataFrame({'roi_id': ROI_NAMES, 'atlas_label': ROI_REFERENCE['atlas_label'], **{
    f'{MODS[i]} - {MODS[j]}': observed_diff[k] for k, (i, j) in enumerate(comparisons)}})

# ======================================================================
# CORTICAL RENDERS USING EXPLICIT HCP-MMP1.0 LABEL-TO-ROI MAPPING
# ======================================================================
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


def render_cortical_maps():
    """Render signed absolute slopes plus SD-normalized regional magnitude maps.

    Relative map = (|beta_r| - mean_cortex(|beta|)) / SD_cortex(|beta|).
    Its reference remains the cortical MEAN, and SD only rescales the spread.
    This affects visualization only, not the LMM or the spatial bootstrap test.
    """
    mandatory = [get_path(x) for x in (LEFT_MESH, RIGHT_MESH, LEFT_LABELS, RIGHT_LABELS)]
    if any(path is None for path in mandatory):
        raise RuntimeError('Atlas paths missing; expected automatic atlas preparation.')
    for path in mandatory:
        if not path.is_file():
            raise FileNotFoundError(f'HCP surface input not found: {path}')
    left_mesh, right_mesh, left_lab_path, right_lab_path = mandatory
    left_info = load_vertex_labels(left_lab_path)
    right_info = load_vertex_labels(right_lab_path)
    manual_path = get_path(ROI_LABEL_MAPPING_CSV)
    if manual_path is not None and not manual_path.is_file():
        raise FileNotFoundError(f'ROI override mapping not found: {manual_path}')
    label_map = derive_surface_mapping(ROI_REFERENCE, left_info, right_info, manual_path)
    label_map.to_csv(OUT / 'HCP360_surface_mapping_VERIFIED.csv', index=False)
    label_map.to_excel(OUT / 'HCP360_surface_mapping_VERIFIED.xlsx', index=False)
    label_arrays = {'L': left_info[0], 'R': right_info[0]}
    mesh_paths = {'L': left_mesh, 'R': right_mesh}
    background = {'L': load_optional_background(LEFT_SULC),
                  'R': load_optional_background(RIGHT_SULC)}

    # Per-ROI z-score age slopes, expressed as standardized change per decade.
    decade_betas = 10.0 * roi_beta
    # Percentile is used ONLY for color clipping; exact beta is preserved.
    absolute_limit = (float(BRAIN_ABSOLUTE_FIXED_LIMIT) if BRAIN_ABSOLUTE_FIXED_LIMIT is not None
                      else float(np.percentile(np.abs(decade_betas), BRAIN_MAP_PERCENTILE)))
    absolute_limit = max(absolute_limit, 1e-8)
    magnitude_decade_betas = np.abs(decade_betas)
    cortical_magnitude_mean = magnitude_decade_betas.mean(axis=1, keepdims=True)
    magnitude_deviation = magnitude_decade_betas - cortical_magnitude_mean

    # The reference for zero is the cortical MEAN of absolute age slopes.
    # SD is used only to place all modalities on a comparable spread scale.
    sd_scale = magnitude_decade_betas.std(axis=1, ddof=0, keepdims=True)
    if not np.all(np.isfinite(sd_scale)) or np.any(sd_scale <= 1e-12):
        raise ValueError(
            'Cannot SD-normalize regional magnitude maps: zero or nonfinite '
            'cortical SD in at least one modality.')
    relative = magnitude_deviation / sd_scale
    assert np.allclose(relative.mean(axis=1), 0., atol=1e-10)
    relative_limit = (float(BRAIN_RELATIVE_FIXED_LIMIT) if BRAIN_RELATIVE_FIXED_LIMIT is not None
                      else float(np.percentile(np.abs(relative), BRAIN_MAP_PERCENTILE)))
    relative_limit = max(relative_limit, 1e-8)
    specifications = [('absolute', decade_betas, absolute_limit,
                       'Age beta (within-ROI SD / 10 years)')]
    if BRAIN_MAPS_RELATIVE:
        specifications.append(('relative', relative, relative_limit,
                               'Relative age-effect magnitude (SD-normalized)'))
    views = [('L', 'lateral', 'Left lateral'),
             ('L', 'medial', 'Left medial'),
             ('R', 'lateral', 'Right lateral'),
             ('R', 'medial', 'Right medial')]
    generated = []
    for measure, values_per_modality, limit, legend in specifications:
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        for mi, mod in enumerate(MODS):
            say('BRAIN RENDER:', measure, mod, '(PyVista=', BRAIN_RENDER_BACKEND == 'pyvista', ')')
            vertex_data = {}
            for hemi in ('L', 'R'):
                labels = label_arrays[hemi]
                vals = np.full(len(labels), np.nan)
                for item in label_map.loc[label_map.hemi == hemi].itertuples(index=False):
                    ri = int(item.roi_id.split('_')[1]) - 1
                    vals[labels == item.label_id] = values_per_modality[mi, ri]
                vertex_data[hemi] = vals
            # High-resolution screenshots are composed in a tight, 2x2 layout.
            images = []
            for hemi, view, title in views:
                if BRAIN_RENDER_BACKEND == 'pyvista':
                    img = _pyvista_brain_view(mesh_paths[hemi], vertex_data[hemi],
                                              hemi, view, norm)
                elif BRAIN_RENDER_BACKEND == 'matplotlib':
                    img = _matplotlib_brain_view(mesh_paths[hemi], vertex_data[hemi],
                                                 hemi, view, background[hemi], norm)
                else:
                    raise ValueError('BRAIN_RENDER_BACKEND must be pyvista or matplotlib')
                images.append((img, title))
            fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), facecolor='white')
            for ax, (img, title) in zip(axes.flat, images):
                ax.imshow(img, interpolation='lanczos')
                ax.set_title(title, fontsize=11, fontweight='medium', pad=1)
                ax.set_axis_off()
            fig.subplots_adjust(left=.015, right=.985, top=.90, bottom=.105,
                                wspace=.015, hspace=.055)
            subtitle = ('Absolute, sex-adjusted age effects' if measure == 'absolute'
                        else 'Regional age-effect magnitude relative to cortical average')
            fig.suptitle(f'{mod} | {subtitle}', fontsize=15, y=.965, fontweight='medium')
            scalar_map = ScalarMappable(norm=norm, cmap=BRAIN_CMAP)
            scalar_map.set_array([])
            cax = fig.add_axes([.285, .067, .43, .018])
            cb = fig.colorbar(scalar_map, cax=cax, orientation='horizontal', extend='neither')
            cb.set_label(legend, fontsize=10)
            cb.ax.tick_params(labelsize=9)
            fstem = f'Analysis3_brain_{measure}_{mod.replace(" ", "_")}_per_decade'
            for ext in ('png', 'pdf'):
                saved = OUT / f'{fstem}.{ext}'
                fig.savefig(saved, dpi=BRAIN_SAVE_DPI, bbox_inches='tight', facecolor='white')
                generated.append(str(saved))
            if SHOW_PLOTS and BRAIN_MAP_SHOW_PLOTS:
                plt.show()
            plt.close(fig)
    # A precise audit of what the two types of figures represent.
    pd.DataFrame({'modality': MODS,
                  'mean_beta_z_per_decade': decade_betas.mean(axis=1),
                  'mean_absolute_beta_z_per_decade': magnitude_decade_betas.mean(axis=1),
                  'relative_map_formula': '(|beta_region| - mean_cortex(|beta|)) / SD_cortex(|beta|)',
                  'regional_magnitude_SD_per_decade': sd_scale[:, 0],
                  'relative_color_unit': 'dimensionless (SD-normalized)',
                  'limits_absolute_color': absolute_limit,
                  'limits_relative_color': relative_limit,
                  'clipping_percentile': BRAIN_MAP_PERCENTILE,
                  'relative_fixed_limit': BRAIN_RELATIVE_FIXED_LIMIT,
                  'absolute_fixed_limit': BRAIN_ABSOLUTE_FIXED_LIMIT,
                  'colormap': BRAIN_CMAP}).to_csv(
                      OUT / 'Analysis3_brain_render_color_audit.csv', index=False)
    return {'status': 'rendered', 'files': generated,
            'mode': BRAIN_RENDER_BACKEND, 'n_figures': len(generated)//2,
            'color_scale_absolute_decade': absolute_limit,
            'color_scale_relative_decade': relative_limit,
            'mesh_labels': [str(p) for p in mandatory],
            'mapping': 'HCP360_surface_mapping_VERIFIED.xlsx'}

surface_status = render_cortical_maps()
if REQUIRE_BRAIN_RENDERS and surface_status['status'] != 'rendered':
    raise RuntimeError('Brain renders were not generated. Please check atlas files.')

# ======================================================================
# ANALYSIS 3B: PAIRED SUBJECT-LEVEL BOOTSTRAP OF SPATIAL AGE PATTERNS
# ======================================================================
# The target here is relative SPATIAL ORGANIZATION of the 360 regional
# age slopes, NOT their overall mean or magnitude (already tested by LMM).
# For each modality, we standardize its *map* across 360 ROIs solely for
# this analysis. The original absolute ROI beta maps/renders are unchanged.
# Patterns are spatially standardized absolute age-slope magnitudes.
# Pattern distance = sqrt(mean((pattern_A - pattern_B)**2)); this is the global summary statistic of map difference across the 360 cortical ROIs.
#                  = sqrt(2 * (1 - Pearson r)) for population-standardized maps.
# In each bootstrap iteration, resample whole SUBJECTS with replacement,
# preserving their CR/GM/FC data, ROI layout, age and sex together, and
# RE-FIT sex-adjusted ROI age slopes (same OLS as observed).
#
# Null calibration: center the bootstrap *vector of pattern differences*:
# d_b_null = (pattern_A_b - pattern_B_b) - (pattern_A_obs-pattern_B_obs)
# T_null = ||d_b_null||/sqrt(R). T_obs=||d_obs||/sqrt(R).
# This is a centered nonparametric bootstrap global test under H0 of equal
# POPULATION standardized spatial profiles, approximately calibrated under
# subject-level iid sampling and smooth/nondegenerate normalizations.
# Do not mistake uncentered bootstrap distances for a null distribution;
# uncentered samples describe estimation uncertainty under the fitted effect.
# This does NOT test the unnormalized maps or require a neuromaps spin test.
# ======================================================================
say('\nANALYSIS 3B - PAIRED BOOTSTRAP SPATIAL PATTERN DIFFERENCES')


def _standardize_roi_patterns(beta_3x360):
    beta_3x360 = np.asarray(beta_3x360, dtype=float)
    cent = beta_3x360 - beta_3x360.mean(axis=-1, keepdims=True)
    sd = np.sqrt(np.mean(cent**2, axis=-1, keepdims=True))
    if not np.all(np.isfinite(sd)) or np.any(sd < 1e-10):
        raise ValueError('Cannot bootstrap a constant or non-finite cortical beta map.')
    return cent / sd


# Compare the cortical *magnitude* of the age associations, regardless
# of whether each regional beta is positive or negative.
# For the bootstrap distance, the pre-existing SD spatial normalization is
# intentionally retained: it yields the bounded 0..2 Pearson-equivalent
# pattern distance. SD normalization is only for cortical map visualization.
pattern_obs = _standardize_roi_patterns(np.abs(roi_beta))
pattern_diffs_obs = np.stack([pattern_obs[i] - pattern_obs[j]
                              for i, j in comparisons], axis=0)
pattern_distance_obs = np.sqrt(np.mean(pattern_diffs_obs**2, axis=1))
pattern_r_obs = np.asarray([float(np.mean(pattern_obs[i] * pattern_obs[j]))
                            for i, j in comparisons])
assert np.allclose(pattern_distance_obs**2, 2 * (1 - pattern_r_obs), atol=1e-9)

# Batch weighted-OLS refitting: multinomial counts are exactly equivalent
# to resampling N subject rows WITH replacement and running original OLS.
# Shape Y_flat = subjects x (3*360); Xreg = subjects x 3.
_rng_boot = np.random.default_rng(PATTERN_BOOTSTRAP_SEED)
B = int(N_PATTERN_BOOTSTRAP)
null_distance = np.empty((B, len(comparisons)), dtype=float)
boot_distance = np.empty((B, len(comparisons)), dtype=float)
if B < 199:
    raise ValueError('Use at least 199 bootstrap samples; 5000 is recommended.')

for k0 in range(0, B, PATTERN_BOOTSTRAP_BATCH):
    k1 = min(k0 + PATTERN_BOOTSTRAP_BATCH, B)
    bsz = k1 - k0
    # One common set of subject indices for all 3 modalities and 360 ROI.
    indices = _rng_boot.integers(0, n, size=(bsz, n))
    counts = np.zeros((bsz, n), dtype=np.float64)
    np.add.at(counts, (np.arange(bsz)[:, None], indices), 1.)
    # Keep age/sex in the X columns and refit on the resampled subjects.
    # X' W X: batch x 3 x 3;  X' W Y: batch x 3 x 1080.
    weighted_cross = np.einsum('bn,ni,nj->bij', counts, Xreg, Xreg, optimize=True)
    weighted_xy = np.einsum('bn,ni,nk->bik', counts, Xreg, Y_flat, optimize=True)
    try:
        reg_coefficients = np.linalg.solve(weighted_cross, weighted_xy)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Bootstrap resample produced singular age/sex design.') from exc
    age_betas_boot = reg_coefficients[:, 2, :].reshape(bsz, M, R)
    patterns_boot = _standardize_roi_patterns(np.abs(age_betas_boot))
    for pidx, (i, j) in enumerate(comparisons):
        db = patterns_boot[:, i, :] - patterns_boot[:, j, :]
        boot_distance[k0:k1, pidx] = np.sqrt(np.mean(db**2, axis=1))
        # Calibrate the global distance relative to the zero-difference null.
        null_distance[k0:k1, pidx] = np.sqrt(
            np.mean((db - pattern_diffs_obs[pidx])**2, axis=1))
    if k1 % 500 == 0 or k1 == B:
        say(f'  Paired bootstrap: {k1:,}/{B:,}')

# A distinct p for each pair, then BH-FDR across all three pairs.
boot_p = (1 + np.sum(null_distance >= pattern_distance_obs[None, :] - 1e-12,
                     axis=0)) / (B + 1)
boot_q = bh(boot_p)
# Descriptive percentile CI for the observed pattern distance. IMPORTANT:
# These *uncentered* CIs do not, by themselves, test equality of patterns.
boot_ci_low = np.percentile(boot_distance, 2.5, axis=0)
boot_ci_high = np.percentile(boot_distance, 97.5, axis=0)
pattern_rows = []
for pidx, (mi, mj) in enumerate(comparisons):
    record = {
        'contrast': f'{MODS[mi]} vs {MODS[mj]}',
        'row_modality': MODS[mj], 'column_modality': MODS[mi],
        'n_subjects': n, 'n_ROIs': R,
        'observed_pattern_distance': float(pattern_distance_obs[pidx]),
        'pattern_distance_percent_of_theoretical_maximum': float(100.0 * pattern_distance_obs[pidx] / 2.0),
        'observed_Pearson_spatial_r': float(pattern_r_obs[pidx]),
        'bootstrap_distance_CI95_low': float(boot_ci_low[pidx]),
        'bootstrap_distance_CI95_high': float(boot_ci_high[pidx]),
        'p_centered_bootstrap_null': float(boot_p[pidx]),
        'q_BH_FDR_3': float(boot_q[pidx]),
        'significant_FDR05': bool(boot_q[pidx] < 0.05),
        'n_paired_bootstraps': B,
        'null_method': 'Centered paired subject bootstrap; full OLS refit',
        'H0': 'Equal population standardized 360-ROI cortical age-slope patterns',
        'normalization': 'Absolute magnitude |beta|; then subtract mean_cortex(|beta|) and divide by SD_cortex(|beta|) across 360 ROI for pattern test',
        'age_effect_transform': 'abs(beta) for all modalities',
    }
    pattern_rows.append(record)
    say(f'  {record["contrast"]}: D={record["observed_pattern_distance"]:.4f}; '
        f'95% bootstrap CI [{record["bootstrap_distance_CI95_low"]:.4f}, '
        f'{record["bootstrap_distance_CI95_high"]:.4f}]; '
        f'p_boot={record["p_centered_bootstrap_null"]:.5g}; '
        f'q_FDR={record["q_BH_FDR_3"]:.5g}')
pattern_results_df = pd.DataFrame(pattern_rows)
pattern_results_df.to_csv(OUT / 'Analysis3_Paired_bootstrap_spatial_patterns.csv', index=False)
if PATTERN_SAVE_NULL_DISTRIBUTIONS:
    pd.DataFrame({
        'bootstrap_iteration': np.arange(1, B + 1),
        **{f'null_{MODS[i]}_vs_{MODS[j]}': null_distance[:, p]
           for p, (i, j) in enumerate(comparisons)},
        **{f'estimated_{MODS[i]}_vs_{MODS[j]}': boot_distance[:, p]
           for p, (i, j) in enumerate(comparisons)},
    }).to_csv(OUT / 'Analysis3_Paired_bootstrap_distributions.csv', index=False)

# Compact triangular display. Values are *pattern distances* (not Spearman).
# Differences near 0 mean matching spatial profiles, larger mean more distinct.
from matplotlib.patches import Rectangle
PAIRWISE_MATRIX_ROWS = ['GM', 'FC rest']
PAIRWISE_MATRIX_COLS = ['CR', 'GM']
pattern_lookup = {frozenset((x['row_modality'], x['column_modality'])): x
                  for x in pattern_rows}

def _stars(qval):
    if qval < .001: return '***'
    if qval < .01: return '**'
    if qval < .05: return '*'
    return ''

# Compact, publication-style triangular matrix: three equally gray square cells.
# Percent of the theoretical maximum pattern distance (2), not percent of
# significant ROIs nor percent of explained variance. Bootstrap p/q are unchanged.
# The figure has NO colorbar because color encodes no measured quantity.
fig = plt.figure(figsize=(6.4, 6.0), facecolor='white')
ax = fig.add_axes([.28, .34, .47, .47])
cell_size = .94
for ri, row_mod in enumerate(PAIRWISE_MATRIX_ROWS):
    for ci, col_mod in enumerate(PAIRWISE_MATRIX_COLS):
        if row_mod == col_mod:
            continue
        rec = pattern_lookup[frozenset((row_mod, col_mod))]
        distance = float(rec['observed_pattern_distance'])
        distance_percent = 100.0 * distance / PATTERN_MAX_DISTANCE
        if not 0.0 <= distance_percent <= 100.0 + 1e-7:
            raise ValueError(f'Pattern distance outside theoretical range: {distance}')
        ax.add_patch(Rectangle((ci - cell_size/2, ri - cell_size/2),
                               cell_size, cell_size,
                               facecolor=PATTERN_CELL_GREY,
                               edgecolor=PATTERN_CELL_BORDER, linewidth=1.8))
        ax.text(ci, ri - .10, f'{distance_percent:.1f}%',
                ha='center', va='center', fontweight='bold', fontsize=20,
                color='#111111')
        stars = _stars(rec['q_BH_FDR_3'])
        ax.text(ci, ri + .18, stars if stars else 'ns',
                ha='center', va='center', fontweight='bold', fontsize=20,
                color='#111111')
ax.set_xlim(-.5, 1.5)
ax.set_ylim(1.5, -.5)
ax.set_aspect('equal')
ax.set_xticks([0, 1], PAIRWISE_MATRIX_COLS, fontsize=14, fontweight='bold')
ax.set_yticks([0, 1], PAIRWISE_MATRIX_ROWS, fontsize=14, fontweight='bold')
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=10)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.suptitle('Differences in cortical aging patterns', fontsize=17, y=.94)
fig.text(.5, .25, 'Spatial pattern distance (% of theoretical maximum)',
         ha='center', va='center', fontsize=12, fontweight='bold')
fig.text(.5, .155,
         f'Paired subject bootstrap · {B:,} resamples · BH-FDR (3 pairs)',
         ha='center', va='center', fontsize=9, color='#444444')
fig.text(.5, .11, '* q < 0.05     ** q < 0.01     *** q < 0.001',
         ha='center', va='center', fontsize=9, color='#444444')
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'Analysis3_Paired_bootstrap_pattern_matrix.{ext}',
                dpi=320, bbox_inches='tight', facecolor='white')
if SHOW_PLOTS:
    plt.show()
plt.close(fig)

# Null distribution diagnostics for all 3 pairs (vertical observed line).
fig, axs = plt.subplots(1, 3, figsize=(12.3, 3.4))
for pi, (mi, mj) in enumerate(comparisons):
    ax = axs[pi]
    ax.hist(null_distance[:, pi], bins=50, color='#8fc8c3',
            edgecolor='white', linewidth=.3, alpha=.9)
    ax.axvline(pattern_distance_obs[pi], lw=2.2, color='#0a7c74',
               label='Observed pattern difference')
    ax.set_title(f'{MODS[mi]} vs {MODS[mj]}\n'
                 f'p={boot_p[pi]:.3g}, q={boot_q[pi]:.3g}', fontsize=10)
    ax.set_xlabel('Pattern distance under centered bootstrap null')
    ax.spines[['top', 'right']].set_visible(False)
axs[0].set_ylabel('Bootstrap resamples')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'Analysis3_Paired_bootstrap_null_distributions.{ext}',
                dpi=280, bbox_inches='tight')
if SHOW_PLOTS: plt.show()
plt.close(fig)

pattern_matrix_df = pd.DataFrame({
    'row_modality': PAIRWISE_MATRIX_ROWS,
    'CR': [pattern_lookup[frozenset(('CR', row))]['observed_pattern_distance']
           for row in PAIRWISE_MATRIX_ROWS],
    'GM': [np.nan,
           pattern_lookup[frozenset(('GM', 'FC rest'))]['observed_pattern_distance']],
})

# Spatial permutation summary figure (not a substitute for the brain renders).
fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.65), sharey=True)
for pi, (mi, mj) in enumerate(comparisons):
    ax = axs[pi]
    ax.scatter(roi_beta[mi], roi_beta[mj], s=12, alpha=.45,
               color=COLORS[mi], edgecolors='none')
    lim = float(np.max(np.abs(np.r_[roi_beta[mi], roi_beta[mj]]))) * 1.08
    ax.plot([-lim, lim], [-lim, lim], color='.5', lw=1, ls='--')
    ax.axhline(0, color='.83', lw=.7)
    ax.axvline(0, color='.83', lw=.7)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(f'{MODS[mi]} β (z/year)')
    if pi == 0:
        ax.set_ylabel(f'{MODS[mj]} β (z/year)')
    else:
        ax.set_ylabel(f'{MODS[mj]} β (z/year)')
    ax.set_title(f'{MODS[mi]} vs {MODS[mj]}\n'
                 f'p_perm(RMS)={pformat(p_global[pi])}; '
                 f'r={spatial_summary[pi]["pearson_r_spatial_descriptive"]:.2f}',
                 fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'Analysis3_spatial_comparison_scatter.{ext}',
                dpi=260, bbox_inches='tight')
if SHOW_PLOTS:
    plt.show()
plt.close(fig)

# ======================================================================
# EXCEL WORKBOOK WITH ALL RESULTS (MULTIPLE WELL-NAMED SHEETS)
# ======================================================================
say('\nWRITING EXCEL RESULTS')
excel = OUT / 'BrainAging_3modalities_ALL_results.xlsx'
with pd.ExcelWriter(excel, engine='openpyxl') as writer:
    tables = [
        ('01_Model_comparison', pd.DataFrame(model_rows)),
        ('02_Subjectwise_CV', pd.DataFrame(cv_rows)),
        ('03_LMM_age_slopes', pd.DataFrame(slope_rows)),
        ('04_LMM_pairwise', pd.DataFrame(pair_rows)),
        ('15_LMM_fixed_all', fixed_df),
        ('16_LMM_random_cov', random_df),
        ('05_ROI_age_betas', pd.DataFrame(roi_rows)),
        ('06_ROI_beta_matrix', beta_wide),
        ('07_Map_comparisons', pd.DataFrame(spatial_summary)),
        ('13_Paired_bootstrap_test', pattern_results_df),
        ('14_Bootstrap_matrix', pattern_matrix_df),
        ('08_ROI_pairwise_perm', pd.DataFrame(spatial_roi_rows)),
        ('09_Map_difference_matrix', diff_wide),
        ('10_Included_subjects', pd.DataFrame({'ID': ids, 'Age': age, 'Sex': sexes})),
        ('11_Input_audit', pd.DataFrame(audit_rows)),
        ('12_HCP_ROI_reference', ROI_REFERENCE)]
    for name, frame in tables:
        frame.to_excel(writer, sheet_name=name, index=False)
        worksheet = writer.sheets[name]
        worksheet.freeze_panes = 'A2'
        worksheet.auto_filter.ref = worksheet.dimensions
        for column in worksheet.columns:
            letter = column[0].column_letter
            max_len = max(len(str(cell.value)) for cell in list(column[:min(len(column), 100)]))
            worksheet.column_dimensions[letter].width = min(max(max_len + 2, 12), 42)

# Save standalone CSVs too, for external statistical/plotting workflows.
for name, frame in tables:
    frame.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')

metadata = {
    'input_files': {k: str(v) for k, v in zip(MODS, FILES)},
    'n_common_subjects': n, 'n_ROI_per_modality': R,
    'roi_reference_file': str(FILE_COORDINATES),
    'age_centering': float(age_mean), 'age_scaled_LMM': '(Age - mean(Age))/20',
    'LMM_fixed': '0+Modality+Modality:Age[+Modality:Age²+Modality:Age³]+Sex',
    'LMM_random': '(0+Modality|Subject)+(1+Age|ROI:Modality)',
    'LMM_p': 'Wald normal tests using marginal Gaussian ML fixed effect covariance',
    'R2': 'Approximate Gaussian variance partition, not a universal mixed-model R²',
    'CV': '10-fold by subject; trains a fixed-trend OLS on ROI means, not full LMM per fold',
    'ROI_beta_estimator': 'Separate sex-adjusted OLS for each ROI; HC3 uncertainty',
    'ROI_effect_size': 'Beta per 1 year / per decade, within-ROI z units',
    'brain_renders': 'Original signed beta by decade; relative maps use (|beta_region| - mean_cortex(|beta|)) / SD_cortex(|beta|); common +/-2 dimensionless PuOr_r scale; no spatial smoothing',
    'spatial_map_test': 'RMS across 360 paired modality ROI beta differences; '
                        'permute age by entire subject within sex; recompute ROI age effects',
    'spatial_pattern_test': 'Paired subject bootstrap with full sex-adjusted ROI OLS refitting; absolute magnitudes applied to observed and bootstrapped age-slope maps before spatial standardization; centered bootstrap null for pattern distance',
    'pairwise_matrix': '2 x 2 triangular magnitude-pattern distance matrix (white to teal, color display clipped to 1..2 = upper 50% of theoretical range); stars only from centered bootstrap test BH-FDR across 3 pairs',
    'paired_bootstrap_n': N_PATTERN_BOOTSTRAP, 'paired_bootstrap_seed': PATTERN_BOOTSTRAP_SEED,
    'permutation_count': N_MAP_PERMUTATIONS, 'random_seed': RANDOM_SEED,
    'rendered_surfaces': surface_status,
    'convergence': {str(d): {'converged': models[d]['converged'],
                            'message': models[d]['optimizer_message'],
                            'iterations': models[d]['optimizer_iterations']}
                    for d in (1, 2, 3)},
    'statistical_notes': [
        'Analysis 2 has NO permutations. Three parametric LMM age slope pairs only.',
        'Spatial testing is of age-related ROI slope differences, not absolute level differences.',
        'An RMS map difference does not, by itself, test spatial correlation significance.',
        'Permutations are subject-level within sex; the whole ROI map stays paired.',
        'Two independent FDR families in LMM: 3 slopes and 3 pairwise contrasts.',
        'ROI-age slopes: BH across 360 ROIs separately per modality.',
        'Pairwise ROI-map tests: BH across 360 ROIs separately per modality pair.',
        'Global age-permutation RMS p corrected across 3 pairs by BH and maxT.',
        'Paired bootstrap pattern p values use centered uncertainty of magnitude-transformed and spatially normalized age-beta maps (not spins), and BH across 3 pairs.',
        'Absolute values are used ONLY for relative cortical maps and paired bootstrap spatial-pattern comparisons; LMM and original signed effects are unchanged.',
        'All analyses require complete values for all 360 ROI in all 3 modalities.',
        'Atlas mapping must be checked against the source Excel ROI numbering.',
        'Non-converged ML fits should not be used to interpret the LRT.']}
(OUT / 'run_diagnostics.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

say('\nDONE. Excel:', excel)
say('Matched N:', n)
say('Linear LMM slopes:', pd.DataFrame(slope_rows)[['modality', 'beta_z_per_year', 'p_ML', 'q_BH_FDR']].to_string(index=False))
say('Spatial global permutation:', pd.DataFrame(spatial_summary)[
    ['contrast', 'observed_RMS_beta_difference_z_per_year', 'permutation_p_global_RMS',
     'permutation_q_BH_3']].to_string(index=False))
say('Paired bootstrap spatial-pattern test:', pattern_results_df[['contrast','observed_pattern_distance','p_centered_bootstrap_null','q_BH_FDR_3']].to_string(index=False))
say('Surface map status:', surface_status['status'])
say('Elapsed:', round(time.monotonic() - START, 1), 's')
