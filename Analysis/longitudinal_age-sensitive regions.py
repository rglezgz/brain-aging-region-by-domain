# -*- coding: utf-8 -*-
"""Combined longitudinal mixed-effects and age-varying rank prediction.


PIPELINE
--------
1. DATA LOADING AND PREPROCESSING
   - Load baseline (T1) and follow-up (T2) data for three modalities:
     cerebrovascular (HRF delay), gray matter (GM atrophy), and
     functional connectivity (FC nodal strength).
  
2. INDIVIDUAL BASELINE REGIONAL RANKING
   - Independently rank the 360 cortical ROIs within each participant
     for HRF delay, GM atrophy, and FC nodal strength.
   - Normalize ranks to approximately 0-1, averaging ties.
   - HRF: higher rank = longer hemodynamic delay.
   - GM and FC: inverted ranks, so higher rank = lower baseline value.
   - This ranking direction is an operational convention, not proof of damage.
   - Use each modality-specific rank map as a separate predictor
     of subsequent longitudinal brain changes.

3. ANALYSIS A: LONGITUDINAL CROSS-MODAL ASSOCIATIONS
   - Divide participants into two baseline age groups:
     <40 years and >=40 years.
   - Calculate annualized regional changes:
       Delta_Brain = (T2 - T1) / dt
   - Standardize longitudinal changes and baseline measurements
     separately within each ROI and age group.
   - Fit crossed-random-intercept mixed-effects models:

       Delta_Brain_z ~ Rank_T1 + Brain_T1_z + Age_T1 + Sex
                       + (1|Participant) + (1|ROI)

   - Evaluate all nine predictor-outcome combinations:
       CR rank -> CR, GM, FC changes
       GM rank  -> HRF, GM, FC changes
       FC rank  -> HRF, GM, FC changes
   - Fit each combination separately in both age groups
     (18 mixed-effects models in total).
   - Estimate beta coefficients, standard errors, Wald p-values,
     and 95% confidence intervals.
   - Apply Benjamini-Hochberg FDR correction across the six
     tests associated with each baseline predictor.
   - Generate three age-group comparison figures showing
     beta coefficients, 95% CIs, and FDR significance.

4. ANALYSIS B: INTERSUBJECT SPATIAL SIMILARITY
   - Quantify similarity between individual baseline rank maps
     separately for CR, GM, and FC.
   - Randomly sample 2,500 participant pairs per modality.
   - Calculate Pearson correlations across shared valid ROIs.
   - Summarize the distributions of intersubject correlations.
   - Export the correlation distributions to Excel.
   - No core-region identification or glass-brain plots.

5. ANALYSIS C: AGE-VARYING LONGITUDINAL ASSOCIATIONS
   - Estimate age-dependent associations between baseline
     regional ranks and subsequent brain changes.
   - Evaluate all nine predictor-outcome combinations.
   - Estimate local regression coefficients at 1-year age intervals.
   - Use Gaussian age weighting with a 15-year bandwidth.
   - Include participants within +/-3 bandwidths of target age.
   - Require at least 25 participants and an effective N >=18.
   - Calculate annualized longitudinal changes.
   - Apply weighted ROI-wise standardization.
   - Center changes, ranks, and baseline values within subjects.
   - Fit local weighted linear regression:

       Delta_Brain_z ~ Rank_T1 + Brain_T1_z
                       + (Age_T1 - Target_Age) + Sex

   - Estimate participant-clustered sandwich standard errors
     and 95% confidence intervals.
   - Export age-specific beta coefficients, standard errors,
     confidence intervals, and effective sample sizes.
   - Generate three age-varying figures, one per baseline
     predictor, showing HRF, GM, and FC outcome curves.


REQUIREMENTS
------------
numpy, pandas, scipy, matplotlib, openpyxl, statsmodels
"""
import os
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
matplotlib.rcParams['svg.fonttype'] = 'none'
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

ROI = [f'ROI_{i}' for i in range(1, 361)]
# Single folder containing all six T1/T2 Excel files.
DATA_DIR = Path(r'C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen')

# Edit file names here only; no need to change the loading code below.
FILES = {
    'ATROPHY_T1': 'GM_HCP360_ses1.xlsx',
    'HRF_T1': 'CR_HCP360_ses1.xlsx',
    'FC_T1': 'FC_rest_HCP360_ses1.xlsx',
    'ATROPHY_T2': 'GM_HCP360_ses2_382.xlsx',
    'HRF_T2': 'CR_HCP360_ses2_382.xlsx',
    'FC_T2': 'FC_rest_HCP360_ses2_382.xlsx',
}

OUT = Path(r'C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Results\long_age-sensitive regions') 
OUT.mkdir(parents=True, exist_ok=True)

# Fail early with a clear list of any missing input files.
missing = [str(DATA_DIR / filename) for filename in FILES.values()
           if not (DATA_DIR / filename).is_file()]
if missing:
    raise FileNotFoundError('Missing input files:\n' + '\n'.join(missing))

PALETTE = {'ATROPHY':'#1f77b4', 'HRF':'#d62728', 'FC':'#2ca02c'}
LOCAL_BW_YEARS = 15.0
LOCAL_AGE_STEP = 1.0
LOCAL_WINDOW_SD = 3.0
LOCAL_MIN_SUBJECTS = 25
LOCAL_MIN_EFF_N = 18.0
LOCAL_CI_Z = 1.96

def load(p):
    df=pd.read_excel(p); df.columns=df.columns.str.strip()
    df['ID']=df['ID'].astype(str).str.strip()
    return df.drop_duplicates('ID').set_index('ID')

print('Loading files...')
# corrected T2 files (define the sample + dt)
at2 =load(DATA_DIR / FILES['ATROPHY_T2'])
hrf2=load(DATA_DIR / FILES['HRF_T2'])
fc2 =load(DATA_DIR / FILES['FC_T2'])
ids_use=at2.index.tolist()
# demographics come from the T2 files (Age_T1, Age_T2, dt, Sex)
age =pd.to_numeric(at2['Age_T1'],errors='coerce').values
sexn=at2['Sex'].astype(str).str.lower().map({'m':1,'male':1,'f':0,'female':0}).values
dt  =pd.to_numeric(at2['dt'],errors='coerce').values

# T1 baseline files
atr_t1=load(DATA_DIR / FILES['ATROPHY_T1'])
hrf_t1=load(DATA_DIR / FILES['HRF_T1'])
fc_t1 =load(DATA_DIR / FILES['FC_T1'])
# Coordinates not needed: core/glass-brain analysis removed.

def mat(df): return df.reindex(ids_use)[ROI].apply(pd.to_numeric,errors='coerce').values
AT1=mat(atr_t1); AT2=mat(at2)
HRF1=mat(hrf_t1); HRF2=mat(hrf2)
def harmonize(X):                               # FC scale harmonization
    tot=np.nansum(X,1,keepdims=True); tot[tot==0]=np.nan; return X/tot*360.0
FC1=harmonize(mat(fc_t1)); FC2=harmonize(mat(fc2))
n=len(ids_use)
print(f'  Sample: n={n} (<40: {(age<40).sum()}, >=40: {(age>=40).sum()}) | dt range {np.nanmin(dt):.0f}-{np.nanmax(dt):.0f}')

# ---------------------------------------------------------------------------
# 2. WITHIN-SUBJECT RANK MAPS
# ---------------------------------------------------------------------------
def within_subject_rank(X):
    z=np.full_like(X,np.nan,dtype=float)
    for i in range(X.shape[0]):
        h=X[i]; ok=np.isfinite(h)
        if ok.sum()>10:
            z[i,ok]=rankdata(h[ok])/ok.sum()
    return z

RANKS={
    'HRF': within_subject_rank(HRF1),
    'ATROPHY': 1.0 + 1.0 / np.sum(np.isfinite(AT1), axis=1, keepdims=True) - within_subject_rank(AT1),
    'FC': 1.0 + 1.0 / np.sum(np.isfinite(FC1), axis=1, keepdims=True) - within_subject_rank(FC1),
}
# Inverted GM/FC ranks preserve the original rank range (1/N ... 1).
# All downstream analyses use these modality-specific rank directions.

# ---------------------------------------------------------------------------
# 3. ANALYSIS A
# ---------------------------------------------------------------------------
def effect(mask, T1, T2, rank_mat):
    """
    Crossed mixed-effects model:

        delta_zBrain ~ Rank_T1 + zBrain_T1 + Age_T1 + Sex
                       + (1|Participant) + (1|ROI)

    Implementation notes
    --------------------
    - Annualized change = (T2 - T1) / dt.
    - Annualized change and baseline values are z-scored separately within
      each ROI across participants in the corresponding age group.
    - Rank_T1 is the within-participant rank across the 360 ROIs.
    - Participant and ROI are crossed random intercepts.
    - No within-participant demeaning is applied here because participant
      dependence is modeled explicitly by the random intercept.
    - P values are asymptotic Wald tests from the fitted mixed model.
    """
    idx = np.where(mask)[0]

    # Annualized longitudinal change
    dch = (T2[idx] - T1[idx]) / dt[idx, None]

    # z-score across participants separately for each ROI
    dch_mean = np.nanmean(dch, axis=0)
    dch_sd = np.nanstd(dch, axis=0)
    dch_sd[(~np.isfinite(dch_sd)) | (dch_sd < 1e-9)] = np.nan
    dchz = (dch - dch_mean) / dch_sd

    base = T1[idx]
    base_mean = np.nanmean(base, axis=0)
    base_sd = np.nanstd(base, axis=0)
    base_sd[(~np.isfinite(base_sd)) | (base_sd < 1e-9)] = np.nan
    baseline_z = (base - base_mean) / base_sd

    ranks = rank_mat[idx]

    rows = []
    for a, i in enumerate(idx):
        for r in range(360):
            if (
                np.isfinite(dchz[a, r])
                and np.isfinite(ranks[a, r])
                and np.isfinite(baseline_z[a, r])
                and np.isfinite(age[i])
                and np.isfinite(sexn[i])
            ):
                rows.append((
                    str(ids_use[i]),       # participant ID
                    f"ROI_{r+1}",          # ROI ID
                    dchz[a, r],            # annualized z-change
                    ranks[a, r],           # baseline regional rank
                    baseline_z[a, r],      # baseline z-value
                    age[i],
                    sexn[i],
                ))

    df = pd.DataFrame(
        rows,
        columns=[
            "Participant", "ROI", "dch",
            "RankT1", "BaselineZ", "Age", "Sex"
        ],
    )

    if df.empty:
        raise ValueError("No complete observations available for mixed model.")

    # One dummy top-level group + two variance components gives truly
    # crossed random intercepts: (1|Participant) + (1|ROI).
    # Patsy requires NumPy/object categorical dtypes, not pandas StringDtype.
    df["Participant"] = df["Participant"].astype(str).astype(object)
    df["ROI"] = df["ROI"].astype(str).astype(object)
    df["_all"] = 1

    model = smf.mixedlm(
        "dch ~ RankT1 + BaselineZ + Age + Sex",
        data=df,
        groups=df["_all"],
        re_formula="0",
        vc_formula={
            "Participant": "0 + C(Participant)",
            "ROI": "0 + C(ROI)",
        },
        use_sparse=True,
    )

    # Try a few optimizers because large crossed models can occasionally
    # have convergence problems with one optimizer.
    result = None
    last_error = None
    for method in ("lbfgs", "bfgs", "cg"):
        try:
            candidate = model.fit(
                reml=False,
                method=method,
                maxiter=1000,
                disp=False,
            )
            result = candidate
            if getattr(candidate, "converged", True):
                break
        except Exception as exc:
            last_error = exc

    if result is None:
        raise RuntimeError(
            f"Mixed model failed with all optimizers. Last error: {last_error}"
        )

    b = float(result.params["RankT1"])
    se = float(result.bse["RankT1"])
    p = float(result.pvalues["RankT1"])

    return b, se, p

print('Analysis A (crossed mixed-effects: Participant + ROI random intercepts)...')
MODS=['HRF','ATROPHY','FC']
OUTCOME_T1={'HRF':HRF1,'ATROPHY':AT1,'FC':FC1}
OUTCOME_T2={'HRF':HRF2,'ATROPHY':AT2,'FC':FC2}
PRED_LABEL={'HRF':'Cerebrovascular','ATROPHY':'GM','FC':'FC'}
OUTCOME_LABEL={'HRF':'Cerebrovascular','ATROPHY':'GM','FC':'FC'}

def bh(p):
    p=np.asarray(p,float); o=np.argsort(p); m=len(p); q=np.full(m,np.nan)
    r=p[o]*m/np.arange(1,m+1); r=np.minimum.accumulate(r[::-1])[::-1]; q[o]=np.clip(r,0,1); return q

def stars(q): return '***' if q<0.001 else ('**' if q<0.01 else ('*' if q<0.05 else 'n.s.'))

resA={}
qmapA={}
keys_plot=[('HRF','<40'),('HRF','>=40'),('ATROPHY','<40'),('ATROPHY','>=40'),('FC','<40'),('FC','>=40')]
for pred in MODS:
    print(f'  Predictor rank: {PRED_LABEL[pred]}')
    res_pred={}
    for lbl,mask in [('<40',age<40),('>=40',age>=40)]:
        for out in MODS:
            res_pred[(out,lbl)] = effect(mask, OUTCOME_T1[out], OUTCOME_T2[out], RANKS[pred])
        print(
            f'    {lbl}: ' + ' | '.join([
                f"{out} b={res_pred[(out,lbl)][0]:+.4f} p={res_pred[(out,lbl)][2]:.4f}"
                for out in MODS
            ])
        )
    qv=bh([res_pred[k][2] for k in keys_plot])
    qmap_pred={k:q for k,q in zip(keys_plot,qv)}
    print('    FDR q:', {f'{m}/{g}':round(qmap_pred[(m,g)],4) for m,g in keys_plot})
    resA[pred]=res_pred
    qmapA[pred]=qmap_pred


# Shared dimensions for group-comparison and age-varying figures.
FIGSIZE = (7.2, 5.2)

# Group comparison plots: one per baseline modality, no figure titles.
for predictor in MODS:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    groups = ['<40', '>=40']
    x = np.arange(len(groups))
    offsets = [-0.22, 0.0, 0.22]
    for j, outcome in enumerate(MODS):
        betas = np.array([resA[predictor][(outcome, group)][0] for group in groups])
        ses = np.array([resA[predictor][(outcome, group)][1] for group in groups])
        ax.errorbar(x + offsets[j], betas, yerr=1.96 * ses,
                    fmt='o', capsize=4, color=PALETTE[outcome],
                    markeredgecolor='black', label=OUTCOME_LABEL[outcome])
        for xi, beta, se, group in zip(x + offsets[j], betas, ses, groups):
            q = qmapA[predictor][(outcome, group)]
            ax.annotate(stars(q), (xi, beta), xytext=(0, 10 if beta >= 0 else -16),
                        textcoords='offset points', ha='center', fontsize=9)
    ax.axhline(0, color='#555555', ls='--', lw=1)
    ax.set_xticks(x, ['< 40 years', '≥ 40 years'])
    ax.set_ylabel('Effect on annualized longitudinal change, β (95% CI)')
    ax.legend(loc='best', frameon=False, ncol=3, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    stem = os.path.join(OUT, f'group_comparison_rank_{predictor}')
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def weighted_z_by_roi(X, w):
    """
    Weighted z-score separately for each ROI across subjects.

    X: subjects x ROIs
    w: one Gaussian age weight per subject
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)

    ok = np.isfinite(X)
    ww = np.where(ok, w[:, None], 0.0)

    sw = ww.sum(axis=0)

    safe = np.where(ok, X, 0.0)
    mu = np.divide(
        (safe * ww).sum(axis=0),
        sw,
        out=np.full(X.shape[1], np.nan),
        where=sw > 0,
    )

    xc = np.where(ok, X - mu[None, :], 0.0)

    var = np.divide(
        (xc * xc * ww).sum(axis=0),
        sw,
        out=np.full(X.shape[1], np.nan),
        where=sw > 0,
    )

    sd = np.sqrt(var)
    sd[(~np.isfinite(sd)) | (sd < 1e-12)] = np.nan

    return (X - mu[None, :]) / sd[None, :]


# =============================================================================
# 6. LOCAL AGE-VARYING MODEL
# =============================================================================

def local_weighted_effect(age0, T1, T2, rank_mat, bandwidth=LOCAL_BW_YEARS):
    """
    Estimate the vulnerability-rank beta at one target age.

    Model:
        annualized_change_z ~ vulnerability_rank
                              + baseline_z
                              + (Age-age0)
                              + Sex

    Observations are participant x ROI.

    Returns:
        beta_rank,
        cluster_robust_SE,
        CI95_low,
        CI95_high,
        local_subject_N,
        Kish_effective_N
    """

    # -------------------------------------------------------------------------
    # A. Select the age neighborhood
    # -------------------------------------------------------------------------
    distance = np.abs(age - age0)

    keep = (
        np.isfinite(age)
        & np.isfinite(sexn)
        & np.isfinite(dt)
        & (dt > 0)
        & (distance <= LOCAL_WINDOW_SD * bandwidth)
    )

    idx = np.where(keep)[0]

    if len(idx) < LOCAL_MIN_SUBJECTS:
        return (np.nan,) * 7 + (len(idx), np.nan)

    # -------------------------------------------------------------------------
    # B. Gaussian age weights
    # -------------------------------------------------------------------------
    wi = np.exp(-0.5 * ((age[idx] - age0) / bandwidth) ** 2)

    # Kish effective sample size
    neff = (wi.sum() ** 2) / (np.sum(wi ** 2) + 1e-12)

    if neff < LOCAL_MIN_EFF_N:
        return (np.nan,) * 7 + (len(idx), neff)

    # -------------------------------------------------------------------------
    # C. Annualized longitudinal change
    # -------------------------------------------------------------------------
    change = (T2[idx] - T1[idx]) / dt[idx, None]

    # Locally standardize each ROI using the same age weights
    change_z = weighted_z_by_roi(change, wi)
    baseline_z = weighted_z_by_roi(T1[idx], wi)

    vulnerability = rank_mat[idx]

    # -------------------------------------------------------------------------
    # D. Within-subject centering across the 360 ROIs
    #
    # This isolates the participant's relative spatial vulnerability pattern,
    # rather than between-person differences in global mean level.
    # -------------------------------------------------------------------------
    change_c = change_z - np.nanmean(change_z, axis=1, keepdims=True)
    vuln_c = vulnerability - np.nanmean(vulnerability, axis=1, keepdims=True)
    baseline_c = baseline_z - np.nanmean(baseline_z, axis=1, keepdims=True)

    valid = (
        np.isfinite(change_c)
        & np.isfinite(vuln_c)
        & np.isfinite(baseline_c)
    )

    subject_i, roi_i = np.where(valid)

    if len(subject_i) < 100:
        return (np.nan,) * 7 + (len(idx), neff)

    # -------------------------------------------------------------------------
    # E. Stack subject x ROI observations
    # -------------------------------------------------------------------------
    y = change_c[subject_i, roi_i]

    X = np.column_stack([
        np.ones(len(subject_i)),                 # intercept
        vuln_c[subject_i, roi_i],                # coefficient of interest
        baseline_c[subject_i, roi_i],            # baseline ROI value
        age[idx][subject_i] - age0,              # local linear age term
        sexn[idx][subject_i],                    # sex
    ])

    row_weights = wi[subject_i]
    cluster_id = subject_i.astype(int)

    good = (
        np.isfinite(y)
        & np.isfinite(X).all(axis=1)
        & np.isfinite(row_weights)
        & (row_weights > 0)
    )

    y = y[good]
    X = X[good]
    row_weights = row_weights[good]
    cluster_id = cluster_id[good]

    if len(y) <= X.shape[1] + 5:
        return (np.nan,) * 7 + (len(idx), neff)

    # -------------------------------------------------------------------------
    # F. Weighted least squares
    # -------------------------------------------------------------------------
    XtWX = X.T @ (row_weights[:, None] * X)
    bread = np.linalg.pinv(XtWX)

    beta = bread @ (X.T @ (row_weights * y))
    residual = y - X @ beta

    # -------------------------------------------------------------------------
    # G. TWO DISTINCT UNCERTAINTY ESTIMATORS
    # Conventional WLS treats participant x ROI observations as independent.
    # This produces narrow intervals, but may underestimate uncertainty.
    # Participant-clustered SE accounts for within-participant ROI dependence.
    # The beta estimates are identical for both approaches.
    # -------------------------------------------------------------------------
    N = len(y)
    p = X.shape[1]
    sigma2 = float(np.sum(row_weights * residual ** 2) / (N - p))
    covariance_conventional = sigma2 * bread

    # Fast participant-level score aggregation, avoiding repeated full masks.
    G = np.unique(cluster_id).size
    scores = np.zeros((int(cluster_id.max()) + 1, p), dtype=float)
    np.add.at(scores, cluster_id, X * (row_weights * residual)[:, None])
    meat = scores.T @ scores
    covariance_cluster = bread @ meat @ bread
    if G > 1 and N > p:
        covariance_cluster *= (G / (G - 1)) * ((N - 1) / (N - p))

    beta_rank = float(beta[1])
    se_conventional = float(np.sqrt(max(covariance_conventional[1, 1], 0.0)))
    se_cluster = float(np.sqrt(max(covariance_cluster[1, 1], 0.0)))
    return (
        beta_rank,
        se_conventional,
        beta_rank - LOCAL_CI_Z * se_conventional,
        beta_rank + LOCAL_CI_Z * se_conventional,
        se_cluster,
        beta_rank - LOCAL_CI_Z * se_cluster,
        beta_rank + LOCAL_CI_Z * se_cluster,
        len(idx), neff,
    )




# Intersubject similarity of ranks (no core-region calculation).
print('Analysis B: intersubject rank-map similarity...')
SIM = {}
for pred in MODS:
    rank_mat = RANKS[pred]
    valid = [i for i in range(n) if np.isfinite(rank_mat[i]).sum() > 300]
    rng = np.random.default_rng(0)
    correlations = []
    if len(valid) >= 2:
        for _ in range(2500):
            i, j = rng.choice(valid, 2, replace=False)
            mask = np.isfinite(rank_mat[i]) & np.isfinite(rank_mat[j])
            if mask.sum() > 2:
                correlations.append(pearsonr(rank_mat[i, mask], rank_mat[j, mask])[0])
    SIM[pred] = np.asarray(correlations)
    print(f'{pred}: mean intersubject r={np.nanmean(SIM[pred]):.3f}' if correlations else f'{pred}: insufficient data')

# Export mixed-effects results and similarity distributions.
mixed_rows = []
for pred in MODS:
    for (out, group), (beta, se, pval) in resA[pred].items():
        mixed_rows.append(dict(Predictor=pred, Outcome=out, Age_group=group,
                               Beta=beta, SE=se, CI95_low=beta-1.96*se,
                               CI95_high=beta+1.96*se, P=pval,
                               FDR_q=qmapA[pred][(out, group)]))
pd.DataFrame(mixed_rows).to_excel(os.path.join(OUT, 'mixed_effects_results.xlsx'), index=False)
with pd.ExcelWriter(os.path.join(OUT, 'intersubject_similarity.xlsx')) as writer:
    for pred in MODS:
        pd.DataFrame({'Pearson_r': SIM[pred]}).to_excel(writer, sheet_name=pred, index=False)

# Gaussian local regression: age-varying predictive value of each baseline rank.
OUTCOME_LABEL = {'HRF':'Cerebrovascular', 'ATROPHY':'GM atrophy', 'FC':'Functional connectivity'}
age_grid = np.arange(np.ceil(np.nanmin(age)), np.floor(np.nanmax(age))+0.001, LOCAL_AGE_STEP)
rows = []
for predictor in MODS:
    print(f'Age-varying analysis: baseline {predictor} rank')
    for outcome in MODS:
        for target_age in age_grid:
            beta, se_conv, low_conv, high_conv, se_cluster, low_cluster, high_cluster, local_n, eff_n = local_weighted_effect(
                age0=target_age, T1=OUTCOME_T1[outcome], T2=OUTCOME_T2[outcome],
                rank_mat=RANKS[predictor], bandwidth=LOCAL_BW_YEARS)
            rows.append(dict(Predictor=predictor, Outcome=outcome, Age=target_age,
                             Beta=beta,
                             SE_conventional=se_conv,
                             CI95_low=low_conv, CI95_high=high_conv,
                             CI95_low_conventional=low_conv,
                             CI95_high_conventional=high_conv,
                             SE_cluster=se_cluster,
                             CI95_low_cluster=low_cluster,
                             CI95_high_cluster=high_cluster,
                             Local_N=local_n, Effective_N=eff_n,
                             Bandwidth_years=LOCAL_BW_YEARS))
results = pd.DataFrame(rows)
results.to_excel(os.path.join(OUT, 'age_varying_all_predictors_bw15.xlsx'), index=False)

for predictor in MODS:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for outcome in MODS:
        d = results.loc[(results.Predictor == predictor) & (results.Outcome == outcome)].sort_values('Age')
        d = d.loc[np.isfinite(d[['Beta','CI95_low','CI95_high']]).all(axis=1)]
        if d.empty:
            continue
        x = d.Age.to_numpy(float)
        ax.plot(x, d.Beta.to_numpy(float), color=PALETTE[outcome], lw=3, label=OUTCOME_LABEL[outcome])
        ax.fill_between(x, d.CI95_low.to_numpy(float), d.CI95_high.to_numpy(float),
                        color=PALETTE[outcome], alpha=0.10, linewidth=0)
    ax.axhline(0, color='#555555', ls='--', lw=1.2)
    ax.set_xlabel('Age (years)', fontsize=13)
    ax.set_ylabel('Effect on annualized longitudinal change, β(Age)', fontsize=12)
    ax.legend(loc='upper center', frameon=False, ncol=3)
    ax.spines[['top','right']].set_visible(False)
    ax.text(0.01, 0.02, 'Gaussian bandwidth = 15 years; shaded bands = conventional WLS 95% CI',
            transform=ax.transAxes, ha='left', va='bottom', fontsize=9)
    fig.tight_layout()
    stem = os.path.join(OUT, f'age_varying_rank_{predictor}_bw15')
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved', stem)
print('DONE. Results in:', OUT)
