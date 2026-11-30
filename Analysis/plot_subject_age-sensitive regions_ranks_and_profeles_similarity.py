"""T1 common-subject ROI rank heatmaps and pairwise spatial-profile correlations.
Dependencies: numpy pandas scipy matplotlib openpyxl
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import rankdata, friedmanchisquare
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

INPUT_DIR = Path(r'C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen')
FILES = {'CR': INPUT_DIR / 'CR_HCP360_ses1.xlsx', 'GM': INPUT_DIR / 'GM_HCP360_ses1.xlsx', 'FC': INPUT_DIR / 'FC_rest_HCP360_ses1.xlsx'}
SHEETS = {'CR': 'delays', 'GM': 'Atrophy_with_demo_fixed', 'FC': 'Sheet1'}
OUTPUT_DIR = Path(r'C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Results\long_age-sensitive regions\subject_roi_rank_heatmaps')
N_ROI = 360
CMAP = 'magma'
SORT_SUBJECTS = 'ID'  # 'ID' or 'Age'
SHOW_PLOTS = True
DPI = 300
BINS = 40
# Explicit visit columns are filtered to T1. If absent, files must be T1-only.
VISIT_COLUMNS = ('visit', 'session', 'ses', 'timepoint', 'wave')
T1_VALUES = {'1', '01', 't1', 'ses1', 'ses01', 'session1', 'visit1', 'baseline', 'v1'}


def clean_id(v):
    if pd.isna(v):
        return None
    s = str(v).strip()
    return re.sub(r'\.0$', '', s) if s else None


def read_modality(mod):
    path = FILES[mod]
    if not path.exists():
        raise FileNotFoundError(f'{mod}: file not found: {path}')
    df = pd.read_excel(path, sheet_name=SHEETS[mod], engine='openpyxl')
    names = {str(c).strip().lower(): c for c in df.columns}
    visit_col = next((names[c] for c in VISIT_COLUMNS if c in names), None)
    if visit_col is not None:
        visit = df[visit_col].astype(str).str.strip().str.lower().str.replace(r'[\s_\-]', '', regex=True).str.replace(r'\.0$', '', regex=True)
        before = len(df)
        df = df.loc[visit.isin(T1_VALUES)].copy()
        print(f'{mod}: T1 visit filter {before} -> {len(df)} rows ({visit_col})')
    else:
        print(f'{mod}: no visit column; assuming supplied ses1 file contains T1 only')
    idcol = next((names[k] for k in ('id', 'subject_id', 'subject') if k in names), None)
    if idcol is None:
        raise ValueError(f'{mod}: missing participant ID column')
    roi_cols = []
    for i in range(1, N_ROI + 1):
        col = next((names[k] for k in (f'roi_{i}', f'roi_{i:03d}') if k in names), None)
        if col is None:
            raise ValueError(f'{mod}: missing ROI_{i}')
        roi_cols.append(col)
    df['__ID__'] = df[idcol].map(clean_id)
    df = df.dropna(subset=['__ID__']).copy()
    if df['__ID__'].duplicated().any():
        raise ValueError(f'{mod}: duplicate IDs after T1 filtering: {df.loc[df["__ID__"].duplicated(), "__ID__"].head().tolist()}')
    values = df[roi_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    good = np.isfinite(values).all(axis=1)
    print(f'{mod}: {len(df)} T1 IDs, {good.sum()} complete 360-ROI rows')
    out = pd.DataFrame(values[good], index=df.loc[good, '__ID__'].to_numpy(), columns=[f'ROI_{i}' for i in range(1, N_ROI + 1)])
    if 'age' in names:
        out['Age'] = pd.to_numeric(df.loc[good, names['age']], errors='coerce').to_numpy()
    return out


def format_roi_axis(ax):
    ticks = [0, 49, 99, 149, 199, 249, 299, 359]
    ax.set_xticks(ticks, [1, 50, 100, 150, 200, 250, 300, 360])
    ax.set_xlabel('ROIs')


def plot_heatmap(ranks, mod, ids):
    fig, ax = plt.subplots(figsize=(12, 4.4), constrained_layout=True)
    im = ax.imshow(ranks, cmap=CMAP, norm=Normalize(vmin=1, vmax=N_ROI), interpolation='nearest', origin='lower', aspect='auto')
    ax.set_title(f'{mod} | within-subject regional ranks')
    ax.set_ylabel('Subjects')
    format_roi_axis(ax)
    ax.set_yticks([0, len(ids) - 1], [1, len(ids)])
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012).set_label('Within-subject ROI rank (1–360)')
    fig.savefig(OUTPUT_DIR / f'{mod}_subject_ROI_ranks.png', dpi=DPI, bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / f'{mod}_subject_ROI_ranks.pdf', bbox_inches='tight')
    return fig


def pairwise_profile_correlations(ranks):
    """Pearson correlations of within-subject ROI ranks = Spearman across 360 ROIs."""
    z = ranks - ranks.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(z, axis=1)
    if np.any(norm == 0):
        raise ValueError('At least one participant has a constant ROI profile')
    z = z / norm[:, None]
    corr = np.clip(z @ z.T, -1.0, 1.0)
    i, j = np.triu_indices(len(ranks), k=1)
    return i, j, corr[i, j]


def draw_hist(ax, correlations, mod):
    ax.hist(correlations, bins=BINS, color='#b7a0d0', edgecolor='white', linewidth=0.3)
    mean_r = float(np.mean(correlations))
    ax.axvline(mean_r, color='black', linewidth=1.7)
    ax.text(0.98, 0.96, f'mean r={mean_r:.2f}', ha='right', va='top', transform=ax.transAxes, fontsize=10)
    ax.set_title(mod)
    ax.set_xlabel('Pairwise profile correlation (Spearman ρ)')
    ax.set_ylabel('Number of pairs')
    return mean_r


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = {mod: read_modality(mod) for mod in ('CR', 'GM', 'FC')}
    common = set.intersection(*(set(t.index) for t in tables.values()))
    if len(common) < 3:
        raise RuntimeError(f'Only {len(common)} complete T1 subjects common to CR, GM, FC')
    ids = sorted(common)
    if SORT_SUBJECTS == 'Age':
        if 'Age' not in tables['CR'].columns:
            raise ValueError('Age sorting requested but CR has no Age column')
        ids.sort(key=lambda sid: (pd.isna(tables['CR'].at[sid, 'Age']), tables['CR'].at[sid, 'Age'] if pd.notna(tables['CR'].at[sid, 'Age']) else np.inf, sid))
    print(f'Common T1 participants with complete CR, GM, FC: n={len(ids)}')
    pd.DataFrame({'ID': ids}).to_csv(OUTPUT_DIR / 'common_subject_order.csv', index=False)
    ranks_by_mod = {}
    stats_by_mod = {}
    pairwise_by_mod = {}
    summary = []
    for mod in ('CR', 'GM', 'FC'):
        x = tables[mod].loc[ids, [f'ROI_{i}' for i in range(1, N_ROI + 1)]].to_numpy(dtype=float)
        ranks = rankdata(x, axis=1, method='average')
        ranks_by_mod[mod] = ranks
        chi, p = friedmanchisquare(*[x[:, j] for j in range(N_ROI)])
        stats_by_mod[mod] = (chi, p)
        print(f'{mod}: Friedman χ²({N_ROI-1})={chi:,.2f}, p={p:.3g}')
        pd.DataFrame(ranks, index=ids, columns=[f'ROI_{i}' for i in range(1, N_ROI+1)]).to_csv(OUTPUT_DIR / f'{mod}_subject_ROI_ranks.csv', index_label='ID')
        fig = plot_heatmap(ranks, mod, ids)
        if not SHOW_PLOTS:
            plt.close(fig)
        i, j, r = pairwise_profile_correlations(ranks)
        pairwise_by_mod[mod] = r
        print(f'{mod}: {len(r):,} subject pairs; mean ρ={r.mean():.4f}; median ρ={np.median(r):.4f}')
        pd.DataFrame({'ID_1': np.asarray(ids)[i], 'ID_2': np.asarray(ids)[j], 'Spearman_rho': r}).to_csv(OUTPUT_DIR / f'{mod}_pairwise_profile_correlations.csv', index=False)
        summary.append({'Modality': mod, 'N_subjects': len(ids), 'N_pairs': len(r), 'Mean_Spearman_rho': r.mean(), 'Median_Spearman_rho': np.median(r), 'Friedman_chi2': chi, 'Friedman_p': p})
        fig, ax = plt.subplots(figsize=(6.2, 4.5), constrained_layout=True)
        draw_hist(ax, r, mod)
        fig.savefig(OUTPUT_DIR / f'{mod}_pairwise_profile_correlation_histogram.png', dpi=DPI, bbox_inches='tight')
        fig.savefig(OUTPUT_DIR / f'{mod}_pairwise_profile_correlation_histogram.pdf', bbox_inches='tight')
        if not SHOW_PLOTS:
            plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True, constrained_layout=True)
    for ax, mod in zip(axes, ('CR', 'GM', 'FC')):
        im = ax.imshow(ranks_by_mod[mod], cmap=CMAP, norm=Normalize(vmin=1, vmax=N_ROI), interpolation='nearest', origin='lower', aspect='auto')
        ax.set_ylabel(f'{mod}\nSubjects')
        ax.set_yticks([0, len(ids)-1], [1, len(ids)])
        ax.set_title(f'{mod} — Friedman χ²({N_ROI-1}) = {stats_by_mod[mod][0]:,.1f}')
    format_roi_axis(axes[-1])
    fig.colorbar(im, ax=axes, shrink=0.75, pad=0.015).set_label('Within-subject ROI rank (1–360)')
    fig.savefig(OUTPUT_DIR / 'ALL_3_subject_ROI_ranks.png', dpi=DPI, bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / 'ALL_3_subject_ROI_ranks.pdf', bbox_inches='tight')
    if not SHOW_PLOTS:
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    for ax, mod in zip(axes, ('CR', 'GM', 'FC')):
        draw_hist(ax, pairwise_by_mod[mod], mod)
    fig.savefig(OUTPUT_DIR / 'ALL_3_pairwise_profile_correlation_histograms.png', dpi=DPI, bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / 'ALL_3_pairwise_profile_correlation_histograms.pdf', bbox_inches='tight')
    if not SHOW_PLOTS:
        plt.close(fig)
    pd.DataFrame(summary).to_csv(OUTPUT_DIR / 'profile_correlation_summary.csv', index=False)
    if SHOW_PLOTS:
        plt.show()
    print('Saved to:', OUTPUT_DIR)


if __name__ == '__main__':
    main()
