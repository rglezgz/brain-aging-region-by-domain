"""Subject-by-ROI within-subject rank heatmaps for CR, GM, FC.
Dependencies: pip install numpy pandas scipy matplotlib openpyxl
Run in Spyder or: python plot_subject_roi_ranks_CR_GM_FC.py
Edit INPUT_DIR / file paths below. Uses the same input sheet names as
BrainAging_magnitud_spatial_pattern_EXPORT_LMM.py.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import rankdata, friedmanchisquare
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# -------------------- CONFIGURATION --------------------
INPUT_DIR = Path(r'C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen')
FILES = {
    'CR': INPUT_DIR / 'CR_HCP360_ses1.xlsx',
    'GM': INPUT_DIR / 'GM_HCP360_ses1.xlsx',
    'FC': INPUT_DIR / 'FC_rest_HCP360_ses1.xlsx',
}
SHEETS = {'CR': 'delays', 'GM': 'Atrophy_with_demo_fixed', 'FC': 'Sheet1'}
OUTPUT_DIR = Path(r'C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Results\long_age-sensitive regions\subject_roi_rank_heatmaps')
N_ROI = 360
CMAP = 'magma'  # change to 'inferno' or 'plasma' if desired
SORT_SUBJECTS = 'ID'  # 'ID' or 'Age'; consistent ordering across all 3 panels
SHOW_PLOTS = True
DPI = 300
# -------------------------------------------------------

def clean_id(v):
    if pd.isna(v):
        return None
    s = str(v).strip()
    if not s:
        return None
    return re.sub(r'\.0$', '', s)

def read_modality(mod):
    path = FILES[mod]
    if not path.exists():
        raise FileNotFoundError(f'{mod}: file not found: {path}')
    df = pd.read_excel(path, sheet_name=SHEETS[mod], engine='openpyxl')
    names = {str(c).strip().lower(): c for c in df.columns}
    idcol = next((names[k] for k in ('id', 'subject_id', 'subject') if k in names), None)
    if idcol is None:
        raise ValueError(f'{mod}: missing ID/subject_id/subject column')
    roi_cols = []
    for i in range(1, N_ROI + 1):
        col = next((names[k] for k in (f'roi_{i}', f'roi_{i:03d}') if k in names), None)
        if col is None:
            raise ValueError(f'{mod}: missing ROI_{i}')
        roi_cols.append(col)
    df['__ID__'] = df[idcol].map(clean_id)
    df = df.dropna(subset=['__ID__'])
    if df['__ID__'].duplicated().any():
        raise ValueError(f'{mod}: duplicate participant IDs: {df.loc[df["__ID__"].duplicated(), "__ID__"].head().tolist()}')
    vals = df[roi_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    good = np.isfinite(vals).all(axis=1)
    print(f'{mod}: {len(df)} IDs, {int(good.sum())} complete 360-ROI rows')
    selected = df.loc[good, ['__ID__']].copy()
    selected.index = selected['__ID__']
    age_col = names.get('age')
    if age_col is not None:
        selected['Age'] = pd.to_numeric(df.loc[good, age_col], errors='coerce').to_numpy()
    for i in range(N_ROI):
        selected[f'ROI_{i+1}'] = vals[good, i]
    return selected

def plot_heatmap(ranks, title, path_base, ids, stats):
    fig, ax = plt.subplots(figsize=(12, 4.4), constrained_layout=True)
    im = ax.imshow(ranks, cmap=CMAP, norm=Normalize(vmin=1, vmax=N_ROI),
                   interpolation='nearest', origin='lower', aspect='auto')
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('ROIs', fontsize=12)
    ax.set_ylabel('Subjects', fontsize=12)
    ax.set_xticks([0, 49, 99, 149, 199, 249, 299, 359])
    ax.set_xticklabels([1, 50, 100, 150, 200, 250, 300, 360])
    ax.set_yticks([0, len(ids)-1]); ax.set_yticklabels([1, len(ids)])
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    cb.set_label('Within-subject ROI rank (1–360)')
    fig.savefig(str(path_base) + '.png', dpi=DPI, bbox_inches='tight')
    fig.savefig(str(path_base) + '.pdf', bbox_inches='tight')
    return fig

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = {mod: read_modality(mod) for mod in FILES}
    common = set.intersection(*(set(t.index) for t in tables.values()))
    if not common:
        raise RuntimeError('No common participant IDs among the three modalities.')
    ids = sorted(common)
    if SORT_SUBJECTS == 'Age':
        if 'Age' not in tables['CR'].columns:
            raise ValueError('Age sorting requested but CR has no Age column.')
        ids.sort(key=lambda sid: (pd.isna(tables['CR'].at[sid, 'Age']),
                                  tables['CR'].at[sid, 'Age'] if pd.notna(tables['CR'].at[sid, 'Age']) else 999,
                                  sid))
    print(f'Common complete subjects across CR, GM, FC: n={len(ids)}')
    pd.DataFrame({'ID': ids}).to_csv(OUTPUT_DIR / 'common_subject_order.csv', index=False)
    ranks_by_mod = {}
    stats_by_mod = {}
    for mod, df in tables.items():
        x = df.loc[ids, [f'ROI_{i}' for i in range(1, N_ROI+1)]].to_numpy(dtype=float)
        # Rank across 360 ROIs WITHIN each subject, using average rank for ties.
        ranks = rankdata(x, axis=1, method='average')
        ranks_by_mod[mod] = ranks
        # Friedman treats subjects as repeated blocks and ROIs as conditions.
        chi, p = friedmanchisquare(*[x[:, j] for j in range(N_ROI)])
        stats_by_mod[mod] = (chi, p)
        print(f'{mod}: Friedman chi2({N_ROI-1})={chi:,.2f}; p={p:.3g}')
        fig = plot_heatmap(ranks, f'{mod} | within-subject regional ranks',
                           OUTPUT_DIR / f'{mod}_subject_ROI_ranks', ids, (chi,p))
        if not SHOW_PLOTS:
            plt.close(fig)
        # Store rank matrices for exact reproducibility
        pd.DataFrame(ranks, index=ids,
                     columns=[f'ROI_{i}' for i in range(1, N_ROI+1)]).to_csv(
                         OUTPUT_DIR / f'{mod}_subject_ROI_ranks.csv', index_label='ID')
    # Combined figure: identical scales and subject/ROI ordering.
    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True, constrained_layout=True)
    for ax, mod in zip(axes, ('CR','GM','FC')):
        im = ax.imshow(ranks_by_mod[mod], cmap=CMAP,
                       norm=Normalize(vmin=1, vmax=N_ROI),
                       interpolation='nearest', origin='lower', aspect='auto')
        ax.set_ylabel(f'{mod}\nSubjects', fontsize=11)
        ax.set_yticks([0, len(ids)-1]); ax.set_yticklabels([1, len(ids)])
        ax.set_title(f'{mod} — Friedman χ²({N_ROI-1}) = {stats_by_mod[mod][0]:,.1f}', fontsize=12)
    axes[-1].set_xlabel('ROIs', fontsize=12)
    axes[-1].set_xticks([0, 49, 99, 149, 199, 249, 299, 359])
    axes[-1].set_xticklabels([1, 50, 100, 150, 200, 250, 300, 360])
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.015)
    cb.set_label('Within-subject ROI rank (1–360)')
    fig.savefig(OUTPUT_DIR / 'ALL_3_subject_ROI_ranks.png', dpi=DPI, bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / 'ALL_3_subject_ROI_ranks.pdf', bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close('all')
    print('Saved to:', OUTPUT_DIR)

if __name__ == '__main__':
    main()
