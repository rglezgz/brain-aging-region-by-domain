# -*- coding: utf-8 -*-
"""Replot all three age-varying figures from saved Excel, with identical Y axes.
No statistical model is rerun. Run in Spyder; adjust EXCEL and OUTPUT_DIR if needed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXCEL = Path(r'C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Results\long_age-sensitive regions\age_varying_all_predictors_bw15.xlsx')
OUTPUT_DIR = EXCEL.parent
Y_LIMITS = (-0.095, 0.160)
Y_TICKS = [-0.05, 0.00, 0.05, 0.10, 0.15]
FIGSIZE = (7.2, 5.2)
PALETTE = {'ATROPHY':'#1f77b4', 'HRF':'#d62728', 'FC':'#2ca02c'}
LABELS = {'HRF':'Cerebrovascular', 'ATROPHY':'GM atrophy', 'FC':'Functional connectivity'}
MODS = ['HRF', 'ATROPHY', 'FC']

plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['font.family'] = 'DejaVu Sans'

def main():
    if not EXCEL.is_file():
        raise FileNotFoundError(f'Excel not found: {EXCEL}')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.read_excel(EXCEL)
    low = 'CI95_low_conventional' if 'CI95_low_conventional' in results else 'CI95_low'
    high = 'CI95_high_conventional' if 'CI95_high_conventional' in results else 'CI95_high'
    required = {'Predictor','Outcome','Age','Beta',low,high}
    if not required.issubset(results.columns):
        raise ValueError(f'Missing columns: {required - set(results.columns)}')

    for predictor in MODS:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for outcome in MODS:
            d = results.loc[(results.Predictor == predictor) & (results.Outcome == outcome)].sort_values('Age')
            d = d.loc[np.isfinite(d[['Beta', low, high]].to_numpy(dtype=float)).all(axis=1)]
            if d.empty:
                continue
            x = d.Age.to_numpy(dtype=float)
            ax.plot(x, d.Beta.to_numpy(dtype=float), color=PALETTE[outcome], lw=3, label=LABELS[outcome])
            ax.fill_between(x, d[low].to_numpy(dtype=float), d[high].to_numpy(dtype=float),
                            color=PALETTE[outcome], alpha=0.10, linewidth=0)
        ax.axhline(0, color='#555555', ls='--', lw=1.2)
        ax.set_ylim(*Y_LIMITS)
        ax.set_yticks(Y_TICKS)
        ax.set_xlabel('Age (years)', fontsize=13)
        ax.set_ylabel('Effect on annualized longitudinal change, β(Age)', fontsize=12)
        ax.legend(loc='upper center', frameon=False, ncol=3)
        ax.spines[['top','right']].set_visible(False)
        ax.text(0.01, 0.02, 'Gaussian bandwidth = 15 years; shaded bands = conventional WLS 95% CI',
                transform=ax.transAxes, ha='left', va='bottom', fontsize=9)
        fig.tight_layout()
        stem = OUTPUT_DIR / f'age_varying_rank_{predictor}_bw15_same_y_scale'
        for ext in ('png','pdf','svg'):
            fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print('Saved:', stem)
    print('Done: no models were refitted.')

if __name__ == '__main__':
    main()
