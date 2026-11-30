# -*- coding: utf-8 -*-
"""Spearman ajustado SOLO por participante: CR, FC resting y FC breath-hold.

Requiere: pip install pandas numpy scipy openpyxl matplotlib

Cuatro comparaciones principales del manuscrito:
  1. CR (optimal delay por ROI) vs FC resting
  2. CR vs FC Active - Baseline (Delta_FC)
  3. FC Active (breath-hold) vs FC resting
  4. FC Baseline (breath-hold) vs FC resting

Una quinta comparación (resting vs Delta_FC) es opcional.

Se preserva la identidad de los sujetos y el orden ROI_1..ROI_360.
Spearman parcial/ajustado: rangos GLOBALES de los valores observados,
restando luego el rango medio de cada sujeto (efectos fijos por sujeto).
La correlacion de los rangos centrados se reporta como rho ajustado.
El valor p proviene de una regresion OLS de rangos centrados con errores
sandwich robustos agrupados por sujeto. NO se tratan los 431640 pares
como independientes. NO se ajusta por ROI, edad, sexo u otras covariables.

Advertencia: Es un Spearman basado en rangos globales con efectos fijos,
NO la mediana de las 1199 correlaciones individuales de Spearman.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# ===== CONFIGURACION: EDITAR SOLO ESTA SECCION =====
DATA_DIR = Path(r'C:\REEMPLAZAR\CARPETA_DE_DATOS')
OUT_DIR = DATA_DIR / 'Resultados_Spearman_CR_FC'
CR_FILE = DATA_DIR / 'CR_HCP360_ses1(3).xlsx'
REST_FILE = DATA_DIR / 'FC_rest_HCP360_ses1(2).xlsx'
BH_FILE = DATA_DIR / 'FC_Active_minus_Baseline_HCP360_ses1(1).xlsx'
# Incluir GM solo para reproducir la muestra de 1199 usada previamente.
GM_FILE = DATA_DIR / 'GM_HCP360_ses1(2).xlsx'
REQUIRE_GM_COMMON_SAMPLE = True
INCLUDE_REST_VS_DELTA = False
N_ROIS = 360


def read_matrix(filename, sheet):
    if not filename.exists():
        raise FileNotFoundError(f'No encuentro {filename}')
    df = pd.read_excel(filename, sheet_name=sheet, engine='openpyxl')
    df.columns = [str(c).strip() for c in df.columns]
    id_col = next((c for c in ['ID', 'subject_id', 'Subject_ID', 'id'] if c in df.columns), None)
    if id_col is None:
        raise ValueError(f'Falta columna de identificador en {filename.name}, hoja {sheet}')
    roi_cols = {}
    for c in df.columns:
        m = re.fullmatch(r'ROI_0*(\d+)', c, flags=re.I)
        if m:
            number = int(m.group(1))
            if number in roi_cols:
                raise ValueError(f'ROI duplicada: {number} ({filename.name})')
            roi_cols[number] = c
    expected = set(range(1, N_ROIS+1))
    if set(roi_cols) != expected:
        raise ValueError(f'{filename.name}/{sheet}: ROIs faltantes {sorted(expected-set(roi_cols))[:15]}')
    ids = df[id_col].astype('string').str.strip()
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f'{filename.name}/{sheet}: ID vacio o duplicado')
    mat = df[[roi_cols[i] for i in range(1,N_ROIS+1)]].apply(pd.to_numeric, errors='coerce')
    mat.columns = [f'ROI_{i}' for i in range(1,N_ROIS+1)]
    mat.index = pd.Index(ids.astype(str), name='Subject_ID')
    print(f'Leido: {filename.name} | hoja {sheet} | sujetos {len(mat)}')
    return mat


def spearman_adjusted_for_participant(x, y):
    """Retorna rho de rangos globales centrados por sujeto y p agrupado."""
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError('Las matrices deben tener la misma forma N sujetos x 360 ROIs')
    n, nroi = x.shape
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Quedan valores no finitos')

    # Rango sobre TODAS las observaciones, incluyendo ties (average ranks).
    rx = stats.rankdata(x.ravel(), method='average').reshape(n, nroi)
    ry = stats.rankdata(y.ravel(), method='average').reshape(n, nroi)
    # El unico ajuste es retirar un intercepto por participante.
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    xx = np.einsum('ij,ij->', rx, rx)
    yy = np.einsum('ij,ij->', ry, ry)
    xy = np.einsum('ij,ij->', rx, ry)
    if xx <= 0 or yy <= 0:
        raise ValueError('Una variable no tiene variacion dentro de sujetos')
    rho = float(xy / np.sqrt(xx * yy))

    # OLS sobre rangos centrados; sandwich de cluster (participante).
    beta = xy / xx
    residual = ry - beta * rx
    cluster_scores = np.sum(rx * residual, axis=1)
    se = np.sqrt((n/(n-1)) * np.sum(cluster_scores**2) / (xx**2))
    tval = float(beta/se) if se > 0 else np.nan
    p = float(2*stats.t.sf(abs(tval), df=n-1)) if se > 0 else np.nan
    return {'Spearman_rho_adjusted':rho, 'p_cluster_participant':p,
            'beta_on_centered_ranks':float(beta), 'cluster_SE':float(se),
            't_cluster':tval, 'Subjects':n, 'ROIs':nroi, 'N_pairs':n*nroi}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mats = {
        'CR': read_matrix(CR_FILE, 'delays'),
        'Rest': read_matrix(REST_FILE, 0),
        'Delta': read_matrix(BH_FILE, 'Delta_FC'),
        'Active': read_matrix(BH_FILE, 'FC_Active'),
        'Baseline': read_matrix(BH_FILE, 'FC_Baseline'),
    }
    if REQUIRE_GM_COMMON_SAMPLE:
        mats['GM'] = read_matrix(GM_FILE, 0)

    common_ids = sorted(set.intersection(*(set(df.index) for df in mats.values())))
    if not common_ids:
        raise RuntimeError('No hay IDs comunes; revisar formato de identificadores')
    valid = np.ones(len(common_ids), dtype=bool)
    for df in mats.values():
        valid &= np.isfinite(df.loc[common_ids].to_numpy(dtype=float)).all(axis=1)
    ids = list(np.asarray(common_ids)[valid])
    if not ids:
        raise RuntimeError('No hay sujetos completos en todas las modalidades')
    print(f'\nMuestra comun completa: {len(ids)} participantes x {N_ROIS} ROIs = {len(ids)*N_ROIS:,} pares')
    pd.DataFrame({'Subject_ID':ids}).to_csv(OUT_DIR/'subject_ids.csv', index=False)
    arrays = {name:df.loc[ids].to_numpy(dtype=np.float64) for name,df in mats.items()}
    tests = [
        ('CR vs FC resting', 'CR', 'Rest'),
        ('CR vs FC Active - Baseline', 'CR', 'Delta'),
        ('FC Active vs FC resting', 'Active', 'Rest'),
        ('FC Baseline vs FC resting', 'Baseline', 'Rest'),
    ]
    if INCLUDE_REST_VS_DELTA:
        tests.append(('FC resting vs Active - Baseline', 'Rest', 'Delta'))

    rows = []
    for label, a, b in tests:
        print('Calculando:', label, flush=True)
        result = spearman_adjusted_for_participant(arrays[a],arrays[b])
        rows.append({'Comparison':label, **result})
    results = pd.DataFrame(rows)
    print('\nRESULTADOS\n', results.to_string(index=False, float_format=lambda z:f'{z:.8g}'))
    results.to_csv(OUT_DIR/'spearman_participant_adjusted.csv', index=False)

    fig, ax = plt.subplots(figsize=(8.8,3.1 if len(tests)==4 else 3.7))
    vals = results['Spearman_rho_adjusted'].to_numpy()
    yy = np.arange(len(vals))
    ax.barh(yy,vals,height=0.53)
    ax.set_yticks(yy,results['Comparison'])
    ax.invert_yaxis()
    ax.axvline(0, color='black', linewidth=0.9)
    ax.set_xlim(min(-0.08,vals.min()*1.25),max(0.48,vals.max()*1.25))
    ax.set_xlabel('Spearman rho (adjusted for participant)')
    ax.spines[['top','right']].set_visible(False)
    for i,v in enumerate(vals):
        ax.text(v + (-0.008 if v<0 else 0.008),i,f'{v:+.3f}',va='center',
                ha='right' if v<0 else 'left',fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR/'spearman_participant_adjusted.png',dpi=300,bbox_inches='tight')
    fig.savefig(OUT_DIR/'spearman_participant_adjusted.pdf',bbox_inches='tight')
    plt.show()
    print('\nArchivos guardados en:', OUT_DIR)

if __name__=='__main__':
    main()
