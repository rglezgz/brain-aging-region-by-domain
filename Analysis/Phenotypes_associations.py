#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HCP360: five BAS1 phenotypes, linear univariate OLS Age x Phenotype per modality.

Run from Spyder (F5) or command line. Edit only PHENOTYPE_DIR, NEUROIMAGE_DIR and OUTPUT_DIR.
Install: pip install numpy pandas scipy scikit-learn openpyxl matplotlib nibabel pyvista

Model for EACH phenotype, modality and ROI (independent fits):
    Brain_z ~ Age10 * Phenotype_z + Sex
Only identical subjects with all three modalities are retained for selection,
but regressions are independent per modality (no triple interaction).
CR is multiplied by -1 before z-scoring. BH FDR over 360 ROIs per map.
Five source-derived phenotypes: BMI, backward digit span, bilateral grip,
pulse pressure, and relative exercise heart-rate response ((HR final - HR initial) / HR initial).
Two outer lateral hemisphere views per panel, with preserved aspect ratio.
Visual scale -0.1 to +0.1 across 15 maps. Only nonsignificant anatomical gray adjustable.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import re
import warnings
import shutil
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec

# ======================= SETTINGS: ONLY THREE FOLDERS ========================
# 1) Folder containing the four original source CSV files needed.
PHENOTYPE_DIR = Path(r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_phenotipica")

# 2) Folder containing GM, CR, FC Excel files and HCP ROI coordinates.
NEUROIMAGE_DIR = Path(r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Data_neuroimagen")

# 3) Folder where ALL results will be saved.
OUTPUT_DIR = Path(r"C:\Users\rglez\Documents\Ra\Papers\Fondecyt_Enzo\Nature Aging\Results\Phenotype_Results")

# HCP-MMP1.0 inflated 32k surface meshes and parcel labels are downloaded
# AUTOMATICALLY on first execution and cached under OUTPUT_DIR / 'HCP_MMP1_fsLR32k'.
# You do not need to download or locate the anatomical surfaces yourself.
ATLAS_DIR = OUTPUT_DIR / 'HCP_MMP1_fsLR32k'
DOWNLOAD_MISSING_ATLAS = True

# Filenames: the script also finds numbered copies such as '(3)' or '(4)'.
BRAIN_PATTERNS = {
    'GM': ['GM_HCP360_ses1*.xlsx'],
    'CR': ['CR_HCP360_ses1*.xlsx'],
    'FC': ['FC_rest_HCP360_ses1*.xlsx'],
}
COORDS_PATTERNS = ['hcp_roi_coordinates*.xlsx']
# Four BAS1 source CSVs for five selected phenotypes.
RAW_PHENO_PATTERNS = {
    'vitals': ['Vitals*.csv'],
    'grip': ['Fuerza muscular*.csv'],
    'bike': ['Bike_test*.csv'],
    'digit': ['Digital span*.csv'],
}
SHEETS = {'GM': 'Atrophy_with_demo_fixed', 'CR': 'delays', 'FC': 'Sheet1'}

# Phenotypes calculated directly from original BAS1 source columns.
# Outliers are audited rather than automatically winsorized.

def pick_file(folder, patterns, description):
    """Locate one file; choose unnumbered original over numbered copies."""
    if not folder.is_dir():
        raise FileNotFoundError(f'{description}: folder does not exist: {folder}')
    candidates = sorted({p for pattern in patterns for p in folder.glob(pattern)
                         if p.is_file() and not p.name.startswith('~$')})
    if not candidates:
        raise FileNotFoundError(f'{description}: no file matching {patterns} in {folder}')
    if len(candidates) > 1:
        originals = [p for p in candidates if not re.search(r'\(\d+\)\.', p.name)]
        if len(originals) == 1:
            chosen = originals[0]
        else:
            # Prefer highest numbered duplicate if there is no unique unnumbered file.
            # These are copies of the same survey export, never combine their rows.
            def copy_number(path):
                m = re.search(r'\((\d+)\)\.', path.name)
                return int(m.group(1)) if m else 0
            chosen = max(candidates, key=lambda path: (copy_number(path), path.name))
            print('WARNING: multiple candidates; selected:', chosen.name, flush=True)
    else:
        chosen = candidates[0]
    print(f'INPUT {description}: {chosen}', flush=True)
    return chosen

# ============================================================================
MODALITIES = ['GM','CR','FC']  # GM reference
PHENOTYPES = [
    ('Weight Status', 'BMI'),
    ('Working memory', 'DigitSpan_Backward_TotalCorrect'),
    ('Muscular Strength', 'Grip_Strength'),
    ('Pulse pressure', 'Pulse_Pressure'),
    ('Chronotropic Response', 'Relative_HR_Response'),
]
PHENOTYPE_DISPLAY = {
    'Weight Status': 'Weight\nStatus',
    'Working memory': 'Working\nmemory',
    'Muscular Strength': 'Muscular\nStrength',
    'Pulse pressure': 'Pulse\npressure',
    'Chronotropic Response': 'Chronotropic\nResponse',
}

ROI = [f'ROI_{i}' for i in range(1,361)]
ALPHA = .05
MIN_SUBJECTS = 30
SAVE_EVERY_PHENOTYPE = True
# Keep all valid chronotropic responses (including negative changes); audit them.
FIXED_COLOR_LIMIT = 0.1
COLOR_PERCENTILE = 99
CMAP = 'PuOr_r'             # purple negative, orange positive
# COLOR OF THE NON-SIGNIFICANT ANATOMICAL BRAIN SURFACE ONLY (RGB gray).
# 178 = original gray; 225 = light gray; 245 = almost white; 255 = pure white.
# Colored significant parcels and the legend keep the ORIGINAL PuOr_r colors.
BRAIN_SURFACE_GRAY = 205 # 178, Original, 225 Gris claro, 245 Casi blanco, 255 Blanco
RENDER_SIZE = (620,480)  # pixels for each lateral hemisphere
FIGSIZE = (18.6,13.0)
FIG_DPI = 300
DOWNLOAD_MISSING_ATLAS = True
# =================================================================
ATLAS_URLS = {
 'L_mesh':('L.inflated.32k_fs_LR.surf.gii','https://raw.githubusercontent.com/DiedrichsenLab/fs_LR_32/master/fs_LR.32k.L.inflated.surf.gii'),
 'R_mesh':('R.inflated.32k_fs_LR.surf.gii','https://raw.githubusercontent.com/DiedrichsenLab/fs_LR_32/master/fs_LR.32k.R.inflated.surf.gii'),
 'L_labels':('L.HCP-MMP1.32k_fs_LR.label.gii','https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/master/Atlases_and_parcellations/2016_Glasser_Nature_HumanConnectomeParcellation/Glasser_2016.32k.L.label.gii'),
 'R_labels':('R.HCP-MMP1.32k_fs_LR.label.gii','https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/master/Atlases_and_parcellations/2016_Glasser_2016.32k.R.label.gii')
}
# Correct upstream file URL (explicit and versioned)
ATLAS_URLS['R_labels'] = ('R.HCP-MMP1.32k_fs_LR.label.gii','https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/master/Atlases_and_parcellations/2016_Glasser_Nature_HumanConnectomeParcellation/Glasser_2016.32k.R.label.gii')


def norm_id(x):
    if pd.isna(x): return ''
    x=str(x).strip()
    x=re.sub(r'^(?:sub-)+', '', x, flags=re.IGNORECASE)
    return re.sub(r'\.0$', '', x)

def read_brain(path,sheet):
    from openpyxl import load_workbook
    wb=load_workbook(path,read_only=True,data_only=True)
    if sheet not in wb.sheetnames:
        raise ValueError(f'{path.name}: sheet {sheet!r} missing; available {wb.sheetnames}')
    ws=wb[sheet]; it=ws.iter_rows(values_only=True)
    header=[str(v).strip() if v is not None else '' for v in next(it)]
    col={v.lower():i for i,v in enumerate(header)}
    idix=next((col[x] for x in ['id','subject_id','subject'] if x in col),None)
    if idix is None: raise ValueError(f'{path.name}: missing ID')
    indices=[]
    for roi in ROI:
        k=int(roi.split('_')[1]); ix=next((col[t] for t in [f'roi_{k}',f'roi_{k:03d}'] if t in col),None)
        if ix is None:raise ValueError(f'{path.name}: {roi} missing')
        indices.append(ix)
    ageix=col.get('age'); sexix=col.get('sex')
    result={}; omitted=0
    for row in it:
        sid=norm_id(row[idix]) if len(row)>idix else ''
        if not sid:continue
        if sid in result:raise ValueError(f'Duplicate ID {sid} in {path.name}')
        try:
            val=np.asarray([float(row[j]) for j in indices],dtype=float)
            if not np.isfinite(val).all():raise ValueError('nonfinite')
        except (ValueError,TypeError,IndexError):
            omitted+=1;continue
        try: age=float(row[ageix]) if ageix is not None else np.nan
        except (ValueError,TypeError):age=np.nan
        sex=str(row[sexix]).strip().lower() if sexix is not None else ''
        result[sid]=(val,age,sex)
    wb.close()
    print(path.name,':',len(result),'complete 360-ROI subjects; excluded incomplete',omitted,flush=True)
    return result

def sex_code(s):
    if s in ('m','male','man','1','hombre'):return 1
    if s in ('f','female','woman','0','mujer'):return 0
    return np.nan

def raw_table(kind):
    """Read original export without allowing pandas to silently shift columns.

    LORIS CSVs may contain an extra trailing delimiter, causing pandas to
    interpret the first two columns as a MultiIndex unless index_col=False.
    We select BAS1 columns explicitly and discard that extra trailing field.
    """
    path = pick_file(PHENOTYPE_DIR, RAW_PHENO_PATTERNS[kind], kind+' BAS1 CSV')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Length of header or names does not match')
        df = pd.read_csv(path, index_col=False, low_memory=False)
    col_id = 'PSCID: Project Candidate Identifier'
    if col_id not in df.columns:
        raise ValueError(f'{path.name}: no PSCID identifier')
    ids = df[col_id].map(norm_id)
    if ids.eq('').any() or ids.duplicated().any():
        raise ValueError(f'{path.name}: missing or duplicated PSCID')
    df.index = ids
    return df


def bas1(df, prefix):
    """Select precisely one column by original LORIS variable code and BAS1."""
    choices = [c for c in df.columns if str(c).startswith(prefix+':')
               and re.search(r':\s*BAS1\s*$', str(c))]
    if len(choices)!=1:
        raise ValueError(f'Expected one BAS1 column for {prefix}; found: {choices}')
    return pd.to_numeric(df[choices[0]], errors='coerce')


def valid_range(x, low=None, high=None, strict_low=False):
    v = pd.to_numeric(x, errors='coerce').replace([np.inf,-np.inf],np.nan)
    if low is not None:
        v = v.where(v>low if strict_low else v>=low)
    if high is not None:
        v = v.where(v<=high)
    return v


def phenotypes():
    """Six phenotypes from original BAS1 CSVs; no PCA or BDI required."""
    vital = raw_table('vitals')
    grip = raw_table('grip')
    bike = raw_table('bike')
    digit = raw_table('digit')
    d = pd.DataFrame(index=vital.index)
    d['BMI'] = valid_range(bas1(vital, 'ht_wt_vitals_vit_05'), 10, 80)
    d['SBP'] = valid_range(bas1(vital, 'ht_wt_vitals_vit_06'), 50, 260)
    d['DBP'] = valid_range(bas1(vital, 'ht_wt_vitals_vit_07'), 30, 180)
    pp = d['SBP'] - d['DBP']
    d['Pulse_Pressure'] = pp.where((pp > 0) & (pp <= 180))
    d['HR_initial'] = valid_range(bas1(bike, 'bike_test_bike_05'), 35, 230)
    d['HR_final'] = valid_range(bas1(bike, 'bike_test_bike_06'), 35, 230)
    # Relative chronotropic response: dimensionless proportion, NOT multiplied by 100.
    # HR_initial is strictly positive after physiological range validation.
    d['Relative_HR_Response'] = (d['HR_final'] - d['HR_initial']) / d['HR_initial']
    d['Grip_Left_kg'] = valid_range(bas1(grip, 'grip_strength_v2_grp_02'), 0, 120, strict_low=True)
    d['Grip_Right_kg'] = valid_range(bas1(grip, 'grip_strength_v2_grp_03'), 0, 120, strict_low=True)
    both = d[['Grip_Left_kg', 'Grip_Right_kg']]
    d['Grip_Strength'] = both.mean(axis=1).where(both.notna().all(axis=1))
    d['DigitSpan_Backward_TotalCorrect'] = valid_range(bas1(digit, 'digit_span_dspan_04'), 0, 30)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    d.reset_index(names='ID').to_csv(OUTPUT_DIR / 'BAS1_phenotypes_raw_components.csv', index=False)
    return d



def audit_outliers(d, ages, ids):
    """Descriptive QC of all selected phenotypes; no silent global filtering."""
    rows = []
    for label, feature in PHENOTYPES:
        x = d[feature].dropna()
        if len(x) < 10:
            continue
        q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
        rows.append({'phenotype': label, 'N': len(x), 'min': x.min(),
                     'median': x.median(), 'max': x.max(),
                     'lower_3IQR': q1-3*iqr, 'upper_3IQR': q3+3*iqr,
                     'outliers_3IQR': int(((x<q1-3*iqr)|(x>q3+3*iqr)).sum())})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR/'Phenotype_QC_distribution_summary.csv', index=False)


def matched_data():
    brains={m:read_brain(pick_file(NEUROIMAGE_DIR, BRAIN_PATTERNS[m], m+' MRI'),SHEETS[m]) for m in MODALITIES}
    commons=sorted(set.intersection(*(set(b) for b in brains.values())))
    all_ids=[];ages=[];sexes=[];raw=[]
    for sid in commons:
        records=[brains[m][sid] for m in MODALITIES]
        demographic=[(a,s) for _,a,s in records if np.isfinite(a) and np.isfinite(sex_code(s))]
        if len(demographic)==0:continue
        # age/sex from available sources must not conflict
        if any(abs(a-demographic[0][0])>1e-8 or sex_code(s)!=sex_code(demographic[0][1]) for a,s in demographic):
            raise ValueError('Age/Sex discrepancy for ID '+sid)
        a,s=demographic[0]
        all_ids.append(sid);ages.append(a);sexes.append(int(sex_code(s)))
        raw.append(np.stack([r[0] for r in records]))
    data=np.asarray(raw,dtype=float)
    # Alignment: exactly CR_aligned = -CR_raw BEFORE standardization
    data[:,MODALITIES.index('CR'),:]*=-1
    z=(data-data.mean(axis=0,keepdims=True))/data.std(axis=0,keepdims=True)
    if not np.isfinite(z).all():raise ValueError('Nonfinite z or zero-variance ROI')
    ph=phenotypes().reindex(all_ids)
    audit_outliers(ph,np.asarray(ages,dtype=float),np.asarray(all_ids))
    ph.reset_index(names="ID").to_csv(OUTPUT_DIR/"Phenotypes_matched_three_modalities.csv",index=False)
    return np.asarray(all_ids),np.asarray(ages,dtype=float),np.asarray(sexes),z,ph

# ==================== VECTORIZED LINEAR UNIVARIATE OLS ====================
def fit_ols_one_phenotype(age10, phenotype_z, sex, outcomes):
    """Independent OLS for each modality, all 360 ROIs simultaneously.

    Design: intercept, age10, phenotype_z, age10:phenotype_z, sex.
    Uses the Student-t reference distribution (df=n-5), not asymptotic z.
    Returns [3,360] beta / se / p for the interaction term.
    """
    X = np.column_stack([np.ones(len(age10)), age10, phenotype_z,
                         age10*phenotype_z, sex])
    n, p = X.shape
    if n <= p or np.linalg.matrix_rank(X) < p:
        raise ValueError('Rank-deficient regression design')
    inv_xtx = np.linalg.inv(X.T @ X)
    # [n, 3, 360] -> [n, 1080]; every modality is independently regressed.
    Y2 = np.asarray(outcomes).reshape(n, -1)
    coef = inv_xtx @ (X.T @ Y2)
    rss = np.sum((Y2 - X @ coef)**2, axis=0)
    variance = rss / (n-p)
    se = np.sqrt(variance * inv_xtx[3, 3])
    beta = coef[3]
    pval = 2 * student_t.sf(np.abs(beta / se), df=n-p)
    return beta.reshape(3,360), se.reshape(3,360), pval.reshape(3,360)


def run_models():
    ids, ages, sexes, Y, ph = matched_data()
    print('COMMON COMPLETE GM+CR+FC:', len(ids), 'subjects', flush=True)
    pd.DataFrame({'ID': ids, 'Age': ages, 'Sex': sexes}).to_csv(
        OUTPUT_DIR/'subjects_common_3.csv',index=False)
    rows=[]; samples=[]
    for label, feature in PHENOTYPES:
        v=ph[feature].to_numpy(float)
        valid=np.isfinite(v) & np.isfinite(ages) & np.isfinite(sexes)
        n=int(valid.sum())
        samples.append({'phenotype': label, 'N': n, 'N_common_3': len(ids)})
        print('PHENOTYPE', label, 'N', n,flush=True)
        if n < MIN_SUBJECTS:
            continue
        vv=v[valid]
        if vv.std(ddof=0)<=0: raise ValueError('Zero variance '+label)
        vv=(vv-vv.mean())/vv.std(ddof=0)
        aa=(ages[valid]-ages[valid].mean())/10.0
        beta, se, pv=fit_ols_one_phenotype(aa, vv, sexes[valid].astype(float), Y[valid])
        for mi, mod in enumerate(MODALITIES):
            q = multipletests(pv[mi], method='fdr_bh')[1]
            for ri, roi in enumerate(ROI):
                rows.append({'phenotype':label, 'ROI':roi, 'modality':mod,
                             'N':n, 'beta_age10_pheno_z':beta[mi,ri],
                             'se':se[mi,ri], 'p_simple':pv[mi,ri],
                             'q_simple':q[ri], 'sig_fdr':bool(q[ri]<ALPHA),
                             'model':'OLS: Brain_z ~ Age10*Phenotype_z + Sex'})
        pd.DataFrame(rows).to_csv(OUTPUT_DIR/'ROI_effects_unadjusted.csv',index=False)
    df=pd.DataFrame(rows)
    if df.empty: raise RuntimeError('No model results')
    df.to_csv(OUTPUT_DIR/'ROI_effects_OLS_FDR.csv',index=False)
    pd.DataFrame(samples).to_csv(OUTPUT_DIR/'Phenotype_sample_sizes.csv',index=False)
    (df.groupby(['phenotype','modality'],as_index=False)
       .agg(N=('N','first'), tested=('ROI','nunique'), significant=('sig_fdr','sum'))
       .to_csv(OUTPUT_DIR/'ROI_FDR_summary.csv', index=False))
    return df


# ====================== ANATOMY / RENDER ==========================
def normal_name(s):
    x=str(s).strip().replace(' ','').casefold()
    return re.sub(r'(?i)(?:_roi|\.label)$','',x)

def prepare_atlas():
    import nibabel as nib
    ATLAS_DIR.mkdir(parents=True,exist_ok=True)
    paths={}
    for key,(name,url) in ATLAS_URLS.items():
        p=ATLAS_DIR/name
        if not p.exists() or p.stat().st_size<10000:
            if not DOWNLOAD_MISSING_ATLAS:raise FileNotFoundError(p)
            print('Downloading atlas',name,flush=True)
            tmp=p.with_name(p.name+'.part')
            try:
                request=Request(url,headers={'User-Agent':'Mozilla/5.0'})
                with urlopen(request,timeout=120) as stream,open(tmp,'wb') as out:
                    shutil.copyfileobj(stream,out)
                if tmp.stat().st_size<10000:raise RuntimeError('download too small')
                tmp.replace(p)
            finally:
                if tmp.exists():tmp.unlink()
        paths[key]=p
    reference=pd.read_excel(pick_file(NEUROIMAGE_DIR, COORDS_PATTERNS, 'ROI coordinates'))
    reference.columns=reference.columns.astype(str).str.strip().str.lower()
    required={'roi_id','atlas_index','atlas_label'}
    if not required.issubset(reference.columns):raise ValueError('Missing ROI atlas reference fields')
    reference['roi_id']=reference['roi_id'].astype(str).str.strip().str.upper().str.replace(r'^ROI_0*([0-9]+)$',r'ROI_\1',regex=True)
    if len(reference)!=360 or set(reference.roi_id)!=set(ROI) or reference.roi_id.duplicated().any():
        raise ValueError('Require exactly 360 distinct ROI labels')
    if not np.array_equal(reference.set_index('roi_id').loc[ROI,'atlas_index'].to_numpy(int),np.arange(1,361)):
        raise ValueError('Atlas index and ROI names do not align')
    structures={}
    audit=[]
    for hemi in ('L','R'):
        mesh_file=nib.load(str(paths[hemi+'_mesh']))
        label_file=nib.load(str(paths[hemi+'_labels']))
        vertices=np.asarray(mesh_file.darrays[0].data)
        faces=np.asarray(mesh_file.darrays[1].data,dtype=np.int64)
        labels=np.asarray(label_file.agg_data(),dtype=np.int32).ravel()
        if len(vertices)!=32492 or len(labels)!=32492 or faces.ndim!=2 or faces.shape[1]!=3:
            raise ValueError('32k mesh-label mismatch '+hemi)
        if label_file.labeltable is None:raise ValueError('Atlas GIFTI has no named labels')
        name_to_codes={}
        for entry in label_file.labeltable.labels:
            name_to_codes.setdefault(normal_name(entry.label),set()).add(int(entry.key))
        region_to_code={}
        for r in reference.itertuples(index=False):
            if not str(r.atlas_label).startswith(hemi+'_'):continue
            fullname=normal_name(r.atlas_label)
            shortname=normal_name(str(r.atlas_label)[2:])
            codes=name_to_codes.get(fullname,set())|name_to_codes.get(shortname,set())
            if len(codes)!=1:raise ValueError('Ambiguous atlas label '+str(r.atlas_label)+' '+str(codes))
            code=next(iter(codes))
            if (labels==code).sum()==0:raise ValueError('Empty ROI '+str(r.atlas_label))
            region_to_code[r.roi_id]=code
            audit.append({'ROI':r.roi_id,'atlas_label':r.atlas_label,'hemisphere':hemi,'label_code':code,'n_vertices':int((labels==code).sum())})
        if len(region_to_code)!=180 or len(set(region_to_code.values()))!=180:
            raise ValueError('HCP-MMP 180 parcels per hemisphere required')
        structures[hemi]=(vertices,faces,labels,region_to_code)
    pd.DataFrame(audit).to_csv(OUTPUT_DIR/'HCP_atlas_validation.csv',index=False)
    print('ATLAS VALIDATED: 360/360 ROI named parcel mapping',flush=True)
    return structures

def lateral_image(geom,values,norm,hemi):
    """EXACTLY ONE OUTER/lateral camera per hemisphere. No medial view."""
    import pyvista as pv
    vertices,tri,labels,region_to_code=geom
    faces=np.c_[np.full(len(tri),3,dtype=np.int64),tri].ravel()
    mesh=pv.PolyData(vertices,faces)
    vertex_values=np.full(len(labels),np.nan)
    for roi,code in region_to_code.items():
        if roi in values:vertex_values[labels==code]=values[roi]
    rgba=plt.get_cmap(CMAP)(norm(np.nan_to_num(vertex_values,nan=0.)))
    rgb=np.array(np.round(255*rgba[:,:3]),dtype=np.uint8)
    gray = int(BRAIN_SURFACE_GRAY)
    if not 0 <= gray <= 255:
        raise ValueError('BRAIN_SURFACE_GRAY debe estar entre 0 y 255')
    rgb[~np.isfinite(vertex_values)] = [gray, gray, gray]
    mesh.point_data['rgb']=rgb
    plotter=pv.Plotter(off_screen=True,window_size=RENDER_SIZE)
    try:
        plotter.set_background('white')
        plotter.add_mesh(mesh,scalars='rgb',rgb=True,ambient=.72,diffuse=.28,
                         specular=.05,show_edges=False,smooth_shading=True)
        center=np.asarray(mesh.center)
        extent=np.asarray([mesh.bounds[1]-mesh.bounds[0],mesh.bounds[3]-mesh.bounds[2],mesh.bounds[5]-mesh.bounds[4]])
        distance=float(max(extent)*4)
        # L outer = negative X, R outer = positive X (as in source script)
        sign=-1 if hemi=='L' else 1
        camera=(center+np.array([sign*distance,0,0])).tolist()
        plotter.camera_position=[camera,center.tolist(),[0,0,1]]
        plotter.camera.parallel_projection=True
        aspect=RENDER_SIZE[0]/RENDER_SIZE[1]
        plotter.camera.parallel_scale=.58*max(extent[2],extent[1]/aspect)
        plotter.reset_camera_clipping_range()
        return np.asarray(plotter.screenshot(return_img=True))[...,:3]
    finally:
        plotter.close()

def lateral_pair(left, right):
    """Crop external white margins; never distort aspect ratio of brain pixels."""
    def crop_white(img):
        foreground=np.any(img[:,:,:3]<245,axis=2)
        yy,xx=np.where(foreground)
        if len(xx)==0:
            return img
        pad=12
        x0=max(0,xx.min()-pad); x1=min(img.shape[1],xx.max()+pad+1)
        y0=max(0,yy.min()-pad); y1=min(img.shape[0],yy.max()+pad+1)
        return img[y0:y1,x0:x1,:3]
    left, right=crop_white(left),crop_white(right)
    # Preserve 1:1 pixel aspect, pad both to shared height.
    h=max(left.shape[0],right.shape[0])
    def pad_height(img):
        top=(h-img.shape[0])//2
        return np.pad(img,((top,h-img.shape[0]-top),(0,0),(0,0)),
                      mode='constant',constant_values=255)
    spacer=np.full((h,14,3),255,dtype=np.uint8)
    return np.concatenate([pad_height(left),spacer,pad_height(right)],axis=1)


def render_matrix(df,structures=None):
    if structures is None:
        structures=prepare_atlas()
    abs_b=df.beta_age10_pheno_z.abs().dropna().to_numpy(float)
    limit=float(FIXED_COLOR_LIMIT) if FIXED_COLOR_LIMIT else float(np.quantile(abs_b,COLOR_PERCENTILE/100))
    limit=max(limit,1e-6)
    cmap=plt.get_cmap(CMAP);norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    fig=plt.figure(figsize=FIGSIZE,facecolor='white')
    gs=GridSpec(len(PHENOTYPES),4,figure=fig,width_ratios=[1,1,1,.045],
                left=.19,right=.965,top=.965,bottom=.055,wspace=.12,hspace=.38)
    for i,(phenotype,feature) in enumerate(PHENOTYPES):
        for j,mod in enumerate(MODALITIES):
            ax=fig.add_subplot(gs[i,j]);ax.set_axis_off()
            sub=df[(df.phenotype==phenotype)&(df.modality==mod)]
            values=dict(zip(sub.loc[sub.sig_fdr,'ROI'],sub.loc[sub.sig_fdr,'beta_age10_pheno_z']))
            # Two adjacent external lateral views ONLY (left, right)
            left=lateral_image(structures['L'],values,norm,'L')
            right=lateral_image(structures['R'],values,norm,'R')
            ax.imshow(lateral_pair(left,right),interpolation='lanczos',aspect='equal')
            if i==0:ax.set_title(mod,fontsize=13,fontweight='bold',pad=8)
            if j==0:ax.text(-.12,.5,PHENOTYPE_DISPLAY.get(phenotype,phenotype),transform=ax.transAxes,ha='right',va='center',fontsize=9.5,fontweight='bold',linespacing=1.1)
            ax.text(.97,.01,f'FDR: {len(values)}/360',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.7,color='#222222')
        cax=fig.add_subplot(gs[i,3])
        bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax)
        bar.set_ticks([-limit,0,limit]);bar.set_ticklabels(['-0.1', '0', '+0.1']);bar.ax.tick_params(labelsize=7)
        if i==len(PHENOTYPES)//2:bar.set_label('β (Age × Phenotype; z / 10 years / 1 SD)',fontsize=8)
        print('Rendered',phenotype,'(left/right lateral only)',flush=True)
    for ext in ('png','pdf','svg'):
        fig.savefig(OUTPUT_DIR/f'OLS_5phenotypes_LATERAL_ONLY.{ext}',dpi=FIG_DPI,
                    bbox_inches='tight',facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    print('OUTPUT DIRECTORY:', OUTPUT_DIR, flush=True)
    results=run_models()
    print('Downloading/verifying HCP-MMP1.0 atlas for rendering...', flush=True)
    atlas_structures=prepare_atlas()
    render_matrix(results, atlas_structures)
    print('DONE. Output:',OUTPUT_DIR,flush=True)
