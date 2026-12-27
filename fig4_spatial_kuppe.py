# Fig4: Kuppe 2022 human MI Visium - CHCHD family spatial analysis
import anndata as ad, os, gzip
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

BASE = r"E:\CHCHD_CVD_IntMed"
SP = os.path.join(BASE, "data", "03_spatial")
SAMPLES = ['control_P1','control_P17','IZ_BZ_P2','RZ_BZ_P3','GT_IZ_P9','FZ_P20','RZ_P6']
FAM = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
CTC = ['Cardiomyocyte','Fibroblast','Endothelial','Myeloid','Pericyte','vSMCs','Lymphoid','Mast','Neuronal','Adipocyte','Cycling.cells']

rows = []
spot_expr = {}
for s in SAMPLES:
    a = ad.read_h5ad(os.path.join(SP, f"Kuppe22_{s}.h5ad"))
    fn = a.var['feature_name'].astype(str).values
    idx = {g: i for i, g in enumerate(fn) if g in FAM}
    X = a.X
    # CP10K normalize
    tot = np.asarray(X.sum(axis=1)).ravel()
    tot[tot == 0] = 1
    sub = np.zeros((a.n_obs, len(FAM)))
    wg = [g for g in FAM if g in idx]
    sub_w = np.asarray(X[:, [idx[g] for g in wg]].todense())
    sub_w = np.log1p(sub_w / tot[:, None] * 1e4)
    df = pd.DataFrame(sub_w, columns=wg)
    df['spot'] = a.obs_names.values
    df['sample'] = s
    df['zone'] = s.split('_')[0]
    for c in CTC:
        df[f'ct_{c}'] = a.obs[c].values
    df['mt'] = a.obs['percent.mt'].values
    df['ngene'] = a.obs['n_genes'].values
    sp = a.obsm['spatial']
    df['px'] = sp[:, 0]; df['py'] = sp[:, 1]
    rows.append(df)
    spot_expr[s] = df
    print(s, len(df), "spots", {g: round(float(df[g].mean()), 2) for g in wg}, flush=True)

allsp = pd.concat(rows, ignore_index=True)
allsp.to_parquet(os.path.join(BASE, "data", "03_spatial", "Kuppe22_chchd_spots.parquet"))

# spot-level zone comparison (MI samples only, zones: IZ RZ GT FZ vs control)
from scipy.stats import mannwhitneyu
res = []
for g in FAM:
    for zone in ['IZ', 'RZ', 'GT', 'FZ']:
        x = allsp[(allsp.zone == zone)][g].dropna()
        y = allsp[(allsp.zone == 'control')][g].dropna()
        if len(x) < 20 or len(y) < 20: continue
        p = mannwhitneyu(x, y, alternative='two-sided').pvalue
        res.append(dict(gene=g, zone=zone, log2diff=round(x.mean()-y.mean(), 3),
                        p=p, n_zone=len(x), n_ctrl=len(y)))
r = pd.DataFrame(res)
def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); q = np.minimum.accumulate((p[o]*n/np.arange(1, n+1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0, 1); return out
r['padj'] = bh(r.p.values)
r.to_csv(os.path.join(BASE, "results", "fig4", "spatial_zone_CHCHD.csv"), index=False)
print(r.to_string(index=False))

# correlation of CHCHD3/CHCHD10 with deconvolved cell proportions per zone
from scipy.stats import spearmanr
cres = []
for s in SAMPLES:
    d = spot_expr[s]
    for g in ['CHCHD3', 'CHCHD10', 'CHCHD2', 'CHCHD6']:
        for c in CTC:
            v1 = d[g].values; v2 = d[f'ct_{c}'].values
            if np.std(v2) == 0: continue
            rr, pp = spearmanr(v1, v2)
            cres.append(dict(sample=s, gene=g, ct=c, rho=round(rr, 3), p=pp))
pd.DataFrame(cres).to_csv(os.path.join(BASE, "results", "fig4", "spatial_chchd_cellcorr.csv"), index=False)
print("\nCHCHD3-correlated cell proportions (|rho|>0.15):")
cd = pd.DataFrame(cres)
print(cd[(cd.gene == 'CHCHD3') & (cd.rho.abs() > 0.15)].sort_values('rho').to_string(index=False))
