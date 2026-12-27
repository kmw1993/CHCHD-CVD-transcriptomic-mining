# Fig3-AS侧: GSE159677 carotid plaque (conDIS) vs control (conHEA) — CHCHD family + cell-type localization
import tarfile, gzip, io, os
import pandas as pd, numpy as np
from scipy.io import mmread
from scipy.stats import mannwhitneyu
import warnings; warnings.filterwarnings('ignore')

BASE = r"E:\CHCHD_CVD_IntMed"
SRC = r"E:\IBD_CAD_PublicData\03_Plaque_scRNA\GSE159677"
LIBS = {
 'DIS_20190515': 'GSM4837523_02dat20190515tisCARconDIS_featurebcmatrixfiltered.tar.gz',
 'HEA_20190515': 'GSM4837524_01dat20190515tisCARconHEA_featurebcmatrixfiltered.tar.gz',
 'DIS_20190620': 'GSM4837525_02dat20190620tisCARconDIS_featurebcmatrixfiltered.tar.gz',
 'HEA_20190620': 'GSM4837526_01dat20190620tisCARconHEA_featurebcmatrixfiltered.tar.gz',
 'DIS_20190717': 'GSM4837527_02dat20190717tisCARconDIS_featurebcmatrixfiltered.tar.gz',
 'HEA_20190717': 'GSM4837528_01dat20190717tisCARconHEA_featurebcmatrixfiltered.tar.gz',
}

WANT = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10',
        'PECAM1','VWF','KDR','CDH5','RAMP2','ENG',      # endothelium
        'RGS5','CSPG4','ACTA2','TAGLN','MYH11',         # SMC/pericyte
        'COL1A1','DCN','LUM',                           # fibro
        'PTPRC','LST1','TYROBP','C1QA','CD68',          # immune/mac
        'MS4A1','CD3D','NKG7','GNLY','FCGR3A','CD14','FCN1']
MARK = {'Endothelium': ['PECAM1','VWF','KDR','CDH5'],
        'SMC_Pericyte': ['RGS5','ACTA2','TAGLN','MYH11','CSPG4'],
        'Fibroblast': ['COL1A1','DCN','LUM'],
        'Macrophage': ['C1QA','CD68','LST1','TYROBP'],
        'T_NK': ['CD3D','NKG7','GNLY'],
        'B': ['MS4A1'],
        'Monocyte': ['CD14','FCN1']}

def load_lib(tarpath):
    with tarfile.open(tarpath, 'r:gz') as tf:
        m = gzip.open(tf.extractfile('outs/filtered_feature_bc_matrix/matrix.mtx.gz'), 'rb'); M = mmread(m).tocsc()
        f = gzip.open(tf.extractfile('outs/filtered_feature_bc_matrix/features.tsv.gz'), 'rt'); feat = pd.read_csv(f, sep='	', header=None)
        b = gzip.open(tf.extractfile('outs/filtered_feature_bc_matrix/barcodes.tsv.gz'), 'rt'); bcs = pd.read_csv(b, sep='	', header=None)[0]
    names = feat.iloc[:,1].astype(str).values
    return M, names, bcs.values

def ctype_counts(cnt_row):
    # cnt_row: dict gene->count
    best, bestn = None, 0
    for ct, gset in MARK.items():
        n = sum(cnt_row.get(g,0) for g in gset)
        if n > bestn: best, bestn = ct, n
    return best if bestn >= 2 else 'Other'

results_pb = []
for lib, fn in LIBS.items():
    cond = lib.split('_')[0]
    M, names, bcs = load_lib(os.path.join(SRC, fn))
    idx = {g: i for i, g in enumerate(names) if g in set(WANT)}
    want_genes = [g for g in WANT if g in idx]
    sub = M[[idx[g] for g in want_genes], :].T.toarray()  # cells x genes
    df = pd.DataFrame(sub, columns=want_genes)
    df['bc'] = bcs
    libsize = df[want_genes].sum(axis=1)
    df = df[libsize > 0]
    ct = df[[g for g in want_genes]].apply(lambda r: ctype_counts(r.to_dict()), axis=1)
    df['ct'] = ct
    print(lib, "cells:", len(df), "| types:", df.ct.value_counts().to_dict(), flush=True)
    # pseudobulk per lib x ct
    g = df.groupby('ct')[[c for c in want_genes if not c.startswith('CHCHD') or True]].sum()
    for ct_, row in g.iterrows():
        rec = {'lib': lib, 'cond': cond, 'ct': ct_, 'n_cells': int((df.ct==ct_).sum())}
        rec.update({k: int(v) for k, v in row.items()})
        results_pb.append(rec)

pb = pd.DataFrame(results_pb)
pb.to_csv(BASE + r"\results\fig3\plaque_pseudobulk.csv", index=False)
print(pb[['lib','cond','ct','n_cells']].to_string(index=False))

# DE per celltype: DIS vs HEA (3 libs each)
def bh(p):
    p = np.asarray(p, float); n=len(p)
    o = np.argsort(p); q = np.minimum.accumulate((p[o]*n/np.arange(1,n+1))[::-1])[::-1]
    out = np.empty(n); out[o]=np.clip(q,0,1); return out

fam = [g for g in ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10'] if g in pb.columns]
rows = []
for ct in pb.ct.unique():
    d = pb[pb.ct==ct]
    dis = d[d.cond=='DIS']; hea = d[d.cond=='HEA']
    if len(dis) < 2 or len(hea) < 2: continue
    for gene in fam:
        a = dis[gene].values.astype(float); b = hea[gene].values.astype(float)
        # normalize by lib total CHCHD-free counts
        tot_d = dis.drop(columns=['lib','cond','ct','n_cells']+fam).sum(axis=1).values
        tot_h = hea.drop(columns=['lib','cond','ct','n_cells']+fam).sum(axis=1).values
        ca = np.log1p(a/tot_d*1e4); cb = np.log1p(b/tot_h*1e4)
        p = mannwhitneyu(ca, cb, alternative='two-sided').pvalue if min(len(ca),len(cb))>=2 else np.nan
        rows.append(dict(ct=ct, gene=gene, log2FC=round(ca.mean()-cb.mean(),3), pval=p,
                         n_dis=len(ca), n_hea=len(cb)))
de = pd.DataFrame(rows); de['padj'] = bh(de.pval.fillna(1).values)
de.to_csv(BASE + r"\results\fig3\plaque_chchd_DE.csv", index=False)
print("\nPlaque CHCHD DE (DIS vs HEA):")
print(de.sort_values('pval').head(15).to_string(index=False))
