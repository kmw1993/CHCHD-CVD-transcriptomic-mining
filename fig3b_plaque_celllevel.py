# Cell-level analysis: GSE159677 CHCHD expression DIS vs HEA per cell type (linear model on log1p CP10K)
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
        'PECAM1','VWF','KDR','CDH5','RGS5','ACTA2','TAGLN','MYH11','CSPG4',
        'COL1A1','DCN','LUM','PTPRC','LST1','TYROBP','C1QA','CD68',
        'MS4A1','CD3D','NKG7','GNLY','CD14','FCN1']
MARK = {'Endothelium': ['PECAM1','VWF','KDR','CDH5'],
        'SMC_Pericyte': ['RGS5','ACTA2','TAGLN','MYH11','CSPG4'],
        'Fibroblast': ['COL1A1','DCN','LUM'],
        'Macrophage': ['C1QA','CD68','LST1','TYROBP'],
        'T_NK': ['CD3D','NKG7','GNLY'],
        'B': ['MS4A1'],
        'Monocyte': ['CD14','FCN1']}

def load_lib(tarpath):
    with tarfile.open(tarpath, 'r:gz') as tf:
        m = gzip.open(tf.extractfile('outs/filtered_feature_bc_matrix/matrix.mtx.gz'), 'rb')
        M = mmread(m).tocsc()
        f = gzip.open(tf.extractfile('outs/filtered_feature_bc_matrix/features.tsv.gz'), 'rt')
        feat = pd.read_csv(f, sep='\t', header=None)
        b = gzip.open(tf.extractfile('outs/filtered_feature_bc_matrix/barcodes.tsv.gz'), 'rt')
        bcs = pd.read_csv(b, sep='\t', header=None)[0]
    names = feat.iloc[:,1].astype(str).values
    return M, names, bcs.values

all_cells = []
for lib, fn in LIBS.items():
    cond = lib.split('_')[0]
    M, names, bcs = load_lib(os.path.join(SRC, fn))
    idx = {g: i for i, g in enumerate(names) if g in set(WANT)}
    wg = [g for g in WANT if g in idx]
    sub = M[[idx[g] for g in wg], :].T.toarray()
    df = pd.DataFrame(sub, columns=wg)
    libsize = df.sum(axis=1)
    df = df[libsize >= 10]           # QC
    ls = df.sum(axis=1)
    cp = np.log1p(df[wg].div(ls, axis=0)*1e4)
    cp['lib'] = lib; cp['cond'] = cond; cp['bc'] = df.index.astype(str)
    best, bestn = [], []
    for _, r in df.iterrows():
        bct, bn = 'Other', 0
        for ctn, gs in MARK.items():
            n = sum(r.get(g, 0) for g in gs)
            if n > bn: bct, bn = ctn, n
        best.append(bct if bn >= 2 else 'Other')
    cp['ct'] = best
    all_cells.append(cp)
    print(lib, len(cp), flush=True)

cells = pd.concat(all_cells, ignore_index=True)
cells.to_parquet(BASE + r"\data\02_singlecell\GSE159677_chchd_cells.parquet")
print("total cells:", len(cells))

fam = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
rows = []
for ct in cells.ct.unique():
    for gene in fam:
        sub = cells[cells.ct==ct]
        dis = sub[sub.cond=='DIS'][gene]; hea = sub[sub.cond=='HEA'][gene]
        if len(dis) < 20 or len(hea) < 20: continue
        p = mannwhitneyu(dis, hea, alternative='two-sided').pvalue
        rows.append(dict(ct=ct, gene=gene, log2FC=round(dis.mean()-hea.mean(),3), pval=p,
                         n_dis=len(dis), n_hea=len(hea)))
de = pd.DataFrame(rows)
def bh(p):
    p=np.asarray(p,float); n=len(p)
    o=np.argsort(p); q=np.minimum.accumulate((p[o]*n/np.arange(1,n+1))[::-1])[::-1]
    out=np.empty(n); out[o]=np.clip(q,0,1); return out
de['padj'] = bh(de.pval.values)
de.to_csv(BASE + r"\results\fig3\plaque_celllevel_DE.csv", index=False)
print("\nCell-level DE (DIS vs HEA), top 20:")
print(de.sort_values('pval').head(20).to_string(index=False))
print("\nFDR<0.001 count:", ((de.padj<0.001)).sum())
