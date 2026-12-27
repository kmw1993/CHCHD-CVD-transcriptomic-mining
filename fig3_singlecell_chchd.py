# Fig3: GSE183852 snRNA CHCHD family cell-type localization, DCM vs Donor
import pandas as pd, numpy as np
from scipy import sparse
import warnings; warnings.filterwarnings('ignore')

BASE = r"E:\CHCHD_CVD_IntMed"
pq = pd.read_parquet(BASE + r"\data\02_singlecell\GSE183852_target_genes.parquet")  # genes x cells
cm  = pd.read_csv(BASE + r"\data\02_singlecell\GSE183852_cellmeta.csv.gz").set_index('cell_id')

# strip -1 suffix and subset to annotated cells
pq.columns = pq.columns.str.replace(r'-1$', '', regex=True)
keep = [c for c in pq.columns if c in cm.index]
X = pq[keep].T                      # cells x genes
meta = cm.loc[keep]
print(f"cells used: {X.shape[0]}  genes: {X.shape[1]}")

# ---- 1) check cardiomyocyte signal among annotated cells via CM markers
cm_markers = ['TNNT2','ACTN2','RYR2','TNNI3','KCNJ2']
cm_score = X[cm_markers].sum(axis=1)
print("cells with CM marker counts>0:", (cm_score>0).sum(),
      "| cells with >=5 CM total counts:", (cm_score>=5).sum())

# ---- 2) CHCHD detection & expression by celltype x condition
fam = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
fam = [f for f in fam if f in X.columns]
X['__ct'] = meta['Names'].values
X['__cond'] = meta['Condition'].values
X['__donor'] = meta['orig.ident'].values

# per-cell-type library size normalization (CP10K on extracted genes)
lib = X[fam + cm_markers].sum(axis=1)
cp10k = X[fam].div(lib.replace(0, np.nan), axis=0) * 1e4
logv = np.log1p(cp10k)
logv['__ct'] = X['__ct']; logv['__cond'] = X['__cond']; logv['__donor'] = X['__donor']

# mean log-expr + pct-expressing per type x condition
rows = []
for (ct, cond), g in logv.groupby(['__ct','__cond']):
    expr = g[fam]
    for gene in fam:
        rows.append(dict(celltype=ct, condition=cond, gene=gene,
                         mean_expr=expr[gene].mean(),
                         pct=(expr[gene] > 0).mean() * 100,
                         n=len(g)))
mat = pd.DataFrame(rows)
mat.to_csv(BASE + r"\results\fig3\chchd_celltype_matrix.csv", index=False)
print("\nmean expr table (DCM vs Donor, key genes):")
pv = mat.pivot_table(index='celltype', columns=['gene','condition'], values='mean_expr')
print(pv.round(2).to_string())

# ---- 3) pseudobulk per donor x celltype, DE (DCM vs Donor) per cell type
from scipy.stats import rankdata
def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); ps = p[o]
    q = np.minimum.accumulate((ps * n / np.arange(1, n+1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0, 1); return out

pb = X.groupby(['__donor','__ct','__cond'])[fam].sum()
n_per = X.groupby(['__donor','__ct','__cond']).size()
pb = pb[n_per >= 20]                     # require >=20 cells per donor-type
pb_log = np.log1p(pb.div(pb.sum(axis=1), axis=0) * 1e4)
print("\npseudobulk groups:", pb_log.shape[0])

de_rows = []
for ct in pb_log.index.get_level_values(1).unique():
    sub = pb_log.xs(ct, level=1)
    conds = sub.index.get_level_values(1)
    dcm = sub[conds == 'DCM']
    don = sub[conds == 'Donor']
    print(f"[debug] {ct}: dcm={len(dcm)} don={len(don)}")
    if len(dcm) < 3 or len(don) < 2: continue
    for gene in fam:
        a, b = dcm[gene].values.astype(float), don[gene].values.astype(float)
        l2fc = a.mean() - b.mean()
        from scipy.stats import mannwhitneyu
        try:
            p = float(mannwhitneyu(a, b, alternative='two-sided').pvalue)
        except Exception:
            p = np.nan
        de_rows.append(dict(celltype=ct, gene=gene, log2FC=round(l2fc,3),
                            pval=p, n_dcm=len(a), n_donor=len(b)))
if de_rows:
    de = pd.DataFrame(de_rows)
    de['padj'] = bh(de['pval'].values)
de.to_csv(BASE + r"\results\fig3\chchd_pseudobulk_DE.csv", index=False)
print("\npseudobulk DE (padj<0.1):")
sig = de[de.padj < 0.1].sort_values('padj')
print(sig.to_string(index=False) if len(sig) else "none at padj<0.1; top rows:")
if not len(sig): print(de.sort_values('pval').head(12).to_string(index=False))
