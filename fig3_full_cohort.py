# Fig3 v2: full-cohort pseudobulk (18 DCM vs 27 non-diseased donors), rule-based cell typing
import pandas as pd, numpy as np, gzip
from scipy.stats import mannwhitneyu
import warnings; warnings.filterwarnings('ignore')

BASE = r"E:\CHCHD_CVD_IntMed"
pq = pd.read_parquet(BASE + r"\data\02_singlecell\GSE183852_target_genes.parquet")  # genes x cells
pq.columns = pq.columns.str.replace(r'-1$', '', regex=True)

# donor -> disease from GEO series matrix
dmap = pd.read_csv(BASE + r"\data\02_singlecell\GSE183852_sample_disease_map.csv",
                   index_col=0).iloc[:,0].to_dict()
donor = pq.columns.str.rsplit('_', n=1).str[0]
cond = pd.Series(donor).map(dmap).map({'Dilated cardiomyopathy':'DCM','Non-diseased':'Donor'}).values
print("cells:", len(donor), "| unlabeled:", pd.isna(pd.Series(cond)).sum())
print(pd.Series(cond).value_counts().to_string())

genes = pq.index.tolist()
X = pq.T  # cells x genes

# ---- rule-based cell typing from extracted markers
def ctype(row):
    if row.get('PECAM1',0) > 0: return 'Endothelium'
    if row.get('RGS5',0) > 0 or row.get('PDGFRB',0) > 0: return 'Pericyte_SMC'
    if row.get('PDGFRA',0) > 0: return 'Fibroblasts'
    if row.get('PTPRC',0) > 0:
        if row.get('C1QA',0) > 0: return 'Macrophages'
        if row.get('CD14',0) > 0: return 'Monocytes'
        return 'T_NK_B'
    if row.get('TNNT2',0) > 0 or row.get('ACTN2',0) > 0 or row.get('TNNI3',0) > 0 or row.get('RYR2',0) > 0:
        return 'Cardiomyocytes'
    return 'Other'

ctypes = X.apply(ctype, axis=1).values
print("\ncell type counts:"); print(pd.Series(ctypes).value_counts().to_string())

fam = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
fam = [g for g in fam if g in genes]

df = X[fam].copy()
df['__donor'] = donor.values; df['__ct'] = ctypes; df['__cond'] = cond

n_per = df.groupby(['__donor','__ct','__cond']).size()
pb = df.groupby(['__donor','__ct','__cond'])[fam].sum()
pb = pb[n_per >= 20]
pb_log = np.log1p(pb.div(pb.sum(axis=1), axis=0) * 1e4)
print("\npseudobulk groups:", pb_log.shape[0])

def bh(p):
    p = np.asarray(p, float); n = len(p)
    if n == 0 or np.isnan(p).all(): return np.full(n, np.nan)
    o = np.argsort(np.nan_to_num(p, nan=1)); ps = np.nan_to_num(p[o], nan=1)
    q = np.minimum.accumulate((ps * n / np.arange(1, n+1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0, 1); return out

de_rows = []
gcount = pb_log.groupby(level=1).apply(lambda s: s.index.get_level_values(2).value_counts().to_dict())
for ct in pb_log.index.get_level_values(1).unique():
    sub = pb_log.xs(ct, level=1)
    conds = sub.index.get_level_values(1)
    dcm, don = sub[conds=='DCM'], sub[conds=='Donor']
    nd, nn = len(dcm), len(don)
    for gene in fam:
        a, b = dcm[gene].values.astype(float), don[gene].values.astype(float)
        if nd < 3 or nn < 3:
            p = np.nan
        else:
            try: p = float(mannwhitneyu(a, b, alternative='two-sided').pvalue)
            except Exception: p = np.nan
        de_rows.append(dict(celltype=ct, gene=gene, log2FC=round(a.mean()-b.mean(),3),
                            pval=p, n_dcm=nd, n_donor=nn))
de = pd.DataFrame(de_rows)
de['padj'] = bh(de['pval'].values)
de.to_csv(BASE + r"\results\fig3\chchd_pseudobulk_DE_fullcohort.csv", index=False)

print("\n=== pseudobulk DE, full cohort (sorted) ===")
print(de.sort_values('pval').head(25).to_string(index=False))
sig = de[(de.padj < 0.05) & (de.log2FC.abs() > 0.1)]
print(f"\nSFDR<0.05 &|log2FC|>0.1: {len(sig)}")
print(sig.sort_values('pval').to_string(index=False))
