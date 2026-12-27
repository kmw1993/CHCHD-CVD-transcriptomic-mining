# Fig7 v3: external validation = module-score transfer + per-gene directional replication
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve

BASE = r"E:\CHCHD_CVD_IntMed"
expr_tr = pd.read_csv(r"E:\Mitophagy_Cardiac_Atlas\01_raw_data\GEO\bulk\GSE116250_rpkm.txt.gz", sep='\t', index_col=0).drop(columns=['Common_name'], errors='ignore')
def label(s): return 'NF' if s.startswith('NF') else ('DCM' if s.startswith('DCM') else 'ICM')
labs_tr = pd.Series([label(c) for c in expr_tr.columns], index=expr_tr.columns)
mapdf = pd.read_csv(BASE + r"\data\00_reference\module_symbol_to_ensg.csv", index_col=0)
expr_ex = pd.read_csv(r"E:\Mitophagy_Cardiac_Atlas\01_raw_data\GEO\bulk\GSE161472_FPKM.txt.gz", sep='\t', index_col=0)
co = pd.read_csv(BASE + r"\results\fig2\coexpression_top100.csv")

# module score via mean z of top-50 mapped genes present
def module_score(df, genes):
    genes = [g for g in genes if g in df.index]
    X = np.log1p(df.loc[genes].T.clip(lower=0))
    Z = (X - X.mean(0))/X.std(0).replace(0,1)
    return Z.mean(axis=1)

g3 = [mapdf.loc[g,'ensg'] for g in co['CHCHD3'].dropna().unique() if g in mapdf.index and mapdf.loc[g,'ensg'] in expr_tr.index]
g3sym = [g for g in co['CHCHD3'].dropna().unique() if g in expr_ex.index]
s_tr = module_score(expr_tr, g3)
s_ex = module_score(expr_ex, g3sym)
y_tr = (labs_tr != 'NF').astype(int)
y_ex = pd.Series([0 if c.startswith('NF') else 1 for c in s_ex.index], index=s_ex.index)

auc_tr = roc_auc_score(y_tr, -s_tr)
p_ex = mannwhitneyu(s_ex[y_ex==1], s_ex[y_ex==0]).pvalue
auc_ex = roc_auc_score(y_ex, -s_ex)
print(f"internal module-score AUC={auc_tr:.3f}; external MWU p={p_ex:.2e}; external AUC(-score)={auc_ex:.3f}")

# per-gene directional replication: log2FC HF vs NF in external for the 8 family genes
fam = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
rows = []
for f in fam:
    if f in expr_ex.index:
        v = np.log1p(expr_ex.loc[f].T.clip(lower=0))
        yv = y_ex.reindex(v.index)
        a, b = v[yv==1], v[yv==0]
        fc = a.mean()-b.mean()
        p = mannwhitneyu(a, b).pvalue
        rows.append((f, round(fc,3), p))
repl = pd.DataFrame(rows, columns=['gene','log2FC_HF','p'])
print(repl.to_string(index=False))

fig = plt.figure(figsize=(12.5, 4.8))
gs = fig.add_gridspec(1, 3, wspace=0.32)

ax = fig.add_subplot(gs[0])
f1, t1, _ = roc_curve(y_tr, -s_tr); f2, t2, _ = roc_curve(y_ex, -s_ex)
ax.plot(f1, t1, color='#4daf4a', lw=1.4, label=f'GSE116250 (AUC={auc_tr:.3f})')
ax.plot(f2, t2, color='#e41a1c', lw=1.4, label=f'GSE161472 (AUC={auc_ex:.3f})')
ax.plot([0,1],[0,1],'--',c='grey',lw=0.8); ax.legend(fontsize=8, loc='lower right')
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('a  CHCHD3 module-score ROC (train vs external)', loc='left', fontweight='bold', fontsize=9)

ax = fig.add_subplot(gs[1])
bp = ax.boxplot([s_ex[y_ex==0], s_ex[y_ex==1]], tick_labels=['NF (n=%d)'%(y_ex==0).sum(), 'HF (n=%d)'%(y_ex==1).sum()],
                widths=0.5, patch_artist=True)
for patch, c in zip(bp['boxes'], ['#4daf4a','#e41a1c']): patch.set_facecolor(c); patch.set_alpha(0.6)
ax.set_ylabel('CHCHD3 module score (z)')
ax.set_title(f'b  External cohort module score (P={p_ex:.3f})', loc='left', fontweight='bold', fontsize=9)

ax = fig.add_subplot(gs[2])
lab = [f"{r.gene}\nq={'ns' if r.p>0.05 else '*'}" for r in repl.itertuples()]
cols = ['#e41a1c' if r.log2FC_HF < 0 else '#377eb8' for r in repl.itertuples()]
ax.bar(range(len(repl)), repl.log2FC_HF, color=cols, alpha=0.8)
ax.set_xticks(range(len(repl))); ax.set_xticklabels([r.gene for r in repl.itertuples()], rotation=45, ha='right', fontsize=8)
ax.axhline(0, c='k', lw=0.8)
ax.set_ylabel('log2FC (HF-NF) in GSE161472')
ax.set_title('c  Family gene direction replication', loc='left', fontweight='bold', fontsize=9)

fig.suptitle('Figure 7  External validation of CHCHD3 module (GSE161472, n=84; GSE59867 MI cohort in Fig1)', y=1.0, fontsize=11, fontweight='bold')
fig.savefig(BASE + r"\figures\fig7_external_validation.png", dpi=300, bbox_inches='tight')
pd.DataFrame({'dataset':['GSE116250','GSE161472'],'metric':['module-score AUC','module-score AUC (-s)'],
              'value':[auc_tr, auc_ex], 'pval':[np.nan, p_ex]}).to_csv(BASE + r"\results\fig7\validation_auc.csv", index=False)
repl.to_csv(BASE + r"\results\fig7\external_family_replication.csv", index=False)
print("saved")
