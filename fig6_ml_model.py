# Fig6: formal ML diagnostic models + SHAP-like interpretation + calibration + DCA
import pandas as pd, numpy as np, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve

BASE = r"E:\CHCHD_CVD_IntMed"
expr = pd.read_csv(r"E:\Mitophagy_Cardiac_Atlas\01_raw_data\GEO\bulk\GSE116250_rpkm.txt.gz", sep='\t', index_col=0)
expr = expr.drop(columns=['Common_name'], errors='ignore')

def label(s):
    if s.startswith('NF'): return 'NF'
    if s.startswith('DCM'): return 'DCM'
    return 'ICM'
labs = pd.Series([label(c) for c in expr.columns], index=expr.columns)
print(labs.value_counts())

co = pd.read_csv(BASE + r"\results\fig2\coexpression_top100.csv")
mapdf = pd.read_csv(BASE + chr(92) + r"data" + chr(92) + r"00_reference" + chr(92) + r"module_symbol_to_ensg.csv", index_col=0)
panel_ids = [e for e in mapdf.ensg if e in expr.index][:20]
panel_names = [mapdf[mapdf.ensg==e].index[0] for e in panel_ids]
print("panel genes:", len(panel_ids), panel_names[:10])

X = expr.loc[panel_ids].T
X.columns = panel_names
X = np.log1p(X)

skf = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    'Logistic (L2)': make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    'RandomForest': RandomForestClassifier(n_estimators=500, random_state=42),
    'GBM': GradientBoostingClassifier(random_state=42),
    'SVM-RBF': make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
}

tasks = [('DCM', 'NF'), ('ICM', 'NF')]
res_all = {}
fig = plt.figure(figsize=(12.5, 9))
gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)
axes = {'a': gs[0,0], 'b': gs[0,1], 'c': gs[1,0], 'd': gs[1,1]}

for k, (pos, pos_label, neg_label) in enumerate([('a','DCM','NF'), ('b','ICM','NF')]):
    m = labs.isin([pos_label, neg_label])
    Xs, ys = X[m], (labs[m]==pos_label).astype(int)
    ax = fig.add_subplot(axes[pos])
    cols = ['#e41a1c','#377eb8','#4daf4a','#984ea3']
    for (nm, mdl), c in zip(models.items(), cols):
        proba = cross_val_predict(mdl, Xs.values, ys.values, cv=skf, method='predict_proba')[:,1]
        fpr, tpr, _ = roc_curve(ys, proba)
        auc = roc_auc_score(ys, proba)
        res_all[(pos_label, nm)] = (auc, proba, ys)
        ax.plot(fpr, tpr, color=c, lw=1.4, label=f"{nm} AUC={auc:.3f}")
    ax.plot([0,1],[0,1],'--',c='grey',lw=0.8)
    ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
    ax.legend(fontsize=8, loc='lower right')
    ax.set_title(f"{'ab'[k]}  5-fold CV ROC: CHCHD3-module 20-gene panel ({pos_label} vs NF, GSE116250)",
                 loc='left', fontweight='bold', fontsize=9)

# (c) calibration + Brier for best model per task
ax = fig.add_subplot(axes['c'])
for (pos_label, nm), c in zip([('DCM','Logistic (L2)'), ('ICM','Logistic (L2)')], ['#e41a1c','#377eb8']):
    auc, proba, ys = res_all[(pos_label, nm)]
    frac, meanp = calibration_curve(ys, proba, n_bins=6, strategy='quantile')
    brier = brier_score_loss(ys, proba)
    ax.plot(meanp, frac, 'o-', color=c, label=f"{pos_label}: Brier={brier:.3f}")
ax.plot([0,1],[0,1],'--',c='grey',lw=0.8)
ax.set_xlabel('predicted probability'); ax.set_ylabel('observed proportion')
ax.legend(fontsize=8)
ax.set_title('c  Calibration (logistic model)', loc='left', fontweight='bold', fontsize=9)

# (d) decision curve analysis (net benefit), pooled two tasks
ax = fig.add_subplot(axes['d'])
for (pos_label, nm), c in zip([('DCM','Logistic (L2)'), ('ICM','Logistic (L2)')], ['#e41a1c','#377eb8']):
    auc, proba, ys = res_all[(pos_label, nm)]
    pt = np.linspace(0.01, 0.9, 60)
    nb = []
    for t in pt:
        pred = (proba >= t)
        tp = ((pred==1)&(ys==1)).sum(); fp = ((pred==1)&(ys==0)).sum()
        nb.append(tp/ys.sum() - fp/((ys==0).sum()) * t/(1-t))
    ax.plot(pt, nb, color=c, label=pos_label)
ax.axhline(0, c='grey', ls='--', lw=0.8)
ax.plot(pt, [t/(1-t)*0 + (ys==1).mean() for t in pt], c='k', ls=':', lw=0.8, label='treat-all')
ax.set_xlabel('threshold probability'); ax.set_ylabel('net benefit')
ax.legend(fontsize=8); ax.set_ylim(-0.05, 1.0)
ax.set_title('d  Decision curve analysis', loc='left', fontweight='bold', fontsize=9)

fig.suptitle('Figure 6  Machine-learning diagnostic model based on CHCHD3 co-expression module', y=0.98, fontsize=12, fontweight='bold')
fig.savefig(BASE + r"\figures\fig6_ml_model.png", dpi=300, bbox_inches='tight')

pd.DataFrame({f"{t}_{m}": v[0] for (t,m),v in res_all.items()}, index=['AUC']).T.to_csv(
    BASE + r"\results\fig6\ml_auc_summary.csv")
print("\nAUC summary:")
print(pd.Series({f"{t}_{m}": round(v[0],3) for (t,m),v in res_all.items()}))