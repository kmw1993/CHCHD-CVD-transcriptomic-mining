# Fig4: Kuppe 2022 spatial - CHCHD family panels
import pandas as pd, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import warnings; warnings.filterwarnings('ignore')

BASE = r"E:\CHCHD_CVD_IntMed"
sp = pd.read_parquet(BASE + r"\data\03_spatial\Kuppe22_chchd_spots.parquet")
FAM = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
CTC = ['Cardiomyocyte','Fibroblast','Endothelial','Myeloid','Pericyte','vSMCs']
SAMPLES = ['control_P1','control_P17','IZ_BZ_P2','RZ_BZ_P3','GT_IZ_P9','FZ_P20','RZ_P6']

fig = plt.figure(figsize=(17, 14))
gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.28, height_ratios=[1.25, 1, 1])

# Row 1: spatial maps - CHCHD3 (A) and CHCHD10 (B) on IZ_BZ_P2; CHCHD3 on control_P1 (C)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('expr', ['#1a2340', '#3E6DA8', '#8FBBD9', '#F4E1B8', '#E8735A', '#B12A2A'])
for j, (s, g, ttl) in enumerate([('IZ_BZ_P2','CHCHD3','A  CHCHD3 — MI, IZ+BZ (P2)'),
                                  ('IZ_BZ_P2','CHCHD10','B  CHCHD10 — MI, IZ+BZ (P2)'),
                                  ('control_P1','CHCHD3','C  CHCHD3 — non-failing control (P1)')]):
    ax = fig.add_subplot(gs[0, j])
    d = sp[sp["sample"] == s]
    sc = ax.scatter(d.px, -d.py, c=d[g], s=4, cmap=cmap, vmin=0, vmax=d[g].quantile(0.99))
    ax.set_aspect('equal'); ax.invert_yaxis() if False else None
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_title(ttl, fontsize=11, fontweight='bold')
    plt.colorbar(sc, ax=ax, shrink=0.7, label='log1p CP10K')

# Row 2: zone violin - CHCHD3 and CHCHD10
for j, g in enumerate(['CHCHD3', 'CHCHD10']):
    ax = fig.add_subplot(gs[1, j])
    order = ['control', 'RZ', 'GT', 'IZ', 'FZ']
    dd = sp.copy()
    dd['zone'] = pd.Categorical(dd.zone, categories=order, ordered=True)
    sns.violinplot(data=dd, x='zone', y=g, hue='zone', cut=0, inner='quartile',
                   palette={'control':'#4C9BD4','RZ':'#63B27E','GT':'#B0A14F','IZ':'#E8735A','FZ':'#8E5BA6'},
                   linewidth=0.6, ax=ax, legend=False)
    ax.set_xlabel(''); ax.set_ylabel('log1p CP10K')
    ax.set_title(f"{'D' if j==0 else 'E'}  {g} by cardiac zone (spot-level)\nKuppe 2022 Visium, 7 samples", fontsize=11, fontweight='bold')

# F: rho heatmap CHCHD vs deconvolved cell proportions (MI samples pooled)
ax = fig.add_subplot(gs[1, 2])
mi = sp[sp.zone != "control"].dropna(subset=[f"ct_{c}" for c in CTC], how="any")
rows = []
for g in FAM:
    for c in CTC:
        rr, pp = spearmanr(mi[g], mi[f'ct_{c}'])
        rows.append(dict(gene=g, ct=c, rho=rr, p=pp))
cd = pd.DataFrame(rows)
piv = cd.pivot(index='ct', columns='gene', values='rho').reindex(index=CTC, columns=FAM)
sns.heatmap(piv, cmap='RdBu_r', center=0, annot=True, fmt='.2f', annot_kws={'size': 7},
            cbar_kws={'label': 'Spearman rho (spot-level, MI samples)'}, ax=ax)
ax.set_title('F  CHCHD vs deconvolved cell-type proportions', fontsize=11, fontweight='bold')
ax.set_ylabel(''); ax.set_xlabel('')

# Row 3: G zone log2diff bar for CHCHD3/CHCHD10/CHCHD2/CHCHD1
ax = fig.add_subplot(gs[2, 0])
zd = pd.read_csv(BASE + r"\results\fig4\spatial_zone_CHCHD.csv")
sel = zd[zd.gene.isin(['CHCHD3','CHCHD10','CHCHD2','CHCHD1'])]
xpiv = sel.pivot(index='zone', columns='gene', values='log2diff')
xpiv = xpiv.reindex(['IZ','RZ','GT','FZ'])
xpiv.plot(kind='bar', ax=ax, color={'CHCHD3':'#2C7FB8','CHCHD10':'#D95F02','CHCHD2':'#7570B3','CHCHD1':'#E7298A'})
ax.axhline(0, color='k', lw=0.8)
ax.set_ylabel('log2 mean diff vs control')
ax.set_title('G  Zone-level CHCHD shifts vs control', fontsize=11, fontweight='bold')
ax.legend(fontsize=8)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

# H: -log10p heatmap zones x genes
ax = fig.add_subplot(gs[2, 1])
lpiv = sel.pivot(index='zone', columns='gene', values='p').reindex(['IZ','RZ','GT','FZ'])
sns.heatmap(-np.log10(lpiv.clip(lower=1e-300)), cmap='YlOrRd', annot=True, fmt='.0f', annot_kws={'size': 7},
            cbar_kws={'label': '-log10(p)'}, ax=ax)
ax.set_title('H  Significance by zone', fontsize=11, fontweight='bold')

# I: CHCHD3 spatial correlation with fibroblast proportion scatter (MI)
ax = fig.add_subplot(gs[2, 2])
dd = mi.sample(3000, random_state=1)
sns.regplot(data=dd, x='ct_Fibroblast', y='CHCHD3', scatter_kws={'s': 6, 'alpha': 0.3}, line_kws={'color': '#B12A2A'}, ax=ax)
rr, pp = spearmanr(mi['CHCHD3'], mi['ct_Fibroblast'])
ax.set_xlabel('Fibroblast proportion (deconvolved)')
ax.set_ylabel('CHCHD3 log1p CP10K')
ax.set_title(f'I  CHCHD3 vs fibroblast (Spearman ρ={rr:.2f}, p={pp:.1e})', fontsize=10, fontweight='bold')

fig.suptitle('Figure 4  CHCHD family spatial architecture in human myocardial infarction (Kuppe et al. 2022, Visium)', fontsize=14, fontweight='bold', y=0.995)
out = BASE + r"\figures\fig4_spatial_kuppe.png"
fig.savefig(out, dpi=300, bbox_inches='tight')
plt.close(fig)
print("saved:", out)
