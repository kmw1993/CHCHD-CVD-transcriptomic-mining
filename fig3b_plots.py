# Fig3b: plaque scRNA (GSE159677) CHCHD family figure - cell-level DIS vs HEA
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

BASE = r"E:\CHCHD_CVD_IntMed"
de = pd.read_csv(BASE + r"\results\fig3\plaque_celllevel_DE.csv")
fam = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
cts = ['Endothelium','SMC_Pericyte','Fibroblast','Macrophage','Monocyte','T_NK','B']
piv = de.pivot_table(index='ct', columns='gene', values='log2FC').reindex(index=cts, columns=fam)
ppiv = de.pivot_table(index='ct', columns='gene', values='pval').reindex(index=cts, columns=fam)
npiv = de.pivot_table(index='ct', columns='gene', values='n_dis').reindex(index=cts, columns=fam)

fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.38, wspace=0.25)

# A: log2FC heatmap (diverging)
ax = fig.add_subplot(gs[0, 0])
norm = TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=2.8)
sns.heatmap(piv, cmap='RdBu_r', center=0, norm=norm, annot=True, fmt='.2f',
            annot_kws={'size': 8}, cbar_kws={'label': 'log2 mean diff (DIS - HEA)'}, ax=ax)
ax.set_title('A  CHCHD family: plaque (DIS) vs healthy intima (HEA)\nper-cell mean difference', fontsize=12, fontweight='bold')
ax.set_ylabel(''); ax.set_xlabel('')

# B: -log10 p heatmap
ax = fig.add_subplot(gs[0, 1])
lp = -np.log10(ppiv.clip(lower=1e-300))
sns.heatmap(lp, cmap='YlOrRd', annot=True, fmt='.0f', annot_kws={'size': 8},
            cbar_kws={'label': '-log10(p)  [MWU, per-cell]'}, ax=ax)
ax.set_title('B  Statistical significance (-log10 p)\nn_dis per cell type: ' +
             ', '.join(f"{c}={int(npiv.loc[c].dropna().iloc[0])}" for c in cts if npiv.loc[c].dropna().size), fontsize=11, fontweight='bold')
ax.set_ylabel(''); ax.set_xlabel('')

# C: boxplots for top hits
cells = pd.read_parquet(BASE + r"\data\02_singlecell\GSE159677_chchd_cells.parquet")
ax = fig.add_subplot(gs[1, :])
hits = [('Fibroblast','CHCHD10'), ('Endothelium','CHCHD10'), ('Macrophage','CHCHD2'),
        ('Fibroblast','CHCHD2'), ('Macrophage','CHCHD1'), ('Endothelium','CHCHD1'),
        ('Fibroblast','CHCHD5'), ('Macrophage','CHCHD6'), ('SMC_Pericyte','CHCHD10'),
        ('Macrophage','CHCHD3')]
rows = []
for ct, g in hits:
    sub = cells[cells.ct == ct]
    for cond, lab in [('HEA','HEA'), ('DIS','DIS')]:
        v = sub[sub.cond == cond][g].values
        for x in v: rows.append(dict(pair=f"{ct}|{g}", cond=lab, expr=x))
bd = pd.DataFrame(rows)
order = bd[bd.cond=='HEA'].groupby('pair').expr.mean().sort_values().index.tolist()
palette = {'HEA': '#4C9BD4', 'DIS': '#D44C5E'}
ax = sns.boxplot(data=bd, x='pair', y='expr', hue='cond', order=order, palette=palette,
                 fliersize=0.5, linewidth=0.7, ax=ax)
ax.set_yscale('symlog', linthresh=0.01)
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha='right', fontsize=8)
ax.set_xlabel(''); ax.set_ylabel('log1p CP10K (symlog)')
ax.set_title('C  Top CHCHD hits across cell types: plaque (DIS) vs healthy (HEA), per-cell', fontsize=12, fontweight='bold')
ax.legend(title='')
fig.suptitle('Figure 3b  CHCHD family in carotid atherosclerosis single-cell atlas (GSE159677)', fontsize=14, fontweight='bold', y=0.99)
out = BASE + r"\figures\fig3b_plaque_chchd.png"
fig.savefig(out, dpi=300, bbox_inches='tight')
plt.close(fig)
print("saved:", out)
