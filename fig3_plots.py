# Fig3 panels: (a) cell-type composition, (b) dotplot CHCHD x celltype x condition,
# (c) pseudobulk log2FC heatmap, (d) per-donor boxplot for hub genes
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.linewidth':0.8})

BASE = r"E:\CHCHD_CVD_IntMed"
mat = pd.read_csv(BASE + r"\results\fig3\chchd_celltype_matrix.csv")     # 7-donor annotated subset (DCM/Donor)
de  = pd.read_csv(BASE + r"\results\fig3\chchd_pseudobulk_DE_fullcohort.csv")
fam = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
cts = ['Cardiomyocytes','Endothelium','Pericyte_SMC','Fibroblasts','Macrophages','Monocytes','T_NK_B']
cts_m = [c for c in cts if c in de.celltype.unique()]

fig = plt.figure(figsize=(12, 9.5))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.32)

# ---- (a) dotplot: mean expr (size=pct expressing, color=log mean) from full matrix
ax = fig.add_subplot(gs[0,0])
# rebuild from full cohort: use de numbers only for FC; use matrix from annotated subset for pct
mv = mat.pivot_table(index='celltype', columns='gene', values='pct')
mv = mv.reindex(index=[c for c in cts_m if c in mv.index], columns=fam)
pv_mean = mat.pivot_table(index='celltype', columns='gene', values='mean_expr').reindex_like(mv)
for i, ct in enumerate(mv.index):
    for j, g in enumerate(fam):
        s = mv.iloc[i,j]; c = pv_mean.iloc[i,j]
        if np.isnan(s): continue
        ax.scatter(j, i, s=s*0.9, c=c, cmap='magma', vmin=0, vmax=8,
                   edgecolors='grey', linewidths=0.4)
ax.set_xticks(range(len(fam))); ax.set_xticklabels(fam, rotation=45, ha='right')
ax.set_yticks(range(len(mv.index))); ax.set_yticklabels(mv.index)
ax.invert_yaxis(); ax.set_title('a  CHCHD family expression across cardiac cell types', loc='left', fontweight='bold')
plt.colorbar(ax.collections[0], ax=ax, label='mean log1p CP10K', shrink=0.7)

# ---- (b) pseudobulk log2FC heatmap with significance stars
ax = fig.add_subplot(gs[0,1])
fc = de.pivot_table(index='celltype', columns='gene', values='log2FC').reindex(index=cts_m, columns=fam)
pv = de.pivot_table(index='celltype', columns='gene', values='padj').reindex_like(fc)
im = ax.imshow(fc.values, cmap='RdBu_r', vmin=-0.8, vmax=0.8, aspect='auto')
ax.set_xticks(range(len(fam))); ax.set_xticklabels(fam, rotation=45, ha='right')
ax.set_yticks(range(len(cts_m))); ax.set_yticklabels(cts_m)
for i in range(fc.shape[0]):
    for j in range(fc.shape[1]):
        p = pv.iloc[i,j]; f = fc.iloc[i,j]
        if np.isnan(p): continue
        star = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else ''
        if star: ax.text(j, i, star, ha='center', va='center', fontsize=7,
                         color='white' if abs(f)>0.45 else 'black')
ax.set_title('b  pseudobulk DCM vs Donor log2FC (18 vs 25 donors)', loc='left', fontweight='bold')
plt.colorbar(im, ax=ax, label='log2FC (DCM-Donor)', shrink=0.7)

# ---- (c,d) hub gene per-donor pseudobulk boxplots
from scipy.stats import mannwhitneyu
# recompute per-donor values for hubs
import gzip
for k,(gene, axpos) in enumerate([('CHCHD10', gs[1,0]), ('CHCHD3', gs[1,1])]):
    ax = fig.add_subplot(axpos)
    # aggregate from stored pseudobulk: recompute quickly from parquet
    pq = pd.read_parquet(BASE + r"\data\02_singlecell\GSE183852_target_genes.parquet")
    pq.columns = pq.columns.str.replace(r'-1$','',regex=True)
    donor = pd.Series(pq.columns).str.rsplit('_', n=1).str[0].values
    dmap = pd.read_csv(BASE + r"\data\02_singlecell\GSE183852_sample_disease_map.csv", index_col=0).iloc[:,0].to_dict()
    cond = pd.Series(donor).map(dmap).map({'Dilated cardiomyopathy':'DCM','Non-diseased':'Donor'}).values
    X = pq.T; X['__d']=donor; X['__c']=cond
    pb = X.groupby(['__d','__c'])[gene].sum()
    pbs = pb.groupby(level=0).transform(lambda s: s)
    lib = X.groupby('__d')[gene].transform('sum')
    tot = X[[gene]].sum(axis=1)
    # per-donor aggregate over all cells: log1p CP10K pooled
    agg = X.groupby(['__d','__c'])[gene].sum()
    n   = X.groupby(['__d','__c']).size()
    val = np.log1p(agg/n*50)
    d = pd.DataFrame({'val':val.values, 'cond':val.index.get_level_values(1)})
    a,b = d[d.cond=='DCM'].val, d[d.cond=='Donor'].val
    bp = ax.boxplot([b,a], tick_labels=['Donor','DCM'], widths=0.5, patch_artist=True,
                    medianprops=dict(color='black'))
    for patch,col in zip(bp['boxes'], ['#4daf4a','#e41a1c']): patch.set_facecolor(col); patch.set_alpha(.6)
    p = mannwhitneyu(a.dropna(), b.dropna()).pvalue
    ax.set_title(f"{'cd'[k]}  {gene}, pooled snRNA, DCM n={len(a)} vs Donor n={len(b)}  (P={p:.1e})",
                 loc='left', fontweight='bold', fontsize=9)
    ax.set_ylabel('log1p(mean counts/50 cells)')

fig.suptitle('Figure 3  Single-nucleus localization of CHCHD family in human heart (GSE183852)', y=0.98, fontsize=12, fontweight='bold')
fig.savefig(BASE + r"\figures\fig3_singlecell_chchd.png", dpi=300, bbox_inches='tight')
print("saved fig3")
