# Fig5 panels: (a) ORA bar DCM/ICM, (b) module GSEA enrichment curves, (c) NES summary
import pandas as pd, numpy as np, os, gzip
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})

BASE = r"E:\CHCHD_CVD_IntMed"
OUT = os.path.join(BASE, 'results', 'fig5')

# reload rank for curves
deg = pd.read_csv(BASE + r"\results\fig2\GSE116250_all_DEG.csv.gz")
co  = pd.read_csv(BASE + r"\results\fig2\coexpression_top100.csv")

fig = plt.figure(figsize=(12.5, 9))
gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)

# (a) top ORA terms DCM
ax = fig.add_subplot(gs[0,0])
ora = pd.read_csv(os.path.join(OUT, "ora_DCM_up.csv")).head(8)
lab = [t.split(' (GO')[0][:48] for t in ora.Term]
y = np.arange(len(ora))[::-1]
ax.barh(y, -np.log10(ora['Adjusted P-value']), color='#e41a1c', alpha=0.75)
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=7.5)
ax.axvline(-np.log10(0.05), ls='--', c='grey', lw=0.8)
ax.set_xlabel('-log10(adjusted P)')
ax.set_title('a  DCM upregulated GO/KEGG terms', loc='left', fontweight='bold')

# (b) top ORA terms ICM
ax = fig.add_subplot(gs[0,1])
ora = pd.read_csv(os.path.join(OUT, "ora_ICM_up.csv")).head(8)
lab = [t.split(' (GO')[0][:48] for t in ora.Term]
y = np.arange(len(ora))[::-1]
ax.barh(y, -np.log10(ora['Adjusted P-value']), color='#377eb8', alpha=0.75)
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=7.5)
ax.axvline(-np.log10(0.05), ls='--', c='grey', lw=0.8)
ax.set_xlabel('-log10(adjusted P)')
ax.set_title('b  ICM upregulated GO/KEGG terms', loc='left', fontweight='bold')

# (c)(d) module GSEA curves for DCM
def plot_curve(ax, grp, module, geneset, color):
    d = deg[deg.group==grp].drop_duplicates('gene').sort_values('p')
    rk = (-np.log10(d.p)*np.sign(d.log2FC)).values
    rnk = pd.Series(rk, index=d.gene.values)
    rnk = rnk[~rnk.index.duplicated()].sort_values(ascending=False)
    genes = set(geneset)
    hits = rnk.index.isin(genes)
    # running ES
    w = np.abs(rnk.values)
    Nh = hits.sum()
    Phit = np.cumsum(np.where(hits, w/Nw if (Nw:=w[hits].sum()) else 0, 0))
    Pmiss = np.cumsum(np.where(~hits, 1.0/(len(rnk)-Nh), 0))
    run = Phit - Pmiss
    x = np.arange(len(run))
    ax.plot(x, run, color=color, lw=1.2)
    ax.fill_between(x, 0, run, color=color, alpha=0.25)
    imax = np.argmax(np.abs(run))
    ax.annotate(f'ES={run[imax]:.2f}', (imax, run[imax]), fontsize=8, ha='center',
                va='bottom' if run[imax]>0 else 'top')
    # hit positions
    for hi in np.where(hits)[0]:
        ax.plot([hi,hi], [0, run[hi]], color=color, lw=0.3, alpha=0.4)
    ax.set_xlabel('rank in ordered list'); ax.set_ylabel('running ES')
    ax.set_title(grp + '  ' + module, loc='left', fontweight='bold', fontsize=9)

ax = fig.add_subplot(gs[1,0])
g3 = [g for g in co['CHCHD3'].dropna().unique() if not g.startswith('CHCHD')]
g10 = [g for g in co['CHCHD10'].dropna().unique() if not g.startswith('CHCHD')]
plot_curve(ax, 'DCM', 'CHCHD3 module', g3, '#e41a1c')
plot_curve(ax, 'DCM', 'CHCHD10 module', g10, '#984ea3')

ax = fig.add_subplot(gs[1,1])
plot_curve(ax, 'ICM', 'CHCHD3 module', g3, '#377eb8')
plot_curve(ax, 'ICM', 'CHCHD10 module', g10, '#ff7f00')

fig.suptitle('Figure 5  CHCHD co-expression modules and pathway enrichment in cardiomyopathy (GSE116250)', y=0.98, fontsize=12, fontweight='bold')
fig.savefig(BASE + r"\figures\fig5_enrichment.png", dpi=300, bbox_inches='tight')
print("saved fig5")
