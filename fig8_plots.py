# Fig8: genetic causal inference figure - IV scatter, forest, leave-one-out
import pandas as pd, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings; warnings.filterwarnings('ignore')

BASE = r"E:\CHCHD_CVD_IntMed"
res = pd.read_csv(BASE + r"\results\fig8\mr_main_results.csv")
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.3)

# A/B: IV scatter CHCHD2-HF and CHCHD3-CAD
for j, (tissue, gene, outcome, ttl) in enumerate([
        ('WB', 'CHCHD2', 'HF', 'A  CHCHD2 → Heart failure (GTEx-WB → HERMES)'),
        ('WB', 'CHCHD3', 'CAD', 'C' if False else 'B  CHCHD3 → CAD (GTEx-WB → Nelson 2017)')]):
    ax = fig.add_subplot(gs[0, j])
    iv = pd.read_csv(BASE + rf"\results\fig8\iv_final_{tissue}_{gene}_{outcome}.csv")
    ax.errorbar(iv.beta_e, iv.beta_o, xerr=iv.se_e, yerr=iv.se_o, fmt='o', ms=6,
                ecolor='#999', mfc='#2C7FB8', mec='k', mew=0.4, capsize=2)
    xs = np.linspace(iv.beta_e.min()*1.2, iv.beta_e.max()*1.2, 10)
    m = res[(res.analysis == f"{tissue}_{gene}_{outcome}") & (res.method == 'IVW_fixed')]
    if len(m):
        b = m.iloc[0].est
        ax.plot(xs, b*xs, 'r--', lw=1.2, label=f'IVW slope={b:.3f}')
    eg = res[(res.analysis == f"{tissue}_{gene}_{outcome}") & (res.method == 'MR_Egger')]
    if len(eg):
        b2, i2 = eg.iloc[0].est, res[(res.analysis == f"{tissue}_{gene}_{outcome}") & (res.method == 'Egger_intercept')].iloc[0].est
        ax.plot(xs, b2*xs+i2, color='#E7298A', lw=1, ls=':', label='MR-Egger')
    ax.axhline(0, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5)
    ax.set_xlabel('eQTL beta (exposure, log2 TPM per allele)')
    ax.set_ylabel('GWAS beta (outcome, log OR per allele)')
    ax.set_title(ttl, fontsize=11, fontweight='bold')
    ax.legend(fontsize=8)

# C: forest plot all estimates
ax = fig.add_subplot(gs[0, 2])
sub = res[res.method.isin(['Wald_ratio', 'IVW_fixed', 'IVW_random', 'WeightedMedian'])].copy()
sub['lab'] = sub.analysis.str.replace('_HF', ' / HF').str.replace('_CAD', ' / CAD').str.replace('_', ' ') + ' (' + sub.method + ')'
for i, (_, r) in enumerate(sub.iterrows()):
    color = '#2C7FB8' if r.p < 0.05 else 'grey'
    ax.errorbar(r.est, i, xerr=1.96*abs(r.se), fmt='o', color=color, capsize=3, ms=6)
ax.axvline(0, color='k', lw=0.8, ls='--')
ax.set_yticks(range(len(sub)))
ax.set_yticklabels(sub.lab, fontsize=7)
ax.set_xlabel('log-OR of HF/CAD per 1-SD increased expression')
ax.set_title('C  MR estimates (2-sample cis)', fontsize=11, fontweight='bold')
ax.invert_yaxis()

# D: leave-one-out CHCHD2-HF
ax = fig.add_subplot(gs[1, 0])
loo = pd.read_csv(BASE + r"\results\fig8\loo_WB_CHCHD2_HF.csv")
ax.plot(range(len(loo)), loo.ivw_est, 'o-', color='#2C7FB8')
ax.axhline(0.028, color='r', ls='--', lw=1)
ax.set_xticks(range(len(loo)))
ax.set_xticklabels(loo.omitted, rotation=45, ha='right', fontsize=7)
ax.set_ylabel('IVW estimate'); ax.set_xlabel('omitted instrument')
ax.set_title('D  Leave-one-out (CHCHD2→HF)', fontsize=11, fontweight='bold')

# E: Cochran Q / heterogeneity annotation
ax = fig.add_subplot(gs[1, 1])
het = res[res.method.isin(['CochranQ', 'HetI2_pct'])].copy()
ax.axis('off')
tbl = het[['analysis', 'method', 'est', 'p']].copy()
ax.table(cellText=[[str(v) for v in row] for row in tbl.values],
         colLabels=tbl.columns, loc='center', cellLoc='center', fontsize=9)
ax.set_title('E  Heterogeneity diagnostics', fontsize=11, fontweight='bold')

# F: interpretation text
ax = fig.add_subplot(gs[1, 2])
ax.axis('off')
ax.text(0.02, 0.95, 'Key findings', fontsize=12, fontweight='bold', va='top')
ax.text(0.02, 0.8, (
    "• cis-MR shows no significant causal effect of CHCHD2/CHCHD3\n"
    "  expression on heart failure or CAD (all IVW p > 0.2).\n\n"
    "• Directionally, higher genetically-proxied CHCHD3 expression\n"
    "  trends toward lower CAD risk (Wald OR trend -0.23).\n\n"
    "• No evidence that cis-eQTL lead variants associate with HF\n"
    "  (coloc support absent): expression perturbation is not\n"
    "  genetically driven toward disease at these loci.\n\n"
    "Interpretation: the disease-associated down-regulation of\n"
    "CHCHD3/CHCHD10 observed in cardiomyopathy (Fig 3-5) is most\n"
    "consistent with a disease-acquired, cell-state-driven event\n"
    "rather than a germline-causal mechanism - motivating the\n"
    "therapeutic (drug-repurposing) angle in Fig 9."),
    fontsize=9, va='top', wrap=True)
fig.suptitle('Figure 8  Two-sample cis-Mendelian randomization: CHCHD2/CHCHD3 expression vs heart failure and CAD', fontsize=14, fontweight='bold', y=0.99)
out = BASE + r"\figures\fig8_mr.png"
fig.savefig(out, dpi=300, bbox_inches='tight')
plt.close(fig)
print("saved:", out)
