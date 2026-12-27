# Fig9: drug repurposing figure
import pandas as pd, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings; warnings.filterwarnings('ignore')

BASE = r"E:\CHCHD_CVD_IntMed"
fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)

# A: LINCS prerank top drug (prednisolone acetate) bar
ax = fig.add_subplot(gs[0, 0])
pr = pd.read_csv(BASE + r"\results\fig9\lincs_prerank_DCM.csv")
pr['drugname'] = pr['drug']
d = pr[['drug', 'NES', 'FDR q-val']].drop_duplicates('drug').sort_values('NES', ascending=False)
d = d.head(12)
cols = ['#2C7FB8' if f < 0.05 else '#b0c4d8' for f in d['FDR q-val']]
ax.barh(d.drug.str.replace('CPC004 ', '').str[:38], d.NES, color=cols)
ax.axvline(0, color='k', lw=0.8)
ax.invert_yaxis()
ax.set_xlabel('NES (LINCS prerank, restores CHCHD3/CHCHD10 module)')
ax.set_title('A  LINCS L1000 reversal candidates (DCM down-module)', fontsize=11, fontweight='bold')

# B: NR3C1 shape alignment
ax = fig.add_subplot(gs[0, 1])
al = pd.read_csv(BASE + r"\results\fig9\nr3c1_alignment_scores.csv").dropna().sort_values('dex_shape_sim', ascending=False)
cols = ['#D95F02' if s else '#b0c4d8' for s in al.steroid_scaffold]
ax.barh(al.drug, al.dex_shape_sim, color=cols)
ax.axvline(al[al.drug == 'dexamethasone'].dex_shape_sim.iloc[0], color='r', ls='--', lw=1, label='dexamethasone (GR agonist, reference)')
ax.invert_yaxis()
ax.set_xlabel('Shape similarity to GR ligand-binding pocket reference (dexamethasone, 1M2Z)')
ax.set_title('B  NR3C1 glucocorticoid receptor scaffold alignment', fontsize=11, fontweight='bold')
ax.legend(fontsize=8)

# C: lead genes of prednisolone acetate mapped on module
ax = fig.add_subplot(gs[1, 0])
lead = 'ARHGAP1;BDH2;TGFB2;OXA1L;HESX1;ARHGAP22;NTRK2;COPS7B;ASPN;LHFP;ZNF512B;BRE;CAPNS1;ABAT;NNT;APEH;ATXN2L'.split(';')
ax.axis('off')
txt = "Lead genes in prednisolone acetate response\n(17/39 CHCHD3 module genes, LINCS CPC004 HA1E 6H):\n\n" + \
      '  ' + '\n  '.join('; '.join(lead[i:i+3]) for i in range(0, len(lead), 3))
ax.text(0.05, 0.95, txt, fontsize=11, va='top', family='monospace')
ax.text(0.05, 0.30, (
    "Mechanistic rationale:\n"
    "• Glucocorticoid receptor (NR3C1) activation induces mitochondrial\n"
    "  gene programs and suppresses inflammatory fibrotic signaling\n"
    "  (TGFB2 down-regulation) - concordant with the CHCHD3-module\n"
    "  reversal direction.\n"
    "• prednisolone acetate NES=1.97, FDR=0.003 (prerank); steroid\n"
    "  scaffold shape-similarity to dexamethasone 0.507.\n"
    "• NNT (nicotinamide nucleotide transhydrogenase) and ABAT are\n"
    "  mitochondrial redox/GABA catabolism genes directly linked to\n"
    "  the CHCHD mitochondrial milieu."),
    fontsize=9.5, va='top', wrap=True)

# D: repurposing summary table
ax = fig.add_subplot(gs[1, 1])
ax.axis('off')
rows = [
 ['Candidate', 'Evidence', 'Direction', 'Safety note'],
 ['prednisolone acetate', 'LINCS FDR 0.003; GR scaffold 0.507', 'module-restoring', 'systemic GC side-effects; topical/ocular use'],
 ['eplerenone', 'MRA; GR-scaffold 0.502; HF indication', 'neutral/mod', 'approved for post-MI HF'],
 ['finerenone', 'non-steroidal MRA; CKD+CVD trials', 'neutral/mod', 'approved; cardiorenal benefit'],
 ['budesonide', 'GC scaffold 0.488; low systemic exposure', 'module-restoring', 'gut-targeted formulations'],
]
tbl = ax.table(cellText=rows[1:], colLabels=rows[0], loc='center', cellLoc='left', fontsize=8.5)
tbl.scale(1, 1.6)
ax.set_title('D  Repurposing shortlist with cardiac-safety framing', fontsize=11, fontweight='bold')
fig.suptitle('Figure 9  Therapeutic repurposing: LINCS reversal + glucocorticoid-receptor structural alignment', fontsize=14, fontweight='bold', y=0.98)
out = BASE + r"\figures\fig9_drugs.png"
fig.savefig(out, dpi=300, bbox_inches='tight')
plt.close(fig)
print("saved:", out)
