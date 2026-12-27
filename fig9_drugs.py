# Fig9: drug repositioning via LINCS L1000 Chem_Pert up/down gmt, dual-direction rank
import pandas as pd, numpy as np
from scipy.stats import hypergeom
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})

BASE = r"E:\CHCHD_CVD_IntMed"
REF = BASE + r"\data\00_reference"

def load_gmt(p):
    sets = {}
    for line in open(p, encoding='utf-8', errors='replace'):
        parts = line.rstrip('\n').split('\t')
        name = parts[0]
        genes = [g for g in parts[2:] if g]
        if len(genes) >= 10:
            sets[name] = set(genes)
    return sets

down_lib = load_gmt(REF + r"\LINCS_down.gmt")  # genes DOWN after drug
up_lib   = load_gmt(REF + r"\LINCS_up.gmt")    # genes UP after drug
print("down sets:", len(down_lib), "up sets:", len(up_lib))

deg = pd.read_csv(BASE + r"\results\fig2\GSE116250_all_DEG.csv.gz")
d = deg[deg.group=='DCM']
up_genes = set(d[(d.log2FC>0.5)&(d.padj<0.05)].gene.drop_duplicates())
dn_genes = set(d[(d.log2FC<-0.5)&(d.padj<0.05)].gene.drop_duplicates())
print("DCM up:", len(up_genes), "down:", len(dn_genes))

def ora(query, lib):
    rows = []
    bg = set()
    for s in lib.values(): bg |= s
    N = len(bg)
    for name, genes in lib.items():
        k = len(query & genes)
        if k < 3: continue
        K = len(genes); n = len(query)
        p = hypergeom.sf(k-1, N, K, n)
        rows.append((name, k, K, p))
    return pd.DataFrame(rows, columns=['set','k','K','p'])

# reversal: drug downregulates DCM-up genes AND upregulates DCM-down genes
r_rev1 = ora(up_genes, down_lib)   # drug lowers DCM-elevated genes
r_rev2 = ora(dn_genes, up_lib)     # drug raises DCM-reduced genes
r_rev1['p_bh'] = r_rev1.p.values; r_rev2['p_bh'] = r_rev2.p.values
for df in (r_rev1, r_rev2):
    o = np.argsort(df.p.values); n = len(df)
    q = np.minimum.accumulate((df.p.values[o]*n/np.arange(1,n+1))[::-1])[::-1]
    df['q'] = np.clip(q,0,1)
    rest = df.set.str.split(' ', n=2).str[2]
    df['drug'] = rest.str.rsplit('-', n=2).str[1].str.strip()
    df['cpc_cell'] = df.set.str.split(' ', n=2).str[:2].str.join(' ')
    df['time'] = rest.str.rsplit('-', n=2).str[0]

def rank_table(r1, r2, tag):
    g1 = r1.groupby('drug').agg(bestP1=('p','min'), nsets1=('set','count')).reset_index()
    g2 = r2.groupby('drug').agg(bestP2=('p','min'), nsets2=('set','count')).reset_index()
    m = g1.merge(g2, on='drug', how='outer').fillna({'bestP1':1,'bestP2':1,'nsets1':0,'nsets2':0})
    m['score'] = -np.log10(m.bestP1) + -np.log10(m.bestP2)
    m['combo_n'] = m.nsets1 + m.nsets2
    m = m.sort_values(['score','combo_n'], ascending=False)
    return m

rank = rank_table(r_rev1, r_rev2, 'reversal')
rank.to_csv(BASE + r"\results\fig9\drug_reversal_ranked.csv", index=False)
print("\nTop 15 dual-direction reversal drugs:")
print(rank.head(15).to_string(index=False))
print("\nTop reversal by single direction (downregulates DCM-up):")
print(r_rev1.sort_values('p').head(8)[['drug','cell','k','K','p','q']].to_string(index=False))
