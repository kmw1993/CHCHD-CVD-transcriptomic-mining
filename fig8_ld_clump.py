# Fig8 step1: read 1000G EUR genotypes for candidate SNPs, LD-clump (r2>0.01 window 10Mb→ standard 1Mb), pick lead SNP per block
import gzip, pandas as pd, numpy as np

BASE = r"E:\CHCHD_CVD_IntMed\data\04_MR"
LDREF = BASE + r"\LDref\chr7_1kg.vcf.gz"
eur = set(pd.read_csv(BASE + r"\LDref\eur_samples.txt", sep='\t', header=None)[0])

# candidate IVs: union of all eQTL tables' top variants (p<1e-5)
eq = {}
for g in ['CHCHD2','CHCHD3']:
    for t in ['WB','AC']:
        df = pd.read_csv(f"{BASE}\eqtl_{t}_{g}.tsv", sep='\t', low_memory=False)
        df = df[df.gene_id == ('ENSG00000106153' if g=='CHCHD2' else 'ENSG00000106554')]
        eq[(g,t)] = df
        print(g, t, "n eQTL rows:", len(df), "| nominal p<1e-5:", (df.pvalue<1e-4).sum())

targets = {}
for (g,t), df in eq.items():
    s = df[df.pvalue < 1e-4].copy()
    s['rsid'] = s.rsid.fillna(s.variant)
    targets[(g,t)] = s[['rsid','position','beta','se','pvalue','maf','alt','ref']]
    print(f"IVs {g}-{t}: {len(s)}")

all_rsid = sorted({r for s in targets.values() for r in s.rsid})
all_pos = sorted({int(p) for s in targets.values() for p in s.position.dropna()})
print("union variants:", len(all_rsid), "pos span:", all_pos[0], all_pos[-1])

# read genotypes for union variants only
want = set(all_rsid) | {'chr7_%d_%s_%s' % () for _ in []}
GT = {}
POS = {}
ALT = {}
with gzip.open(LDREF, 'rt') as f:
    samples = None
    for line in f:
        if line.startswith('##'): continue
        p = line.rstrip('\n').split('\t')
        if line.startswith('#CHROM'):
            samples = p[9:]; keep_idx = [i for i,s in enumerate(samples) if s in eur]
            continue
        rs = p[2]; pos = int(p[1])
        if not (54_000_000 < pos < 57_500_000 or 131_500_000 < pos < 134_000_000): continue
        if rs in want:
            alt = p[4]; ref = p[3]
            g = p[9:]
            vals = []
            for i in keep_idx:
                v = g[i].split('|')
                vals.append(sum(int(x) for x in v if x in '012'))
            arr = np.array(vals, dtype=np.float32)
            if arr.std() > 0:
                GT[rs] = arr; POS[rs] = pos; ALT[rs] = (ref, alt)
print("genotypes loaded:", len(GT))

# LD clumping: for each (gene,tissue) IV list, greedy pick by pval, remove r2>0.01 within 10Mb
def clump(ivdf, label):
    ivdf = ivdf.sort_values('pvalue')
    kept = []
    for _, row in ivdf.iterrows():
        rs = row.rsid
        if rs not in GT:
            continue
        ok = True
        for k in kept:
            if abs(POS[rs]-POS[k]) > 10_000_000: continue
            a, b = GT[rs].astype(float), GT[k].astype(float)
            r = np.corrcoef(a, b)[0,1]
            if r*r > 0.01: ok = False; break
        if ok: kept.append(rs)
    print(f"{label}: {len(ivdf)} IVs -> {len(kept)} independent (r2<=0.01)")
    return kept

clumped = {}
for (g,t), s in targets.items():
    kept = clump(s, f"{g}-{t}")
    clumped[(g,t)] = s[s.rsid.isin(kept)]
    out = s[s.rsid.isin(kept)][['rsid','position','beta','se','pvalue','maf','alt','ref']]
    out.to_csv(f"{BASE}\iv_{g}_{t}.csv", index=False)

import pickle
with open(BASE + r"\gt_cache.pkl",'wb') as f:
    pickle.dump({'GT':{k:v for k,v in GT.items()}, 'POS':POS, 'ALT':ALT}, f)
print("saved IV tables + genotype cache")
