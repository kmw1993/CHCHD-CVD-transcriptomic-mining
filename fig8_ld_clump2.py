# LD clump v2: match by position+alleles
import gzip, pandas as pd, numpy as np, pickle

BASE = r"E:\CHCHD_CVD_IntMed\data\04_MR"
GENE_ID = {'CHCHD2':'ENSG00000106153','CHCHD3':'ENSG00000106554'}

targets = {}
for g in ['CHCHD2','CHCHD3']:
    for t in ['WB','AC']:
        df = pd.read_csv(f"{BASE}/eqtl_{t}_{g}.tsv", sep='\t', low_memory=False)
        df = df[df.gene_id == GENE_ID[g]].copy()
        s = df[(df.pvalue < 1e-4) & df.alt.notna()].copy()
        s['key'] = s.variant  # chr7_POS_REF_ALT already
        targets[(g,t)] = s
        print(g, t, "IVs p<1e-4:", len(s))

all_keys = {k for s in targets.values() for k in s.key}
print("union variants:", len(all_keys))

GT = {}
with gzip.open(BASE + "/LDref/chr7_1kg.vcf.gz", 'rt') as f:
    eur_idx = None
    for line in f:
        if line.startswith('##'): continue
        p = line.rstrip('\n').split('\t')
        if line.startswith('#CHROM'):
            samples = p[9:]
            eur = set(pd.read_csv(BASE + "/LDref/eur_samples.txt", sep='\t', header=None)[0])
            eur_idx = [i for i,s in enumerate(samples) if s in eur]
            continue
        pos = int(p[1]); ref, alt = p[3], p[4]
        if ',' in alt:  # multiallelic
            continue
        if not (54_000_000 < pos < 57_500_000 or 131_500_000 < pos < 134_000_000): continue
        key = f"chr7_{pos}_{ref}_{alt}"
        if key not in all_keys: continue
        vals = []
        for i in eur_idx:
            g = p[9+i]
            vals.append((0 if g[0]=='0' else 1) + (0 if g[2]=='0' else 1))
        arr = np.array(vals, dtype=np.float32)
        if arr.std() > 0 and arr.mean()/2 > 0.005:  # maf>0.5%
            GT[key] = arr
print("genotypes matched:", len(GT), "/", len(all_keys))

def clump(ivdf):
    ivdf = ivdf.sort_values('pvalue')
    kept = []
    for _, row in ivdf.iterrows():
        k = row.key
        if k not in GT: continue
        ok = True
        pos_k = int(k.split('_')[1])
        for kk in kept:
            pos_j = int(kk.split('_')[1])
            if abs(pos_k - pos_j) > 1_000_000: continue
            r = np.corrcoef(GT[k].astype(float), GT[kk].astype(float))[0,1]
            if r*r > 0.01: ok = False; break
        if ok: kept.append(k)
    return kept

with open(BASE + "/gt_cache.pkl", 'wb') as f:
    pickle.dump(GT, f)

for (g,t), s in targets.items():
    kept = clump(s)
    print(f"{g}-{t}: {len(s)} -> {len(kept)} independent")
    out = s[s.key.isin(kept)][['key','position','beta','se','pvalue','maf','alt','ref','an','ac']]
    out.to_csv(f"{BASE}/iv_{g}_{t}.csv", index=False)
