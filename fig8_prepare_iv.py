# Prepare harmonized IV tables: GTEx eQTL (exposure) x HERMES/Nelson CAD (outcome)
# Merge by rsID; align effect alleles; output IV candidate lists for clumping after LD ref ready
import pandas as pd, numpy as np, os
BASE = r"E:\CHCHD_CVD_IntMed\data\04_MR"
OUT = os.path.join(BASE, "iv_inputs")
os.makedirs(OUT, exist_ok=True)

gtex = {f.replace('eqtl_','').replace('.tsv',''): pd.read_csv(os.path.join(BASE,f), sep='\t')
        for f in ['eqtl_WB_CHCHD2.tsv','eqtl_WB_CHCHD3.tsv','eqtl_AC_CHCHD2.tsv','eqtl_AC_CHCHD3.tsv']}
hermes = pd.read_csv(os.path.join(BASE,'HERMES_chr7_two_windows.tsv'), sep='\t')

# Outcome: HERMES HF
h = hermes.rename(columns={'rsID':'rsid','A1_beta':'beta_o','A1':'a1_o','A2':'a2_o','se':'se_o','pval':'p_o'})[
    ['rsid','a1_o','a2_o','beta_o','se_o','p_o','N_case','N_total']].copy()
h = h[h.rsid.notna() & (h.rsid!='.')]

for name, g in gtex.items():
    g = g.rename(columns={'rsid':'rsid','beta':'beta_e','alt':'alt_e','ref':'ref_e','se':'se_e','pvalue':'p_e','maf':'maf_e'})
    m = g[['rsid','alt_e','ref_e','beta_e','se_e','p_e','maf_e','position','chromosome']].merge(
        h, on='rsid', how='inner')
    # harmonise: outcome A1 must equal eQTL alt
    keep = []
    for _, r in m.iterrows():
        a1, a2, ae, re_ = str(r.a1_o).upper(), str(r.a2_o).upper(), str(r.alt_e).upper(), str(r.ref_e).upper()
        if a1 == ae and a2 == re_: keep.append(1)       # aligned
        elif a1 == re_ and a2 == ae: keep.append(-1)    # flip outcome beta
        else: keep.append(0)
    m['flip'] = keep
    m = m[m.flip != 0].copy()
    m.loc[m.flip == -1, 'beta_o'] = -m.loc[m.flip == -1, 'beta_o']
    m['ea'] = m.alt_e
    n0 = len(m)
    # drop MAF<0.01 or huge SE
    m = m[(m.maf_e >= 0.01) & (m.se_e > 0) & (m.se_o > 0) & m.p_e.notna() & m.p_o.notna()]
    # proxy: also require outcome N_case for power
    m.to_csv(os.path.join(OUT, f"harmonised_{name}_HF.tsv"), sep='\t', index=False)
    print(f"{name}: raw {len(g)}, merged {n0}, harmonised {len(m)}")
