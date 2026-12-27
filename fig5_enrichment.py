# Fig5: ORA + GSEA for DCM/ICM DEGs; CHCHD module enrichment
import pandas as pd, numpy as np, os
import gseapy as gp
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')

BASE = r"E:\CHCHD_CVD_IntMed"
OUT = os.path.join(BASE, 'results', 'fig5')
deg = pd.read_csv(BASE + r"\results\fig2\GSE116250_all_DEG.csv.gz")
co  = pd.read_csv(BASE + r"\results\fig2\coexpression_top100.csv")
gs_chchd3 = [g for g in co['CHCHD3'].dropna().unique() if not g.startswith('CHCHD')]
gs_chchd10 = [g for g in co['CHCHD10'].dropna().unique() if not g.startswith('CHCHD')]

for grp in ['DCM','ICM']:
    d = deg[deg.group==grp]
    up = d[(d.log2FC>0.5)&(d.padj<0.05)].gene.drop_duplicates().tolist()
    try:
        enr = gp.enrichr(gene_list=up, gene_sets=['GO_Biological_Process_2023','KEGG_2021_Human'],
                         organism='human', outdir=None, cutoff=0.05)
        res = enr.results
        res.to_csv(os.path.join(OUT, f"ora_{grp}_up.csv"), index=False)
        print(f"== {grp} up ({len(up)} genes) top terms:")
        print(res.head(8)[['Term','Overlap','P-value','Adjusted P-value']].to_string(index=False))
    except Exception as e:
        print(grp, "enrichr failed:", e)

    d1 = d.drop_duplicates('gene').sort_values('p')
    rk = (-np.log10(d1.p) * np.sign(d1.log2FC)).values
    rnk = pd.Series(rk, index=d1.gene.values)
    rnk = rnk[~rnk.index.duplicated(keep='first')].sort_values(ascending=False)
    try:
        pre = gp.prerank(rnk=rnk, gene_sets={'CHCHD3_module': gs_chchd3, 'CHCHD10_module': gs_chchd10},
                         outdir=None, threads=2, seed=42, min_size=5, max_size=800, verbose=False)
        pre.res2d.to_csv(os.path.join(OUT, f"gsea_modules_{grp}.csv"), index=False)
        cols = [c for c in ['Name','Term','NES','NOM p-val','FDR q-val'] if c in pre.res2d.columns]
        print(f"-- {grp} module GSEA:")
        print(pre.res2d[cols].to_string(index=False))
    except Exception as e:
        print(grp, "prerank failed:", e)
