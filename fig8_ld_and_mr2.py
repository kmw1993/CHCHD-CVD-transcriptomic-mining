# Fig8 MR v2: LD clumping from extracted window VCF + full MR statistics
import os, math
import numpy as np, pandas as pd
from scipy import stats

BASE = r"E:\CHCHD_CVD_IntMed"
MR = os.path.join(BASE, "data", "04_MR")
VCFW = os.path.join(MR, "LDref", "windows_chchd.vcf")

eur = [l.strip().split('\t')[0] for l in open(os.path.join(MR, "LDref", "eur_samples.txt")) if l.strip()]
all_samples = open(os.path.join(MR, "LDref", "chrom_line.txt")).read().split('\t')[9:]
eidx = [i for i, s in enumerate(all_samples) if s in set(eur)]
print("EUR subset:", len(eidx), flush=True)

def dose(v):
    g = v.split(':')[0]
    a = g.replace('|', '/').split('/')
    s = 0
    for x in a:
        if x == '1': s += 1
        elif x == '.': return np.nan
    return float(s)

genos = {}
with open(VCFW) as f:
    for line in f:
        p = line.rstrip('\n').split('\t')
        pos = int(p[1]); ref, alts = p[3], p[4].split(',')
        rsid = p[2]
        if len(alts) > 1 or len(ref) > 1 or len(alts[0]) > 1: continue
        vals = [p[9 + i] for i in eidx]
        dos = np.array([dose(v) for v in vals], dtype=np.float32)
        nm = np.isnan(dos).mean()
        if nm > 0.1: continue
        dos = np.where(np.isnan(dos), np.nanmean(dos), dos)
        maf = dos.mean() / 2
        if maf < 0.005 or maf > 0.995: continue
        genos[rsid] = dict(pos=pos, ref=ref, alt=alts[0], dos=dos, maf=maf)
        genos[f"{pos}:{ref}:{alts[0]}"] = genos[rsid]
print("usable variants in windows:", len(genos), flush=True)

def clump_and_mr(tissue, gene, genos, outcome="HF"):
    iv = pd.read_csv(os.path.join(MR, "iv_inputs", f"harmonised_{tissue}_{gene}_{outcome}.tsv"), sep='\t')
    iv['ldkey'] = iv.position.astype(str) + ':' + iv.ref_e.astype(str) + ':' + iv.alt_e.astype(str)
    thr = 1e-5 if tissue == 'WB' else 5e-4
    iv = iv[(iv.p_e < thr) & (iv.ldkey.isin(genos.keys()))].copy()
    print(f"\n=== {tissue} {gene}: IV candidates (p_e<{thr:g}, LD panel): {len(iv)}", flush=True)
    if len(iv) < 2:
        print("insufficient IVs"); return None
    keys = iv.ldkey.tolist()
    ld = {}
    for i in range(len(keys)):
        gi = genos[keys[i]]['dos']; gi_c = gi - gi.mean()
        for j in range(i + 1, len(keys)):
            gj = genos[keys[j]]['dos']; gj_c = gj - gj.mean()
            den = math.sqrt((gi_c * gi_c).sum() * (gj_c * gj_c).sum())
            if den == 0: continue
            r2 = ((gi_c * gj_c).sum() / den) ** 2
            if r2 > 0.01: ld[(keys[i], keys[j])] = r2
    iv = iv.sort_values('p_e')
    selected, tagged = [], {}
    for _, r0 in iv.iterrows():
        k = r0.ldkey
        if any(tuple(sorted([k, s])) in ld for s in selected):
            tagged[k] = True
        else:
            selected.append(k)
    S = iv[iv.ldkey.isin(selected)].copy()
    print(f"independent IVs after LD clumping (r2<=0.01, 1Mb): {len(S)}")
    be, se_e = S.beta_e.values, S.se_e.values
    bo, se_o = S.beta_o.values, S.se_o.values
    res = []
    if len(S) == 1:
        est = bo[0] / be[0]; se = np.sqrt(se_o[0] ** 2 / be[0] ** 2)
        res.append(('Wald_ratio', est, se, 2 * stats.norm.sf(abs(est / se)), 1))
    else:
        ratio = bo / be; se_r = se_o / np.abs(be)
        w = 1 / se_r ** 2
        est = (ratio * w).sum() / w.sum(); se = np.sqrt(1 / w.sum())
        res.append(('IVW_fixed', est, se, 2 * stats.norm.sf(abs(est / se)), len(S)))
        Q = (w * (ratio - est) ** 2).sum(); dfq = len(S) - 1
        res.append(('CochranQ', Q, np.nan, stats.chi2.sf(Q, dfq), dfq))
        res.append(('HetI2_pct', max(0, (Q - dfq) / Q * 100), np.nan, np.nan, dfq))
        tau2 = max(0, (Q - dfq) / w.sum())
        w2 = 1 / (se_r ** 2 + tau2)
        est2 = (ratio * w2).sum() / w2.sum(); se2 = np.sqrt(1 / w2.sum())
        res.append(('IVW_random', est2, se2, 2 * stats.norm.sf(abs(est2 / se2)), len(S)))
        if len(S) >= 3:
            X = np.column_stack([be, np.ones(len(S))])
            Xw = X * np.sqrt(w)[:, None]; yw = ratio * np.sqrt(w)
            coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            resid = yw - Xw @ coef
            s2 = (resid ** 2).sum() / (len(S) - 2)
            cov = s2 * np.linalg.pinv(Xw.T @ Xw)
            slope, intc = coef
            res.append(('MR_Egger', slope, np.sqrt(cov[0, 0]), 2 * stats.norm.sf(abs(slope / np.sqrt(cov[0, 0]))), len(S)))
            res.append(('Egger_intercept', intc, np.sqrt(cov[1, 1]), 2 * stats.norm.sf(abs(intc / np.sqrt(cov[1, 1]))), len(S)))
            o = np.argsort(w)[::-1]; cw = np.cumsum(w[o]) / w.sum()
            k_ = np.searchsorted(cw, 0.5)
            lo, hi = ratio[o][max(0, k_ - 1)], ratio[o][min(len(S) - 1, k_ + 1)]
            res.append(('WeightedMedian', ratio[o][k_], (hi - lo) / 2, np.nan, len(S)))
        loo = []
        for i in range(len(S)):
            m = np.ones(len(S), bool); m[i] = False
            wi = 1 / se_r[m] ** 2
            loo.append((S.rsid.iloc[i], float((ratio[m] * wi).sum() / wi.sum())))
        pd.DataFrame(loo, columns=['omitted', 'ivw_est']).to_csv(
            os.path.join(BASE, "results", "fig8", f"loo_{tissue}_{gene}_{outcome}.csv"), index=False)
    rdf = pd.DataFrame(res, columns=['method', 'est', 'se', 'p', 'n_iv'])
    rdf.insert(0, 'analysis', f"{tissue}_{gene}_{outcome}")
    S[[c for c in ['rsid','position','beta_e','se_e','p_e','beta_o','se_o','p_o','ea'] if c in S.columns]].to_csv(
        os.path.join(BASE, "results", "fig8", f"iv_final_{tissue}_{gene}_{outcome}.csv"), index=False)
    return rdf

if __name__ == '__main__':
    os.makedirs(os.path.join(BASE, "results", "fig8"), exist_ok=True)
    allres = []
    for outcome in ['HF', 'CAD']:
        for tissue in ['WB', 'AC']:
            for gene in ['CHCHD3', 'CHCHD2']:
                r = clump_and_mr(tissue, gene, genos, outcome)
                if r is not None: allres.append(r)
    out = pd.concat(allres, ignore_index=True)
    out.to_csv(os.path.join(BASE, "results", "fig8", "mr_main_results.csv"), index=False)
    print("\n", out.to_string(index=False))
