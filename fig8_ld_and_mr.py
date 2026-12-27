# Fig8: pure-python LD clumping + two-sample MR (GTEx eQTL -> HERMES HF)
# LD ref: 1kGP high-coverage GRCh38 chr7 VCF, EUR subset (503)
import gzip, os, math
import numpy as np, pandas as pd
from scipy import stats

BASE = r"E:\CHCHD_CVD_IntMed"
MR = os.path.join(BASE, "data", "04_MR")
VCF = os.path.join(MR, "LDref", "chr7_g38.vcf.gz")
EUR = [l.strip().split('\t')[0] for l in open(os.path.join(MR, "LDref", "eur_samples.txt")) if l.strip()]
print("EUR samples:", len(EUR), flush=True)

WINS = {'CHCHD3': (132780000, 133090000), 'CHCHD2': (55850000, 56350000)}

def load_genos():
    """Stream VCF; keep biallelic SNPs within windows; EUR dosages."""
    out = {}
    with gzip.open(VCF, 'rt') as f:
        samples = None
        for line in f:
            if line.startswith('##'): continue
            p = line.rstrip('\n').split('\t')
            if line.startswith('#CHROM'):
                samples = p[9:]
                sidx = {s: i for i, s in enumerate(samples)}
                keep = np.array([sidx[s] for s in EUR if s in sidx])
                continue
            pos = int(p[1])
            inwin = False
            for a, b in WINS.values():
                if a <= pos <= b: inwin = True; break
            if not inwin: continue
            ref, alts = p[3], p[4].split(',')
            if len(alts) > 1 or len(ref) > 1 or len(alts[0]) > 1: continue
            vals = [p[9:][i] for i in keep]
            # dosage: count of ALT allele
            def dose(v):
                g = v.split(':')[0]
                a = g.replace('|', '/').split('/')
                s = 0
                for x in a:
                    if x == '1': s += 1
                    elif x == '.' or x == '': return np.nan
                return float(s)
            dos = np.array([dose(v) for v in vals], dtype=np.float32)
            nm = np.isnan(dos).mean()
            if nm > 0.1: continue
            dos = np.where(np.isnan(dos), np.nanmean(dos), dos)
            maf = dos.mean()/2
            if maf < 0.005 or maf > 0.995: continue
            out[p[2]] = dict(pos=pos, ref=ref, alt=alts[0], dos=dos, maf=maf)
    return out

def clump_and_mr(tissue, gene, genos):
    iv = pd.read_csv(os.path.join(MR, "iv_inputs", f"harmonised_{tissue}_{gene}_HF.tsv"), sep='\t')
    iv = iv[(iv.p_e < 1e-5) & (iv.rsid.isin(genos.keys()))].copy()
    print(f"\n=== {tissue} {gene}: IV candidates (p_e<1e-5, in LD panel): {len(iv)}", flush=True)
    if len(iv) < 2:
        print("insufficient IVs"); return None
    keys = iv.rsid.tolist()
    # LD r2 among candidates
    ld = {}
    for i in range(len(keys)):
        gi = genos[keys[i]]['dos']
        gi_c = gi - gi.mean()
        for j in range(i+1, len(keys)):
            gj = genos[keys[j]]['dos']
            if abs(genos[keys[i]]['pos'] - genos[keys[j]]['pos']) > 1_000_000: continue
            gj_c = gj - gj.mean()
            den = math.sqrt((gi_c*gi_c).sum() * (gj_c*gj_c).sum())
            if den == 0: continue
            r = (gi_c*gj_c).sum()/den
            r2 = r*r
            if r2 > 0.01:
                ld[(keys[i], keys[j])] = r2
    # greedy clump by p_e
    iv = iv.sort_values('p_e')
    selected, tagged = [], {}
    for _, r0 in iv.iterrows():
        k = r0.rsid
        placed = False
        for s in selected:
            if tuple(sorted([k, s])) in ld:
                tagged[k] = s; placed = True; break
        if not placed: selected.append(k)
    S = iv[iv.rsid.isin(selected)].copy()
    print(f"after clumping: {len(S)} independent IVs (dropped {len(tagged)})")
    be, se_e = S.beta_e.values, S.se_e.values
    bo, se_o = S.beta_o.values, S.se_o.values
    res = []
    if len(S) == 1:
        est = bo[0]/be[0]; se = np.sqrt(se_o[0]**2/be[0]**2)
        res.append(('Wald_ratio', est, se, 2*stats.norm.sf(abs(est/se)), 1))
    else:
        ratio = bo/be; se_r = se_o/np.abs(be)
        w = 1/se_r**2
        est = (ratio*w).sum()/w.sum()
        se = np.sqrt(1/w.sum())
        res.append(('IVW_fixed', est, se, 2*stats.norm.sf(abs(est/se)), len(S)))
        Q = (w*(ratio-est)**2).sum(); df = len(S)-1
        pQ = stats.chi2.sf(Q, df)
        res.append(('CochranQ', Q, np.nan, pQ, df))
        tau2 = max(0, (Q-df)/w.sum())
        w2 = 1/(se_r**2 + tau2)
        est2 = (ratio*w2).sum()/w2.sum(); se2 = np.sqrt(1/w2.sum())
        res.append(('IVW_random', est2, se2, 2*stats.norm.sf(abs(est2/se2)), len(S)))
        if len(S) >= 3:
            X = np.column_stack([be, np.ones(len(S))])
            Xw = X*np.sqrt(w)[:, None]
            yw = ratio*np.sqrt(w)
            coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            resid = yw - Xw@coef
            s2 = (resid**2).sum()/(len(S)-2)
            cov = s2*np.linalg.pinv(Xw.T@Xw)
            slope, intc = coef
            res.append(('MR_Egger', slope, np.sqrt(cov[0,0]), 2*stats.norm.sf(abs(slope/np.sqrt(cov[0,0]))), len(S)))
            res.append(('Egger_intercept', intc, np.sqrt(cov[1,1]), 2*stats.norm.sf(abs(intc/np.sqrt(cov[1,1]))), len(S)))
            # weighted median
            o = np.argsort(w)[::-1]; cw = np.cumsum(w[o])/w.sum()
            k_ = np.searchsorted(cw, 0.5)
            est_wm = ratio[o][k_]
            lo = ratio[o][max(0, k_-1)]; hi = ratio[o][min(len(S)-1, k_+1)]
            res.append(('WeightedMedian', est_wm, (hi-lo)/2, np.nan, len(S)))
        # leave-one-out
        loo = []
        for i in range(len(S)):
            m = np.ones(len(S), bool); m[i] = False
            wi = 1/se_r[m]**2
            loo.append((S.rsid.iloc[i], float((ratio[m]*wi).sum()/wi.sum())))
        pd.DataFrame(loo, columns=['omitted', 'ivw_est']).to_csv(
            os.path.join(BASE, "results", "fig8", f"loo_{tissue}_{gene}.csv"), index=False)
    rdf = pd.DataFrame(res, columns=['method', 'est', 'se', 'p', 'n_iv'])
    rdf.insert(0, 'analysis', f"{tissue}_{gene}_HF")
    S[['rsid', 'position', 'beta_e', 'se_e', 'p_e', 'beta_o', 'se_o', 'p_o', 'ea']].to_csv(
        os.path.join(BASE, "results", "fig8", f"iv_final_{tissue}_{gene}.csv"), index=False)
    return rdf

if __name__ == '__main__':
    print("loading genotypes...", flush=True)
    genos = load_genos()
    print("variants kept:", len(genos), flush=True)
    os.makedirs(os.path.join(BASE, "results", "fig8"), exist_ok=True)
    allres = []
    for tissue in ['WB', 'AC']:
        for gene in ['CHCHD3', 'CHCHD2']:
            r = clump_and_mr(tissue, gene, genos)
            if r is not None: allres.append(r)
    if allres:
        out = pd.concat(allres, ignore_index=True)
        out.to_csv(os.path.join(BASE, "results", "fig8", "mr_main_results.csv"), index=False)
        print("\n", out.to_string(index=False))
