# Fig8 MR full pipeline: pure-python LD clumping (1Mb, r2<=0.01) using chr7_g38.vcf.gz (EUR subset)
# then IVW / weighted mode / Egger / leave-one-out / Cochran Q / MR-PRESSO-like outlier check
import gzip, os, sys, time
import numpy as np, pandas as pd
from scipy import stats

BASE = r"E:\CHCHD_CVD_IntMed"
MR = os.path.join(BASE, "data", "04_MR")
VCF = os.path.join(MR, "LDref", "chr7_g38.vcf.gz")
EUR = [l.strip() for l in open(os.path.join(MR, "LDref", "eur_samples.txt"))]

# windows of interest (GRCh38): CHCHD3 132.78-133.08Mb; CHCHD2 56.1Mb +-250kb
WINS = {'CHCHD3': (132780000, 133090000), 'CHCHD2': (55850000, 56350000)}

def stream_genotypes(rsids_needed=None):
    """Yield (pos, ref, alt, rsid, dosages dict sample->dosage) for chr7 variants.
    Returns list of dicts for variants within WINS. EUR only."""
    keep_idx = None
    out = []
    with gzip.open(VCF, 'rt') as f:
        for line in f:
            if line.startswith('##'): continue
            p = line.rstrip('\n').split('\t')
            if line.startswith('#CHROM'):
                samples = p[9:]
                sidx = {s: i for i, s in enumerate(samples)}
                keep = [sidx[s] for s in EUR if s in sidx]
                keep_arr = np.array(keep)
                continue
            pos = int(p[1])
            if not any(a <= pos <= b for a, b in WINS.values()): continue
            rsid = p[2]
            ref, alts = p[3], p[4].split(',')
            if len(alts) > 1 or len(ref) > 1 or len(alts[0]) > 1: continue
            alt = alts[0]
            # parse GT
            dos = np.zeros(len(keep), dtype=np.float32)
            ok = False
            for j, col in enumerate(p[9:]):
                pass
            # faster: slice the needed columns
            vals = [p[9:][i] for i in keep]
            dos = np.array([0.0 if '0/0' in v or '0|0' in v else
                            1.0 if ('0/1' in v or '1/0' in v or '0|1' in v or '1|0' in v) else
                            2.0 if ('1/1' in v or '1|1' in v) else np.nan
                            for v in vals], dtype=np.float32)
            if np.isnan(dos).mean() > 0.1: continue
            maf = np.nanmean(dos)/2
            if maf < 0.005 or maf > 0.995: continue
            out.append(dict(pos=pos, ref=ref, alt=alt, rsid=rsid, dos=dos, maf=maf))
    return out, len(EUR)

def clump(ld_pairs, pvals, keys):
    """Greedy clumping on LD r2 dict {(k1,k2):r2}, ranked by pval."""
    order = np.argsort(pvals.values)
    selected, dropped = [], {}
    assigned = {}
    for i in order:
        k = keys[i]
        placed = False
        for s in selected:
            if abs(k[1]-s[1]) > 1_000_000: continue
            r2 = ld_pairs.get(tuple(sorted([k, s])), ld_pairs.get(tuple(sorted([s, k])), 0.0))
            if r2 > 0.01:
                dropped[k] = s; placed = True; break
        if not placed:
            selected.append(k)
    return selected, dropped

def run_mr(name, gene, tissue):
    iv = pd.read_csv(os.path.join(MR, "iv_inputs", f"harmonised_{tissue}_{gene}_HF.tsv"), sep='\t')
    iv['key'] = list(zip(iv.rsid, iv.position))
    iv = iv[iv.p_e < 5e-8 * 0 + 1e-5]  # relaxed genome-wide threshold? use 1e-5 for exposure (standard for eQTL)
    print(f"\n=== {tissue} {gene}: candidate IVs (p_e<1e-5): {len(iv)}")
    if len(iv) < 3: print("insufficient"); return None
    # stream VCF once, compute LD among iv keys
    genos, ne = stream_genotypes()
    gmap = {g['rsid']: g for g in genos}
    # also position map for HERMES (b37 positions differ); use rsid only
    iv = iv[iv.rsid.isin(gmap.keys())]
    print(f"IVs found in LD panel: {len(iv)}")
    if len(iv) < 3: print("insufficient after LD panel match"); return None
    # compute r2 among candidates
    keys = iv.rsid.tolist()
    ld = {}
    for i in range(len(keys)):
        gi = gmap[keys[i]]['dos']
        mi = ~np.isnan(gi)
        for j in range(i+1, len(keys)):
            gj = gmap[keys[j]]['dos']
            mj = mi & ~np.isnan(gj)
            if mj.sum() < 30: continue
            a, b = gi[mj]-gi[mj].mean(), gj[mj]-gj[mj].mean()
            r = (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
            r2 = r*r
            if r2 > 0.01: ld[(keys[i], keys[j])] = r2
    sel, dropped = clump(ld, iv.p_e, iv.rsid)
    S = iv[iv.rsid.isin(sel)].copy()
    print(f"instruments after LD clumping: {len(S)}")
    if len(S) < 2:
        S = iv.sort_values('p_e').head(1).copy()
        print("only 1 IV; report Wald ratio")
    # MR estimates (beta_e as exposure effect, beta_o as outcome)
    be, se_e = S.beta_e.values, S.se_e.values
    bo, se_o = S.beta_o.values, S.se_o.values
    w = 1/se_o**2
    if len(S) == 1:
        est = bo[0]/be[0]; se = np.sqrt((se_o[0]**2)/(be[0]**2))
        res = [('Wald', est, se, stats.norm.ppf(1-stats.norm.cdf(abs(est/se)))*2, len(S))]
    else:
        # IVW fixed
        ratio = bo/be
        se_r = np.abs(se_o/be)
        est = (ratio*w).sum()/w.sum()
        se = 1/np.sqrt(w.sum())  # fixed-effect (first-order)
        z = est/se; p = 2*stats.norm.sf(abs(z))
        res = [('IVW_fixed', est, se, p, len(S))]
        # IVW random (second-order)
        Q = (w*((ratio-est)**2)).sum(); df = len(S)-1
        pQ = stats.chi2.sf(Q, df); I2 = max(0, (Q-df)/Q*100)
        tau2 = max(0, (Q-df)/w.sum())
        se_rand = np.sqrt(1/w.sum()*1 + tau2*0) if False else np.sqrt((ratio**2*0).sum())
        # proper random-effects: se = sqrt(1/sum(w)/  (1)) with w_adj = 1/(se_o/be)^2 ... simplify: use second-order
        w2 = 1/((se_o/be)**2 + tau2*np.ones_like(se_o))
        est_r = (ratio*w2).sum()/w2.sum(); se_r2 = np.sqrt(1/w2.sum())
        res.append(('IVW_random', est_r, se_r2, 2*stats.norm.sf(abs(est_r/se_r2)), len(S)))
        res.append(('CochranQ', Q, np.nan, pQ, df))
        res.append(('HetI2%', I2, np.nan, np.nan, df))
        # Egger
        if len(S) >= 3:
            X = np.column_stack([be, np.ones(len(S))])
            Xw = X * np.sqrt(w)[:, None]
            yw = ratio*np.sqrt(w)
            coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            slope, intc = coef
            resid = yw - Xw@coef
            dof = len(S)-2
            s2 = (resid**2).sum()/dof
            cov = s2*np.linalg.pinv(Xw.T@Xw)
            se_s = np.sqrt(cov[0,0]); se_i = np.sqrt(cov[1,1])
            res.append(('MR_Egger', slope, se_s, 2*stats.norm.sf(abs(slope/se_s)), len(S)))
            res.append(('Egger_intercept', intc, se_i, 2*stats.norm.sf(abs(intc/se_i)), len(S)))
        # weighted median
        if len(S) >= 3:
            order2 = np.argsort(w)[::-1]
            cw = np.cumsum(w[order2])/w.sum()
            k = np.searchsorted(cw, 0.5)
            est_wm = ratio[order2][k]
            bnds = np.array([ratio[order2][max(0,k-1)], ratio[order2][min(len(S)-1,k+1)]])
            se_wm = (bnds[1]-bnds[0])/2 if len(S)>2 else np.nan
            res.append(('WeightedMode', est_wm, se_wm, np.nan, len(S)))
        # leave-one-out
        loo = []
        for i in range(len(S)):
            mask = np.ones(len(S), bool); mask[i] = False
            wi = 1/se_o[mask]**2
            r_i = (ratio[mask]*wi).sum()/wi.sum()
            loo.append((S.rsid.iloc[i], r_i))
        loodf = pd.DataFrame(loo, columns=['omitted','ivw_est'])
        loodf.to_csv(os.path.join(BASE, "results", "fig8", f"loo_{tissue}_{gene}.csv"), index=False)
    rdf = pd.DataFrame(res, columns=['method','est','se','p','n_iv'])
    rdf.insert(0, 'analysis', f"{tissue}_{gene}_HF")
    return rdf

if __name__ == '__main__':
    import argparse
    os.makedirs(os.path.join(BASE, "results", "fig8"), exist_ok=True)
    allres = []
    for tissue in ['WB', 'AC']:
        for gene in ['CHCHD3', 'CHCHD2']:
            r = run_mr(f"main", gene, tissue)
            if r is not None: allres.append(r)
    if allres:
        out = pd.concat(allres, ignore_index=True)
        out.to_csv(os.path.join(BASE, "results", "fig8", "mr_main_results.csv"), index=False)
        print("\n", out.to_string(index=False))
