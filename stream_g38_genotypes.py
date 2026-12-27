# Stream-read GRCh38 1kGP chr7 VCF, keep EUR genotypes in CHCHD windows only
import urllib.request, ssl, gzip, io, pickle, pandas as pd, numpy as np

BASE = r"E:\CHCHD_CVD_IntMed\data\04_MR"
URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/1kGP_high_coverage_Illumina.chr7.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"

# EUR samples (2504 phase3 panel) — 1kGP 3202 uses same sample names
eur = set(pd.read_csv(BASE + "/LDref/eur_samples.txt", sep='\t', header=None)[0])

GT = {}
ctx = ssl.create_default_context()
req = urllib.request.Request(URL)
resp = urllib.request.urlopen(req, context=ctx, timeout=60, )
gz = gzip.GzipFile(fileobj=resp)
keep_idx = None
n_lines = 0
for raw in io.TextIOWrapper(gz, encoding='ascii', errors='replace'):
    n_lines += 1
    if raw.startswith('##'): continue
    p = raw.rstrip('\n').split('\t')
    if raw.startswith('#CHROM'):
        samples = p[9:]
        keep_idx = np.array([i for i, s in enumerate(samples) if s in eur])
        print("total samples:", len(samples), "EUR:", len(keep_idx), flush=True)
        continue
    pos = int(p[1])
    if not (54_000_000 < pos < 57_500_000 or 131_500_000 < pos < 134_000_000): continue
    alt = p[4]
    if ',' in alt or len(alt) > 5: continue
    ref = p[3]
    if len(ref) > 5: continue
    g = p[9:]
    vals = []
    for i in keep_idx:
        v = g[i].split('|')[0:2]
        vals.append(int(v[0] == '1') + int(v[1] == '1'))
    arr = np.array(vals, dtype=np.float32)
    if arr.std() > 0 and 0.005 < arr.mean()/2 < 0.995:
        GT[f"chr7_{pos}_{ref}_{alt}"] = arr
    if n_lines % 200000 == 0:
        print(f"line {n_lines}, kept {len(GT)}", flush=True)

print("done. variants kept:", len(GT))
with open(BASE + "/gt_cache_g38.pkl", "wb") as f:
    pickle.dump(GT, f)
