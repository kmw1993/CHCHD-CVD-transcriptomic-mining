"""Fetch GTEx v8 median TPM for the 8 protein-coding CHCHD family members (HGNC-official)."""
import requests, time, pandas as pd

GENES = ['CHCHD1','CHCHD2','CHCHD3','CHCHD4','CHCHD5','CHCHD6','CHCHD7','CHCHD10']
# 注: CHCHD8 (HGNC曾用名) = COA4; CHCHD9 不存在于HGNC现行符号 → 家族=8成员

gid_map = {}
for sym in GENES:
    for attempt in range(3):
        try:
            r = requests.get(f'https://gtexportal.org/api/v2/reference/gene?geneId={sym}', timeout=30).json()
            gid_map[sym] = r['data'][0]['gencodeId']; break
        except Exception: time.sleep(3)
    time.sleep(0.4)
print('gencodeIds:', gid_map, flush=True)

r = requests.get('https://gtexportal.org/api/v2/dataset/tissueSiteDetail?pageSize=100&datasetId=gtex_v8', timeout=30).json()
tis = [t['tissueSiteDetailId'] for t in r['data']]
print('tissues:', len(tis), flush=True)

rows = []
for sym in GENES:
    gid = gid_map[sym]
    for t in tis:
        url = (f'https://gtexportal.org/api/v2/expression/medianGeneExpression'
               f'?gencodeId={gid}&tissueSiteDetailId={t}&datasetId=gtex_v8')
        med = None
        for attempt in range(3):
            try:
                d = requests.get(url, timeout=30).json().get('data', [])
                med = d[0]['median'] if d else None
                break
            except Exception:
                time.sleep(2 + attempt * 3)
        rows.append((sym, t, med))
    print(sym, 'done', flush=True)
    time.sleep(1)

df = pd.DataFrame(rows, columns=['gene','tissue','median_tpm'])
df.to_csv(r'E:\CHCHD_CVD_IntMed\results\fig1\gtex_median_tpm.csv', index=False)
print('saved', df['median_tpm'].notna().sum(), 'of', len(df), 'values')
