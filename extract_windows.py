# One-pass extraction of the two CHCHD windows from the multi-member gzip VCF
import zlib, time, os
p = r"E:\CHCHD_CVD_IntMed\data\04_MR\LDref\chr7_g38.vcf.gz"
outp = r"E:\CHCHD_CVD_IntMed\data\04_MR\LDref\windows_chchd.vcf"
WIN = [(55100000, 57100000), (131780000, 134090000)]

f = open(p, 'rb')
dec = zlib.decompressobj(31)
out = open(outp, 'w', encoding='utf-8')
CH = 1 << 22
tail = b''
nwrote = 0
nlines = 0
t0 = time.time()
eof_members = 0
while True:
    b = f.read(CH)
    if not b: break
    try:
        d = dec.decompress(b)
    except zlib.error:
        break
    while dec.eof:
        rest = dec.unused_data
        dec = zlib.decompressobj(31)
        if not rest:
            break
        try:
            d += dec.decompress(rest)
        except zlib.error:
            break
    if not d: continue
    data = tail + d
    lines = data.split(b'\n')
    tail = lines.pop()
    for ln in lines:
        i = ln.find(b'\t', 3)
        # chr7<tab>POS
        j = ln.find(b'\t')
        k = ln.find(b'\t', j+1)
        if k == -1: continue
        try:
            pos = int(ln[j+1:k])
        except ValueError:
            continue
        nlines += 1
        if any(a <= pos <= bb for a, bb in WIN):
            out.write(ln.decode('utf-8', errors='ignore') + '\n')
            nwrote += 1
            if nwrote % 200000 == 0:
                print(f"  wrote {nwrote}, raw lines {nlines}, {round(time.time()-t0,1)}s", flush=True)
print("raw data lines:", nlines, "window rows:", nwrote, "elapsed:", round(time.time()-t0,1))
out.close()
print("saved:", outp, os.path.getsize(outp))
