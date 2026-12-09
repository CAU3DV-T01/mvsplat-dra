import csv, sys, numpy as np
from collections import defaultdict
d = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    if r["variant"] not in ("base", "dra", "ulr"): continue
    d[(r["scene"], r["target"])][(r["variant"], r["region"])] = (int(r["n"]), float(r["sse"]))
def ps(n, s): return 10*np.log10(n/max(s,1e-10)) if n else np.nan
rows = []
for k, v in d.items():
    def reg(var, names):
        n = sum(v.get((var, x), (0, 0))[0] for x in names); s = sum(v.get((var, x), (0, 0))[1] for x in names)
        return n, s
    n_nl, sb = reg("base", ["nlcov", "lumcov"]); _, sd = reg("dra", ["nlcov", "lumcov"]); _, su = reg("ulr", ["nlcov", "lumcov"])
    nr, rb = reg("base", ["restcov"]); _, rd = reg("dra", ["restcov"])
    na, ab = reg("base", ["all"]); _, ad = reg("dra", ["all"])
    if n_nl < 2000: continue
    rows.append(dict(key=k, n=n_nl, nl_b=ps(n_nl, sb), nl_g=ps(n_nl, sd)-ps(n_nl, sb), nl_gu=ps(n_nl, su)-ps(n_nl, sb),
                     rest_g=ps(nr, rd)-ps(nr, rb), img_b=ps(na, ab), img_g=ps(na, ad)-ps(na, ab)))
print(len(rows), "targets with >=2000 covered NL+light px")
rows = [r for r in rows if r["nl_g"] >= 2 and r["nl_g"] - r["rest_g"] >= 1.5 and r["rest_g"] < 3]
print(len(rows), "NL-specific")
rows.sort(key=lambda r: -(r["nl_g"] - max(r["rest_g"], 0)) * np.sqrt(r["n"] / 5000))
seen = set()
print("scene:target  nlpx  nlPSNR_base  nl_gain(dra)  nl_gain(ulr)  rest_gain  img_base  img_gain")
c = 0
for r in rows:
    if r["key"][0] in seen: continue
    seen.add(r["key"][0])
    print(f"{r['key'][0]}:{r['key'][1]} {r['n']:6d} {r['nl_b']:6.2f} {r['nl_g']:+6.2f} {r['nl_gu']:+6.2f} {r['rest_g']:+6.2f} {r['img_b']:6.2f} {r['img_g']:+6.2f}")
    c += 1
    if c >= 40: break
