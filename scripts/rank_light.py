import csv, sys, math
rows = []
for r in csv.DictReader(open(sys.argv[1])):
    f = {k: (float(v) if v not in ("", "nan") else math.nan) for k, v in r.items() if k not in ("case", "box")}
    f["case"], f["box"] = r["case"], r["box"]
    rows.append(f)
print(len(rows), "targets")
for r in rows:
    r["zg"], r["rg"], r["bg"], r["ig"] = r["zone_d"] - r["zone_b"], r["rest_d"] - r["rest_b"], r["box_d"] - r["box_b"], r["img_d"] - r["img_b"]
def show(r): return f"{r['case']:22s} zpx {int(r['zone_px']):6d} img {r['img_b']:.2f}{r['ig']:+.2f} zone {r['zone_b']:.2f}{r['zg']:+.2f} rest {r['rg']:+.2f} box {r['box_b']:.2f}->{r['box_d']:.2f} ({r['bg']:+.2f}) score {r['box_score']:.4f}"
for r in rows:
    if r["case"].startswith("56f35362"): print("REF", show(r))
ok = [r for r in rows if r["zone_px"] >= 500 and r["bg"] >= 3 and r["rg"] < 4 and r["zg"] >= r["rg"] and r["box_score"] >= 0.012]
print(len(ok), "pass")
ok.sort(key=lambda r: -r["box_score"])
seen, out = set(), []
for r in ok:
    k = r["case"].split(":")[0]
    if k in seen: continue
    seen.add(k); out.append(r)
for i, r in enumerate(out[:int(sys.argv[2])]): print(i, show(r))
open(sys.argv[3], "w").write("\n".join(r["case"] for r in out[:int(sys.argv[2])]) + "\n")
