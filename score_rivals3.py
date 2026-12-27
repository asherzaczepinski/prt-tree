# Scores the extra rivals (DECISIONS.md "Extra rivals"): pick each family's variant on dev, then PRT Tree's fixed scores vs each. Pure Python.
import json, random, re, os, glob
H = os.path.dirname(os.path.abspath(__file__)); O = f"{H}/out_rivals3"
def mean(a): return sum(a) / len(a)
def boot(d, groups=None, n=10000):
    r = random.Random(0); m = len(d)
    if groups is None: bs = sorted(mean([d[r.randrange(m)] for _ in range(m)]) for _ in range(n))
    else:
        G = list(groups.values()); bs = sorted(mean([d[i] for g in (G[r.randrange(len(G))] for _ in G) for i in g]) for _ in range(n))
    return mean(d), bs[int(.025 * n)], bs[int(.975 * n) - 1], sum(x > .01 for x in d), sum(x < -.01 for x in d)
def prt(files):
    acc = {}
    for f in files:
        for p in json.load(open(f))["per_set"]: acc.setdefault(p["name"], []).append(p["ari"])
    return {k: mean(v) for k, v in acc.items()}
def riv(fs):
    R = {}
    for f in fs:
        for r in json.load(open(f)): R[r["name"]] = r
    return R
dev = riv(sorted(glob.glob(f"{O}/dev_[0-9].json")))
keys = [k[4:] for k in next(iter(dev.values())) if k.startswith("ari_")]
devm = {k: mean([r["ari_" + k] for r in dev.values()]) for k in keys}
FAM = {"spectral (eigengap)": [k for k in keys if k.startswith("spec_")], "Genie + validity index": [k for k in keys if k.startswith("genie_")], "density peaks": [k for k in keys if k.startswith("dpc_")],
       "mean shift": ["meanshift"], "affinity propagation": ["affprop"], "OPTICS": ["optics"]}
print("== dev means of every variant ==")
for f, ks in FAM.items(): print(f"  {f:24s} " + "  ".join(f"{k} {devm[k]:.3f}" for k in sorted(ks, key=lambda k: -devm[k])))
CH = {f: max(ks, key=lambda k: devm[k]) for f, ks in FAM.items()}
print("chosen on dev:", CH)
BENCH = [("sealed2d", "Sealed batch 2 (30 sets, final model C)", [f"{H}/out_sealed2/results_C_sealc_s{s}_sealed.json" for s in range(4)], [f"{O}/sealed2d.json"]),
         ("sealed32d", "Sealed batch 3 (11 UMAP maps, C)", [f"{H}/out_sealed3b/results_C_sealc_s{s}_sealed3.json" for s in range(4)], [f"{O}/sealed32d.json"]),
         ("lockbox2d", "Sealed batch 1 (32 sets, earlier variant B)", [f"{H}/out_final/results_B_final_s{s}_lockbox.json" for s in range(3)], [f"{O}/lockbox2d.json"]),
         ("bench2d", "Development (143 sets, C; used to pick variants)", [f"{H}/out_sealed2/results_C_sealc_s{s}.json" for s in range(4)], sorted(glob.glob(f"{O}/dev_[0-9].json")))]
ALL = {"chosen": CH, "dev_means": devm}
for b, title, pf, rf in BENCH:
    P = prt(pf); R = riv(rf); names = sorted(P); fam = {}
    for i, n in enumerate(names): fam.setdefault(re.sub(r"\d+$", "", n.split("/")[1]) if "/" in n else n, []).append(i)
    print(f"\n== {title}: PRT Tree {mean([P[n] for n in names]):.3f} ==")
    rows = []
    for f, k in CH.items():
        d = [P[n] - R[n]["ari_" + k] for n in names]; c = boot(d); cf = boot(d, fam) if b == "sealed2d" else None
        rows.append(dict(family=f, key=k, score=mean([R[n]["ari_" + k] for n in names]), diff=c[:3], wl=c[3:], fam=cf[:3] if cf else None))
        print(f"  {f + ' (' + k + ')':40s} {rows[-1]['score']:.3f}  PRT minus {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] W-L {c[3]}-{c[4]}" + (f"  family [{cf[1]:+.3f}, {cf[2]:+.3f}]" if cf else ""))
    best_any = max(keys, key=lambda k: mean([R[n]["ari_" + k] for n in names]))
    print(f"  (best variant here in hindsight: {best_any} {mean([R[n]['ari_' + best_any] for n in names]):.3f})")
    ALL[b] = dict(prt=mean([P[n] for n in names]), rows=rows, hindsight=[best_any, mean([R[n]["ari_" + best_any] for n in names])])
s2 = ALL["sealed2d"]["rows"]; ok = all(r["diff"][1] > 0 for r in s2)
print("\nCLAIM 'beats every K-free method we tested' on sealed 2:", "HOLDS" if ok else "DOES NOT HOLD", [r["key"] for r in s2 if r["diff"][1] <= 0])
ALL["claim_holds"] = ok; json.dump(ALL, open(f"{O}/scored.json", "w"), indent=1)
