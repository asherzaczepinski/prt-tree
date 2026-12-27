# Scores the head-to-head (DECISIONS.md "Head-to-head"): PRT Tree's fixed labels vs the rivals run by job_rivals.sh. Pure Python.
import json, random, re, os, sys
H = os.path.dirname(os.path.abspath(__file__)); O = f"{H}/out_rivals"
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
BENCH = [("sealed2d", "Sealed batch 2 (30 sets, PRT Tree = final model, 4 trainings)", [f"{H}/out_sealed2/results_C_sealc_s{s}_sealed.json" for s in range(4)], f"{H}/out_sealed2/baselines_sealed.json"),
         ("bench2d", "Development (143 sets, same 4 trainings)", [f"{H}/out_sealed2/results_C_sealc_s{s}.json" for s in range(4)], f"{H}/out_sealed2/baselines.json"),
         ("lockbox2d", "Sealed batch 1 (32 sets, earlier variant B, 3 trainings)", [f"{H}/out_final/results_B_final_s{s}_lockbox.json" for s in range(3)], f"{H}/out_final/baselines_lockbox.json")]
LBL = [("tabauto", "TabClustPFN (auto K)"), ("cpfnhard", "Cluster-PFN hard (auto K)"), ("cpfneasy", "Cluster-PFN easy (auto K)"), ("spectral", "Self-tuning spectral (eigengap K)"),
       ("hdbdbcv", "HDBSCAN, min size by DBCV"), ("kmsil60", "k-means + silhouette"), ("hdbscan5", "HDBSCAN (min size 5)"),
       ("tabtrueK", "TabClustPFN TOLD K (ceiling)"), ("cpfnhardtrueK", "Cluster-PFN hard TOLD K (ceiling)"), ("hdbbest", "HDBSCAN best min size by labels (ceiling)"), ("genietrueK", "Genie TOLD K (ceiling)")]
ALL = {}
for b, title, pf, bf in BENCH:
    if not os.path.exists(f"{O}/tab_{b}.json"): continue
    P = prt(pf); R = {}
    for f in (bf, f"{O}/tab_{b}.json", f"{O}/cpfn_{b}.json", f"{O}/classic_{b}.json"):
        for r in json.load(open(f)): R.setdefault(r["name"], {}).update({k: v for k, v in r.items() if k.startswith("ari_")})
    names = sorted(P); fam = {}
    for i, n in enumerate(names): fam.setdefault(re.sub(r"\d+$", "", n.split("/")[1]) if "/" in n else n, []).append(i)
    print(f"\n== {title}: PRT Tree {mean([P[n] for n in names]):.3f} ==")
    rows = []
    for k, lbl in LBL:
        if "ari_" + k not in R[names[0]]: continue
        d = [P[n] - R[n]["ari_" + k] for n in names]; c = boot(d); cf = boot(d, fam) if b == "sealed2d" else None
        rows.append(dict(key=k, label=lbl, score=mean([R[n]["ari_" + k] for n in names]), diff=c[:3], wl=c[3:], fam=cf[:3] if cf else None))
        print(f"  {lbl:42s} {rows[-1]['score']:.3f}  PRT minus {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] W-L {c[3]}-{c[4]}" + (f"  family [{cf[1]:+.3f}, {cf[2]:+.3f}]" if cf else ""))
    if b == "bench2d":
        for lab, sel in (("real", [n for n in names if not n.startswith("synth")]), ("real K>=10", [n for n in names if not n.startswith("synth") and R[n].get("ari_tabauto") is not None and json.load(open(f"{O}/tab_{b}.json"))[0] and False])): pass
        real = [n for n in names if not n.startswith("synth")]
        print(f"  real 103: PRT {mean([P[n] for n in real]):.3f} | " + " | ".join(f"{k} {mean([R[n]['ari_' + k] for n in real]):.3f}" for k in ("tabauto", "cpfnhard", "spectral", "hdbdbcv")))
    ALL[b] = dict(title=title, prt=mean([P[n] for n in names]), rows=rows, n=len(names))
json.dump(ALL, open(f"{O}/scored.json", "w"), indent=1)
