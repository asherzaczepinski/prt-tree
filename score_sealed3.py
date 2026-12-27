# Scores sealed batch 3 attempt 2 once, under the pre-registered rule (DECISIONS.md). Pure Python (runs on the Mac).
import json, random
O = "out_sealed3b"; SEEN = {"openml/isolet", "openml/internet_firewall"}
def boot(d, n=10000, seed=0):
    r = random.Random(seed); m = len(d); s = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(n)); return s[int(.025 * n)], s[int(.975 * n)]
def load(full):
    suf = "_sealed3full" if full else "_sealed3"
    C = [{p["name"]: p for p in json.load(open(f"{O}/results_C_sealc_s{s}{suf}.json"))["per_set"]} for s in range(4)]
    names = list(C[0]); prt = {k: sum(c[k]["ari"] for c in C) / 4 for k in names}; K = {k: C[0][k]["k_true"] for k in names}
    R = {k: {} for k in names}
    for r in json.load(open(f"{O}/baselines{suf}.json")):
        for t in ("kmsil60", "geniesil", "hdbscan5", "gmmbic", "wardsil", "kmsil10", "genietrueK"): R[r["name"]][t] = r["ari_" + t]
    if not full:
        for f, keys in (("classic", ("spectral", "hdbdbcv", "hdbbest")), ("tab", ("tabauto", "tabtrueK")), ("cpfn", ("cpfnhard", "cpfneasy", "cpfnhardtrueK", "cpfneasytrueK"))):
            for r in json.load(open(f"{O}/{f}_sealed32d.json")):
                for t in keys: R[r["name"]][t] = r["ari_" + t]
    return names, prt, K, R
out = {}
for full in (False, True):
    names, prt, K, R = load(full); tag = "full" if full else "260"
    for sub, sel in (("all", names), ("K>=10", [k for k in names if K[k] >= 10]), ("K<10", [k for k in names if K[k] < 10]), ("unseen", [k for k in names if k not in SEEN])):
        if not sel: continue
        line = {"n": len(sel), "prt": round(sum(prt[k] for k in sel) / len(sel), 3)}
        for t in sorted(R[sel[0]]):
            d = [prt[k] - R[k][t] for k in sel]; lo, hi = boot(d)
            line[t] = dict(score=round(sum(R[k][t] for k in sel) / len(sel), 3), diff=round(sum(d) / len(d), 3), ci=[round(lo, 3), round(hi, 3)], wl=f"{sum(x > 0 for x in d)}-{sum(x < 0 for x in d)}")
        out[f"{tag} {sub}"] = line
        print(f"\n== {tag} {sub}: n={len(sel)}  PRT Tree {line['prt']}")
        for t in R[sel[0]]:
            v = line[t]; print(f"   {t:14s} {v['score']:.3f}   PRT minus it {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  W-L {v['wl']}")
    if not full:
        print("\nper set (260):"); [print(f"   {k:32s} K={K[k]:2d}  PRT {prt[k]:.3f}  kmsil {R[k]['kmsil60']:.3f}  genie {R[k]['geniesil']:.3f}  hdb-dbcv {R[k]['hdbdbcv']:.3f}  tab {R[k]['tabauto']:.3f}") for k in names]
a = out["260 all"]; win = all(a[t]["ci"][0] > 0 for t in ("kmsil60", "geniesil"))
print("\nRULE:", "WIN" if win else "NOT A WIN", f"(vs k-means+sil CI {a['kmsil60']['ci']}, vs Genie+sil CI {a['geniesil']['ci']})")
out["rule"] = "WIN" if win else "NOT A WIN"; json.dump(out, open(f"{O}/scored.json", "w"), indent=1)
