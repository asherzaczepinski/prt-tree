# Builds data/sealed2d.json: sealed batch 2 for Model C (rules in DECISIONS.md, written before this ran).
# Every labelled 2-D set in Barton's artificial folder + SIPU asymmetric/overlap/skewed/unbalance2 + ELKI mouse, minus the
# 143 dev and 32 lockbox sets (by name, and by fingerprint: 30%+ of a known set's 260 points found here after the same scaling).
# Same recipe as make_lockbox.py: noise -> -1, 260 random points, each axis scaled to .05-.95; PF/LF = up to 5,000 points.
# Pure Python (runs on the Mac). Prints only names, sizes and group counts: no method is run here.
import os, re, json, hashlib, random
H = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.expanduser("~/Desktop/Learning to Cluster/testsets2/raw")
def scale(X):
    lo = [min(p[d] for p in X) for d in (0, 1)]; hi = [max(p[d] for p in X) for d in (0, 1)]
    return [[round(.05 + .9 * (p[d] - lo[d]) / ((hi[d] - lo[d]) or 1), 4) for d in (0, 1)] for p in X]
def arff(fn):
    attrs, X, lab, data = [], [], [], False
    for ln in open(fn, errors="ignore"):
        s = ln.strip()
        if not s or s.startswith("%"): continue
        if s.lower().startswith("@attribute"): attrs.append(s.split(None, 2)[1:]); continue
        if s.lower().startswith("@data"): data = True; continue
        if data:
            v = [t.strip().strip("'\"") for t in s.split(",")]
            if len(v) != len(attrs): continue
            X.append(v[:-1]); lab.append(v[-1])
    if not attrs or "class" not in attrs[-1][0].lower() and "{" not in attrs[-1][1]: return None   # no label column
    if len(attrs) - 1 != 2: return None
    return [[float(a) for a in x] for x in X], lab
def sipu(nm):
    X = [[float(t) for t in ln.split()] for ln in open(f"{RAW}/sipu/{nm}.txt") if ln.strip()]
    L = open(f"{RAW}/sipu/{nm}.pa").read().split("---")[-1].split(); L = [t for t in L if t.strip("-").isdigit()]
    return X, L[-len(X):]
def elki(nm):
    X, L = [], []
    for ln in open(f"{RAW}/elki/{nm}.csv"):
        if ln.startswith("#") or not ln.strip(): continue
        t = re.split(r"[ ,;\t]+", ln.strip()); X.append([float(t[0]), float(t[1])]); L.append(t[-1])
    return X, L
cand = {}
for f in sorted(os.listdir(f"{RAW}/barton/artificial")):
    r = arff(f"{RAW}/barton/artificial/{f}")
    if r is None: print("skip (not 2-D or no labels):", f); continue
    cand["barton/" + f[:-5]] = r
for nm in ("asymmetric", "overlap", "skewed", "unbalance2"): cand["sipu/" + nm] = sipu(nm)
cand["elki/mouse"] = elki("mouse")
known = json.load(open(f"{H}/data/bench2d.json")) + json.load(open(f"{H}/data/lockbox2d.json"))
kn_names = {k["name"].split("/")[-1].lower() for k in known}
ALIAS = {"cluto-t4-8k": "chameleon_t4_8k", "cluto-t5-8k": "chameleon_t5_8k", "cluto-t7-10k": "chameleon_t7_10k", "cluto-t8-8k": "chameleon_t8_8k",
         "s-set1": "s1", "s-set2": "s2", "s-set3": "s3", "s-set4": "s4", "3-spiral": "spiral"}   # the same data under another name (point matching
         # misses some: copies differ by jitter / rounding / rescaling from a 260-point sample)
def nn_grid(S, g=.004):
    G = {}
    for i, (x, y) in enumerate(S): G.setdefault((int(x / g), int(y / g)), []).append(i)
    def nn(x, y):
        cx, cy, best = int(x / g), int(y / g), (9., -1)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for i in G.get((cx + a, cy + b), ()):
                    d = (S[i][0] - x) ** 2 + (S[i][1] - y) ** 2
                    if d < best[0]: best = (d, i)
        return best
    return nn
def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))]
def same_points(S, P):
    """share of the known set's points that land on a candidate point once the per-axis scale/shift is fitted
    (the dev sets were rescaled from their own 260-point sample, so the candidate's scaling can't be used directly)"""
    A = []
    for d in (0, 1):   # start: match the 2% and 98% points of each axis
        a = (q([p[d] for p in P], .98) - q([p[d] for p in P], .02)) / ((q([p[d] for p in S], .98) - q([p[d] for p in S], .02)) or 1)
        A.append([a, q([p[d] for p in P], .02) - a * q([p[d] for p in S], .02)])
    for it in range(6):   # refine: nearest-neighbour pairs, least squares per axis
        T = [[A[d][0] * p[d] + A[d][1] for d in (0, 1)] for p in S]; nn = nn_grid(T, .02 if it < 3 else .004)
        pr = [(P_, S[i]) for P_ in P for dd, i in [nn(*P_)] if i >= 0 and dd < (.02 if it < 3 else .004) ** 2]
        if len(pr) < 20: return 0.
        for d in (0, 1):
            xs, ys = [s_[d] for _, s_ in pr], [p_[d] for p_, _ in pr]; mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            vx = sum((x - mx) ** 2 for x in xs); a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx if vx else 1; A[d] = [a, my - a * mx]
    T = [[A[d][0] * p[d] + A[d][1] for d in (0, 1)] for p in S]; nn = nn_grid(T, .004)
    return sum(nn(*P_)[0] < .002 ** 2 for P_ in P) / len(P)
out = []
for full, (X, lab) in cand.items():
    nm = full.split("/")[-1].lower()
    noise = {l for l in set(lab) if l.lower() in ("noise", "-1", "outlier")}
    ids = sorted(set(lab) - noise); y = [-1 if l in noise else ids.index(l) for l in lab]
    if len(ids) < 2: print("skip (<2 groups):", full); continue
    if nm in kn_names or ALIAS.get(nm, "") in kn_names: print("skip (same name as a dev/lockbox set, or a known alias of one):", full); continue
    S = scale(X); dup = None
    for k in known:
        kg = len({v for v in k["L"] if v >= 0})
        if abs(kg - len(ids)) > 1: continue   # a copy has the same groups
        h_ = same_points(S, k["P"])
        if h_ >= .6: dup = (k["name"], round(h_, 2)); break
    if dup: print("skip (fingerprint matches", dup, "):", full); continue
    r = random.Random(int(hashlib.md5(full.encode()).hexdigest()[:8], 16)); idx = list(range(len(X))); r.shuffle(idx)
    p, pf = idx[:260], idx[:5000]
    out.append(dict(name=full, batch="sealed2", P=[S[i] for i in p], L=[y[i] for i in p], PF=[S[i] for i in pf], LF=[y[i] for i in pf], N=len(X)))
    print(f"KEEP {full}: {len(X)} points, {len(ids)} groups, noise {sum(v < 0 for v in y) / len(y):.0%}")
fn = f"{H}/data/sealed2d.json"; s = json.dumps(out); open(fn, "w").write(s)
print(len(out), "sets ->", fn, "sha256", hashlib.sha256(s.encode()).hexdigest()[:16])
