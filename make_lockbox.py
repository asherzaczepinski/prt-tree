# Builds data/lockbox2d.json: every two-D set in gagolews/clustering-data-v1 that is NOT among the 143 test sets.
# Nobody has looked at how any method does on these. They are scored once, at the very end (see DECISIONS.md).
# Same recipe as the 143 (merge/eval_fresh.js): labels0 with 0 = noise -> -1, 260 random points, each axis scaled to .05-.95.
# P/L = the 260-point version (same size as the 143); PF/LF = up to 5,000 points of the same set, for the bigger-set test.
import os, io, gzip, json, hashlib, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = "https://raw.githubusercontent.com/gagolews/clustering-data-v1/master"
SETS = {"fcps": ["target"], "graves": ["fuzzyx", "line", "parabolic", "ring", "ring_noisy", "ring_outliers", "zigzag", "zigzag_noisy", "zigzag_outliers"],
        "other": ["chameleon_t4_8k", "chameleon_t5_8k", "chameleon_t7_10k", "chameleon_t8_8k", "square"],
        "sipu": ["birch1", "birch2", "jain", "pathbased", "spiral", "worms_2"],
        "wut": ["circles", "cross", "graph", "isolation", "labirynth", "mk2", "mk3", "mk4", "olympic", "smile", "stripes", "trapped_lovers", "windows", "z1"]}
def get(u): return gzip.decompress(urllib.request.urlopen(u, timeout=60).read()).decode()
def scale(X): lo, hi = X.min(0), X.max(0); return np.round(.05 + .9 * (X - lo) / np.where(hi > lo, hi - lo, 1), 4)
have = {b["name"].lower() for b in json.load(open(os.path.join(HERE, "data/bench2d.json")))}; out = []
for bat, names in SETS.items():
    for nm in names:
        full = f"{bat}/{nm}"; assert full.lower() not in have, full
        X = np.loadtxt(io.StringIO(get(f"{RAW}/{bat}/{nm}.data.gz")), ndmin=2); y = np.loadtxt(io.StringIO(get(f"{RAW}/{bat}/{nm}.labels0.gz")), dtype=int) - 1
        if X.shape[1] != 2 or len(np.unique(y[y >= 0])) < 2: print("skip", full, X.shape); continue
        r = np.random.default_rng(int(hashlib.md5(full.encode()).hexdigest()[:8], 16)); idx = r.permutation(len(X))
        p, pf = idx[:260], idx[:5000]
        out.append(dict(name=full, batch="lockbox", P=scale(X[p]).tolist(), L=y[p].tolist(), PF=scale(X[pf]).tolist(), LF=y[pf].tolist(), N=len(X)))
        print(f"{full}: {len(X)} points, {len(np.unique(y[y >= 0]))} groups, noise {np.mean(y < 0):.0%}")
fn = os.path.join(HERE, "data/lockbox2d.json"); s = json.dumps(out); open(fn, "w").write(s)
print(len(out), "sets ->", fn, "sha256", hashlib.sha256(s.encode()).hexdigest()[:16])
