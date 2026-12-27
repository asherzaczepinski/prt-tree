# Builds data/sealed32d.json: sealed batch 3 (rules in DECISIONS.md "Sealed batch 3", written before this ran). Runs on Vast.
# Part A: UMAP maps of labelled OpenML datasets never touched by Learning to Cluster. Part B: real 2-D OpenML datasets.
# Prints only names, sizes, group counts and keep/drop: no scores.
import os, re, json, hashlib, random, sys, time, warnings
import numpy as np, requests
warnings.filterwarnings("ignore")
H = os.path.dirname(os.path.abspath(__file__))
EX = json.load(open(f"{H}/data/ltc_exclude.json")); EXID = set(EX["ids"])
KNOWN = {b["name"].split("/")[-1].lower() for f in ("bench2d", "lockbox2d", "sealed2d") for b in json.load(open(f"{H}/data/{f}.json"))}
BAD = re.compile(r"^bng|bng\(|fri_c|randomrbf|hyperplane|^sea[_(]|agrawal|stagger|^led[-_]|waveform|synthetic|tabclustpfn", re.I)   # generator-made sets
def qlist():
    out, off = [], 0
    while True:
        r = requests.get(f"https://www.openml.org/api/v1/json/data/list/status/active/limit/5000/offset/{off}", timeout=120)
        if r.status_code != 200: break
        d = r.json()["data"]["dataset"]; out += d; off += 5000
        if len(d) < 5000: break
    return out
def q(d, k):
    for x in d.get("quality", []):
        if x["name"] == k: return float(x["value"])
    return -1
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
import genieclust, umap
def scale(X):
    lo, hi = X.min(0), X.max(0); return np.round(.05 + .9 * (X - lo) / np.where(hi > lo, hi - lo, 1), 4)
def load(d, cap):
    # Dec 27 fix (attempt 2): sklearn 1.9's pandas ARFF reader crashes (TypeError) on number-named categories and refuses
    # sparse ARFF (ValueError); fall back to the liac-arff reader, which returns plain (or sparse) numeric arrays.
    try: b = fetch_openml(data_id=d["did"], as_frame=True, parser="auto"); X = b.data.select_dtypes("number").to_numpy(float)
    except (TypeError, ValueError): b = fetch_openml(data_id=d["did"], as_frame=False, parser="liac-arff"); X = b.data
    y = np.asarray(b.target).astype(str)
    r = np.random.default_rng(int(hashlib.md5(d["name"].encode()).hexdigest()[:8], 16))
    if hasattr(X, "toarray"): idx = r.permutation(X.shape[0])[:cap]; X, y = X[idx].toarray().astype(float), y[idx]   # sparse: sample rows first
    else:
        X = np.asarray(X, float); keep = np.isfinite(X).all(1); X, y = X[keep], y[keep]; idx = r.permutation(len(X))[:cap]; X, y = X[idx], y[idx]
    return X, np.unique(y, return_inverse=True)[1]
def ceiling(P, y):
    k = len(set(y)); g = genieclust.Genie(n_clusters=k).fit_predict(P); m = KMeans(k, n_init=4, random_state=0).fit_predict(P)
    return max(ari(y, g), ari(y, m))
def one(job):
    # One candidate -> (kept set or None, log line). Runs in a worker; the keep order below stays id order, as pre-registered.
    part, d, cap = job
    try:
        t0 = time.time(); X, y = load(d, cap)
        if len(set(y)) < 2 or len(X) < 200: return None, f"DROP (too small) {d['name']}"
        if part == "umap":
            X = X[:, X.std(0) > 0]; Z = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(StandardScaler().fit_transform(X))
        else: Z = X
        S = scale(Z); name = f"openml/{d['name']}"
        r = random.Random(int(hashlib.md5(name.encode()).hexdigest()[:8], 16)); idx = list(range(len(S))); r.shuffle(idx); p = idx[:260]
        c = ceiling(S[p], y[p])
        if not (.3 <= c <= .95): return None, f"DROP (filter) {name}"
        return (dict(name=name, batch="sealed3", kind=part, did=d["did"], P=S[p].tolist(), L=y[p].tolist(), PF=S[idx].tolist(), LF=y[idx].tolist(), N=len(S)),
                f"KEEP {part} {name} (id {d['did']}): {len(S)} points, {len(set(y))} groups, {time.time() - t0:.0f}s")
    except Exception as e: return None, f"DROP (load failed) {d['name']} {type(e).__name__} {str(e)[:80]}"
def main():
    # Dec 27 (attempt 2): candidates are processed in parallel (attempt 1 took 100 min serially), then kept in id order.
    # "spawn" workers: forked workers died on "fork() called from a process already using GNU OpenMP".
    L = qlist(); print(len(L), "OpenML datasets listed", flush=True)
    exnames = {d["name"].lower() for d in L if d["did"] in EXID} | set(EX["names"])
    def ok(d): return d["did"] not in EXID and d["name"].lower() not in exnames and not BAD.search(d["name"])
    seen, A, B = set(), [], []
    for d in sorted(L, key=lambda d: d["did"]):
        n = d["name"].lower()
        if n in seen: continue
        seen.add(n)
        if not ok(d) or q(d, "NumberOfMissingValues") != 0 or q(d, "NumberOfSymbolicFeatures") != 1: continue
        nc, N, nn = q(d, "NumberOfClasses"), q(d, "NumberOfInstances"), q(d, "NumberOfNumericFeatures")
        if 3 <= nc <= 30 and 500 <= N <= 200000 and nn >= 4: A.append(d)
        elif 2 <= nc <= 30 and N >= 200 and nn == 2 and n not in KNOWN: B.append(d)
    print(len(A), "UMAP candidates,", len(B), "real 2-D candidates", flush=True)
    import multiprocessing as mp
    out = []
    with mp.get_context("spawn").Pool(int(os.environ.get("BUILD_WORKERS", 12))) as pool:
        for part, cands, cap, want in (("umap", A, 3000, 60), ("real2d", B, 5000, 15)):
            got = 0
            for kept, msg in pool.imap(one, [(part, d, cap) for d in cands]):
                if got >= want: continue
                print(msg, flush=True)
                if kept: out.append(kept); got += 1
    s = json.dumps(out); open(f"{H}/data/sealed32d.json", "w").write(s)
    print(len(out), "sets;", sum(len(set(b["L"])) >= 10 for b in out), "with 10+ groups; sha256", hashlib.sha256(s.encode()).hexdigest()[:16], "BUILD DONE")
if __name__ == "__main__": main()
