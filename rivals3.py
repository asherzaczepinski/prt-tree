# Dec 27: the K-free classics we had not tested properly (rules: DECISIONS.md "Extra rivals"). CPU only.
#   python rivals3.py <bench.json> <out.json>
# Families with variants (spectral, Genie + index, density peaks) get ONE variant each, chosen on the 143 dev sets.
import os, sys, json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
BENCH, OUT = sys.argv[1:3]
sets = json.load(open(BENCH))
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth, AffinityPropagation, OPTICS
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import laplacian, connected_components
from scipy.linalg import eigh
import genieclust
from genieclust import cluster_validity as cv

def eig_embed(A, kmax=20):
    L = laplacian(A, normed=True); w, V = eigh(L); kmax = min(kmax, len(A) - 2)
    return w, V, kmax
def spec_from(A):
    w, V, kmax = eig_embed(A); k = int(np.argmax(np.diff(w[:kmax + 1])[1:]) + 2)   # largest gap after the k-th eigenvalue, k in 2..kmax
    U = V[:, :k]; U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    return KMeans(k, n_init=10, random_state=0).fit_predict(U)
def spec_knn(X, k):   # symmetric k-NN connectivity graph (von Luxburg's tutorial default), eigengap K
    G = kneighbors_graph(X, k, include_self=False); A = ((G + G.T) > 0).astype(float).toarray(); return spec_from(A)
def spec_ls(X, nb):   # self-tuning local scaling (Zelnik-Manor & Perona), neighbour nb, eigengap K
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); s = np.sort(D, 1)[:, min(nb, len(X) - 1)] + 1e-12
    A = np.exp(-D ** 2 / (s[:, None] * s[None])); np.fill_diagonal(A, 0); return spec_from(A)

IDX = {"sil": lambda X, y: cv.silhouette_index(X, y), "silw": lambda X, y: cv.silhouette_w_index(X, y),
       "wcnn": lambda X, y: cv.wcnn_index(X, y, M=25), "dunnowa": lambda X, y: cv.dunnowa_index(X, y, M=25),
       "gdunn": lambda X, y: cv.generalised_dunn_index(X, y, lowercase_d=4, uppercase_d=2),
       "ch": lambda X, y: cv.calinski_harabasz_index(X, y), "db": lambda X, y: cv.negated_davies_bouldin_index(X, y)}
def genie_all(X, kmax=20):
    labs = {k: genieclust.Genie(n_clusters=k, gini_threshold=0.3).fit_predict(X) for k in range(2, min(kmax, len(X) // 3) + 1)}
    out = {}
    for name, f in IDX.items():
        best, bk = -np.inf, 2
        for k, l in labs.items():
            try: v = float(f(X, l))
            except Exception: v = -np.inf
            if np.isfinite(v) and v > best: best, bk = v, k
        out["genie_" + name] = labs[bk]
    return out

def dpc(X, mode):   # density peaks (Rodriguez & Laio 2014), cutoff = 2% neighbour distance, Gaussian density; centres picked automatically
    n = len(X); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); dc = np.percentile(D[np.triu_indices(n, 1)], 2)
    rho = np.exp(-(D / dc) ** 2).sum(1) - 1; order = np.argsort(-rho); delta = np.zeros(n); up = -np.ones(n, int)
    for i, p in enumerate(order):
        if i == 0: continue
        q = order[:i]; j = q[np.argmin(D[p, q])]; delta[p] = D[p, j]; up[p] = j
    delta[order[0]] = D[order[0]].max()
    g = (rho / rho.max()) * (delta / delta.max())
    if mode == "gap":   # largest drop in the top 21 sorted gamma values
        s = np.sort(g)[::-1][:21]; k = int(np.argmax(s[1:-1] - s[2:]) + 2)   # at least 2 centres
        cen = np.argsort(-g)[:k]
    else:   # gamma more than 3 standard deviations above its mean (outliers of the decision graph)
        cen = np.where(g > g.mean() + 3 * g.std())[0]
        if len(cen) < 2: cen = np.argsort(-g)[:2]
    lab = -np.ones(n, int); lab[cen] = np.arange(len(cen))
    for p in order:
        if lab[p] < 0: lab[p] = lab[up[p]] if up[p] >= 0 else 0
    return lab

METHODS = {
    "spec_knn10": lambda X: spec_knn(X, 10), "spec_knn15": lambda X: spec_knn(X, 15), "spec_ls7": lambda X: spec_ls(X, 7), "spec_ls14": lambda X: spec_ls(X, 14),
    "dpc_gap": lambda X: dpc(X, "gap"), "dpc_3sd": lambda X: dpc(X, "3sd"),
    "meanshift": lambda X: MeanShift(bandwidth=estimate_bandwidth(X, quantile=0.2, random_state=0), bin_seeding=True).fit_predict(X),
    "affprop": lambda X: AffinityPropagation(random_state=0, max_iter=1000).fit_predict(X),
    "optics": lambda X: OPTICS(min_samples=5).fit_predict(X),
}
out = []
for b in sets:
    X = np.asarray(b["P"], float); y = b["L"]; r = {"name": b["name"], "k_true": len(set(y))}
    for m, f in METHODS.items():
        t0 = time.time()
        try: l = np.asarray(f(X))
        except Exception as e: l = np.zeros(len(X), int); r["err_" + m] = repr(e)[:120]
        r["ari_" + m] = float(ari(y, l)); r["k_" + m] = int(len(set(l.tolist()) - {-1})); r["t_" + m] = time.time() - t0
    t0 = time.time()
    for m, l in genie_all(X).items(): r["ari_" + m] = float(ari(y, l)); r["k_" + m] = int(len(set(l.tolist())))
    r["t_genie"] = time.time() - t0
    out.append(r); print(b["name"], {k[4:]: round(v, 2) for k, v in r.items() if k.startswith("ari_")}, flush=True)
json.dump(out, open(OUT, "w")); print("RIVALS3 DONE", len(out), {k: round(float(np.mean([r[k] for r in out])), 3) for k in out[0] if k.startswith("ari_")})
