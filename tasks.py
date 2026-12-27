# Runs ON the rented box. Turns every dataset into practice "tasks" and, for each task, does what a person with a
# toolbox would do: look at it through several views and try every clustering tool on every view.
#
#   views ("ways of looking"):  raw (standardised) | rank (each feature squashed to a bell curve) | pca2 (squished to 2-D)
#                               white (PCA, 90% of the spread, every direction equal) | graph (neighbour-graph map, finds shapes)
#                               core (raw, but tools only see the densest 80%; the rest join their nearest core point)
#   tools: k-means, Gaussian mixture, Ward, average linkage, spectral (each for K = 2..10), HDBSCAN (3 sizes, picks its own K),
#          and on the 2-D squish Asher's Equilibrium + density cuts and k-means + density cuts (they pick their own K)
#   => 6 x 48 + 2 = 290 options. For each: the answer's ARI (only for training/grading; the picker never sees it) and
#      7 things anyone can see without the answer (silhouette in its view and in raw, Calinski-Harabasz, Davies-Bouldin,
#      smallest group share, size balance, number of groups).
# Splits are by source group (e.g. every "mfeat-*" table, every reddit set) so nothing from a test source is practised on.
import os, sys, glob, json, time, hashlib, warnings, subprocess
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")   # numba (UMAP) too: 88 workers x 96 threads ran the v2 box out of threads   # before numpy loads (one thread per worker)
import numpy as np
from multiprocessing import Pool
warnings.filterwarnings("ignore")

VIEWS = ["raw", "rank", "pca2", "white", "graph", "umap", "core"]   # v2: + umap
METHODS = ["kmeans", "gmm", "ward", "average", "spectral"]
KS = list(range(2, 11))
OPTS = [(v, m, k) for v in VIEWS for m in METHODS for k in KS] + [(v, "hdbscan", s) for v in VIEWS for s in (5, 15, 40)] + [("pca2", "eqd", 0), ("pca2", "kmd", 0)]
# v3: many more tools, each one more token. Run on the raw and UMAP views (TOOLS3=0 turns them off = the v2 set).
NEWVIEWS = ["raw", "umap"]
NEWK = ["complete", "gmm_sph"]                       # tools that take K (2..10)
NEWAUTO = [("hilltop", 50), ("hilltop", 100), ("hilltop", 200),          # Tool Lab density map: roll uphill (bandwidth %)
           ("snn", 10.3), ("snn", 10.5), ("snn", 20.3), ("snn", 20.5),  # Tool Lab link map: strong shared-neighbour links (K.cut)
           ("bubbles", 5),                                               # Tool Lab growing bubbles: cut at the longest flat step
           ("optics", 5), ("optics", 15),                                # Tool Lab skyline (OPTICS, xi valleys)
           ("dbscan", 50), ("dbscan", 75), ("dbscan", 90),               # DBSCAN, radius = that percentile of 5th-neighbour gaps
           ("louvain", 0.5), ("louvain", 1.0), ("louvain", 2.0),         # communities in the 10-neighbour graph (resolution)
           ("bgmm", 0), ("affprop", 0)]                                  # Bayesian mixture (picks K), affinity propagation
TOOLS3 = os.environ.get("TOOLS3", "1") == "1"
if TOOLS3: OPTS = OPTS + [(v, m, k) for v in NEWVIEWS for m in NEWK for k in KS] + [(v, m, q) for v in NEWVIEWS for m, q in NEWAUTO]
# v5 (Dec 25): Asher's gravity holes as a tool (3 settings) and density-layer fingerprints in every point token
GRAVITY = os.environ.get("GRAVITY", "0") == "1"; FPRINT = os.environ.get("FPRINT", "0") == "1"
GRAV_SET = {1: (.5, .8), 2: (.3, .5), 3: (.7, 1.2)}   # (how crowded a passage must be, narrow = thinner than this x sqrt(smaller size))
if GRAVITY: OPTS = OPTS + [(v, "gravity", c) for v in NEWVIEWS for c in GRAV_SET]
NFP = 6 if FPRINT else 0
KMETHODS = METHODS + NEWK
NOPT, NPTS, NCOORD, NM = len(OPTS), 128, 8, 9   # looks: 7 answer-looks + steadiness + agreement (v2)
TOKVIEWS = ["raw", "rank", "pca2", "white", "graph", "umap"]   # views the network gets to look at point by point
NMAX = 600

def h(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)

# ---------------- made-up data (one part of practice) ----------------
def synth(rng):
    n = int(rng.integers(150, NMAX + 1)); kind = rng.choice(["blobs", "blobs", "aniso", "shapes", "density", "heavy", "curves"])
    K = int(rng.integers(2, 11)); d = int(rng.choice([2, 2, 3, 5, 8, 10, 20, 50]))
    w = rng.dirichlet(np.ones(K) * rng.choice([1, 3, 10])); y = rng.choice(K, n, p=w)
    if kind in ("blobs", "aniso", "density", "heavy"):
        C = rng.normal(0, 1, (K, d)) * rng.uniform(2, 8) * (d ** -.25 if d > 3 else 1)
        X = np.zeros((n, d))
        for k in range(K):
            m = y == k; z = rng.standard_t(3, (m.sum(), d)) if kind == "heavy" else rng.normal(0, 1, (m.sum(), d))
            sc = np.exp(rng.normal(0, .8 if kind == "aniso" else .2, d)) * (np.exp(rng.normal(0, .8)) if kind == "density" else 1)
            Q, _ = np.linalg.qr(rng.normal(size=(d, d))); X[m] = (z * sc) @ Q.T + C[k]
    else:
        X2 = np.zeros((n, 2))
        for k in range(K):
            m = y == k; t = rng.uniform(0, 1, m.sum()); c = rng.normal(0, 4, 2)
            if kind == "shapes":
                sh = rng.choice(["ring", "moon", "spiral", "line"])
                if sh == "ring": r = 1 + k * 1.5; X2[m] = np.c_[r * np.cos(2*np.pi*t), r * np.sin(2*np.pi*t)]
                elif sh == "moon": X2[m] = np.c_[np.cos(np.pi*t), np.sin(np.pi*t) * (1 if k % 2 else -1)] * 2 + c
                elif sh == "spiral": a = 2*np.pi*k/K; r = 3*t; X2[m] = np.c_[r*np.cos(4*t + a), r*np.sin(4*t + a)] * 2
                else: a = rng.uniform(0, np.pi); X2[m] = np.c_[np.cos(a), np.sin(a)] * (t[:, None] * 6 - 3) + c
            else:
                f = rng.uniform(1, 4); X2[m] = np.c_[t * 6, np.sin(t * f * np.pi) * rng.uniform(.5, 2)] + c
            X2[m] += rng.normal(0, rng.uniform(.05, .25), (m.sum(), 2))
        d = max(d, 2); X = np.zeros((n, d)); X[:, :2] = X2
        if d > 2: Q, _ = np.linalg.qr(rng.normal(size=(d, d))); X = X @ Q.T
    nz = int(rng.integers(0, 4)) * (d // 3 + 1) if rng.random() < .4 else 0     # useless noise features
    if nz: X = np.hstack([X, rng.normal(0, X.std(), (n, nz))])
    if rng.random() < .3:   # background noise points, assigned to the nearest group's label (labels stay complete)
        q = int(n * rng.uniform(.02, .1)); idx = rng.choice(n, q, replace=False)
        X[idx] = rng.uniform(X.min(0), X.max(0), (q, X.shape[1]))
    return X, y

# ---------------- views ----------------
def zs(X):
    X = X - X.mean(0); s = X.std(0); return X / np.where(s > 1e-9, s, 1)

def make_views(X, rs):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.manifold import SpectralEmbedding
    n = len(X); Xz = zs(X)
    def cap(Z): return PCA(50, random_state=rs).fit_transform(Z) if Z.shape[1] > 50 else Z
    V = {"raw": cap(Xz)}
    V["rank"] = cap(zs(QuantileTransformer(n_quantiles=min(n, 200), output_distribution="normal", random_state=rs).fit_transform(X)))
    p = PCA(min(Xz.shape[1], 30), random_state=rs).fit(Xz); ev = p.explained_variance_ratio_
    P = p.transform(Xz); V["pca2"] = P[:, :2]
    nc = int(np.clip(np.searchsorted(np.cumsum(ev), .9) + 1, 2, 15)); V["white"] = P[:, :nc] / np.sqrt(p.explained_variance_[:nc] + 1e-12)
    try: V["graph"] = SpectralEmbedding(8, affinity="nearest_neighbors", n_neighbors=10, random_state=rs).fit_transform(V["raw"])
    except Exception: V["graph"] = V["white"]
    try:   # v2: real UMAP (min_dist 0 = the clustering setting)
        import umap
        V["umap"] = umap.UMAP(n_neighbors=min(15, n - 2), min_dist=0.0, n_components=2 if X.shape[1] <= 2 else 5, random_state=rs, n_jobs=1).fit_transform(V["raw"])
    except Exception: V["umap"] = V["graph"]
    V["core"] = V["raw"]
    return V, ev

# ---------------- tools ----------------
def knn_d(Z, k):
    from sklearn.neighbors import NearestNeighbors
    return NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)[0][:, 1:]

def fill_noise(Z, L):
    L = np.asarray(L).copy(); bad = L < 0
    if bad.all(): return np.zeros(len(L), int)
    if bad.any():
        from sklearn.neighbors import NearestNeighbors
        j = NearestNeighbors(n_neighbors=1).fit(Z[~bad]).kneighbors(Z[bad])[1][:, 0]; L[bad] = L[~bad][j]
    return L

def tools(Z, rs):
    from sklearn.cluster import KMeans, HDBSCAN
    from sklearn.mixture import GaussianMixture
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.sparse.linalg import eigsh
    from sklearn.neighbors import kneighbors_graph
    import scipy.sparse as sp
    n, p = Z.shape; out = {}
    Z = Z + np.random.default_rng(rs).normal(0, 1e-6, Z.shape)   # break exact ties (duplicate rows)
    for k in KS: out[("kmeans", k)] = KMeans(k, n_init=3, random_state=rs).fit_predict(Z)
    cov = "full" if p <= 10 else "diag"
    for k in KS:
        try: out[("gmm", k)] = GaussianMixture(k, covariance_type=cov, reg_covar=1e-4, max_iter=100, random_state=rs).fit(Z).predict(Z)
        except Exception: out[("gmm", k)] = out[("kmeans", k)]
    W, A = linkage(Z, "ward"), linkage(Z, "average")
    for k in KS: out[("ward", k)] = fcluster(W, k, "maxclust") - 1; out[("average", k)] = fcluster(A, k, "maxclust") - 1
    try:
        G = kneighbors_graph(Z, 10, include_self=False); G = ((G + G.T) > 0).astype(float)
        dg = np.asarray(G.sum(1)).ravel(); Dm = sp.diags(1 / np.sqrt(dg + 1e-12)); M = Dm @ G @ Dm
        vals, U = eigsh(M, k=11, which="LA"); U = U[:, np.argsort(-vals)]
        for k in KS:
            Uk = U[:, :k] / (np.linalg.norm(U[:, :k], axis=1, keepdims=True) + 1e-12)
            out[("spectral", k)] = KMeans(k, n_init=3, random_state=rs).fit_predict(Uk)
    except Exception:
        for k in KS: out[("spectral", k)] = out[("kmeans", k)]
    for s in (5, 15, 40):
        try: out[("hdbscan", s)] = fill_noise(Z, HDBSCAN(min_cluster_size=min(s, n // 3)).fit_predict(Z))
        except Exception: out[("hdbscan", s)] = np.zeros(n, int)
    return out

def tools3(Z, rs):
    """the v3 extra tools on one view; every result is a full label vector (noise points join their nearest group)"""
    from sklearn.cluster import DBSCAN, OPTICS, AffinityPropagation
    from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import cdist
    from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
    import scipy.sparse as sp
    n, p = Z.shape; out = {}; Z = Z + np.random.default_rng(rs).normal(0, 1e-6, Z.shape)
    def safe(f, key):
        try: out[key] = np.asarray(f())
        except Exception: out[key] = np.zeros(n, int)
    C = linkage(Z, "complete")
    for k in KS: out[("complete", k)] = fcluster(C, k, "maxclust") - 1
    for k in KS: safe(lambda: GaussianMixture(k, covariance_type="spherical", reg_covar=1e-4, max_iter=100, random_state=rs).fit(Z).predict(Z), ("gmm_sph", k))
    safe(lambda: BayesianGaussianMixture(n_components=10, weight_concentration_prior_type="dirichlet_process", weight_concentration_prior=0.01,
         covariance_type="full" if p <= 10 else "diag", reg_covar=1e-4, max_iter=200, random_state=rs).fit(Z).predict(Z), ("bgmm", 0))
    def ap():
        L = AffinityPropagation(damping=0.9, max_iter=300, random_state=rs).fit_predict(Z); return L if (L >= 0).all() else np.zeros(n, int)
    safe(ap, ("affprop", 0))
    D = cdist(Z, Z); srt = np.sort(D, 1)
    for q in (50, 75, 90): safe(lambda: fill_noise(Z, DBSCAN(eps=max(np.percentile(srt[:, 5], q), 1e-9), min_samples=5).fit_predict(Z)), ("dbscan", q))
    for ms in (5, 15): safe(lambda: fill_noise(Z, OPTICS(min_samples=min(ms, n - 1), xi=0.05).fit_predict(Z)), ("optics", ms))
    def groups_of(X, tol):   # points closer than tol end up together
        A = sp.csr_matrix(cdist(X, X) < tol); return connected_components(A, directed=False)[1]
    def absorb(L, m=5):      # groups smaller than m join the group of their nearest big-group point
        u, c = np.unique(L, return_counts=True); big = np.isin(L, u[c >= m])
        if big.all() or not big.any(): return L
        j = np.argmin(np.where(big[None, :], D, np.inf)[~big], 1); L = L.copy(); L[~big] = L[j]; return L
    h7 = srt[:, min(7, n - 1)]; med = np.median(h7)
    for bwm in (50, 100, 200):          # density hills: every point rolls uphill (adaptive mean shift), same hilltop = same group
        bw = bwm / 100 * np.sqrt(h7 * med) + 1e-9; X = Z.copy()
        for _ in range(25):
            W = np.exp(-cdist(X, Z) ** 2 / (2 * bw[None, :] ** 2)); X = W @ Z / (W.sum(1, keepdims=True) + 1e-12)
        out[("hilltop", bwm)] = absorb(groups_of(X, .5 * med))
    nb = np.argsort(D, 1)[:, 1:21]
    for kk, tau in ((10, .3), (10, .5), (20, .3), (20, .5)):   # link map: strong links = many shared neighbours
        B = np.zeros((n, n), bool); B[np.arange(n)[:, None], nb[:, :kk]] = True; S = B.astype(np.int32) @ B.T.astype(np.int32)
        E = (B | B.T) & ((S + (B & B.T)) / kk >= tau); out[("snn", float(f"{kk}.{int(tau*10)}"))] = absorb(connected_components(sp.csr_matrix(E), directed=False)[1])
    T = minimum_spanning_tree(D).tocoo(); E = sorted(zip(T.data, T.row, T.col))   # growing bubbles: cut where the group count lasts longest
    par = list(range(n)); sz = [1] * n
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    big = 0; ev = [(np.log(max(E[0][0], 1e-9)) - 1e-3, 0)]
    for d, a, b in E:
        ra, rb = f(a), f(b); big -= (sz[ra] >= 5) + (sz[rb] >= 5); par[ra] = rb; sz[rb] += sz[ra]; big += sz[rb] >= 5; ev.append((np.log(max(d, 1e-9)), big))
    cut, bl = None, 0
    for i in range(len(ev) - 1):
        if ev[i][1] >= 2 and ev[i + 1][0] - ev[i][0] > bl: bl, cut = ev[i + 1][0] - ev[i][0], (ev[i][0] + ev[i + 1][0]) / 2
    if cut is None: out[("bubbles", 5)] = np.zeros(n, int)
    else:
        keep = [(a, b) for d, a, b in E if np.log(max(d, 1e-9)) <= cut]
        A = sp.coo_matrix((np.ones(len(keep)), ([a for a, b in keep], [b for a, b in keep])), shape=(n, n))
        out[("bubbles", 5)] = absorb(connected_components(A, directed=False)[1])
    try:
        import networkx as nx
        G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from((i, j) for i in range(n) for j in nb[i, :10])
        for res in (0.5, 1.0, 2.0):
            L = np.zeros(n, int)
            for c, com in enumerate(nx.community.louvain_communities(G, resolution=res, seed=rs)): L[list(com)] = c
            out[("louvain", res)] = L
    except Exception:
        for res in (0.5, 1.0, 2.0): out[("louvain", res)] = np.zeros(n, int)
    return out

# ---------------- what anyone can see about an answer (no ground truth) ----------------
def sil(D, L):
    u, L = np.unique(L, return_inverse=True); k = len(u)
    if k < 2: return -1.0
    M = np.eye(k)[L]; S = D @ M; c = M.sum(0)
    own = S[np.arange(len(L)), L]; a = own / np.maximum(c[L] - 1, 1)
    o = S / c; o[np.arange(len(L)), L] = np.inf; b = o.min(1)
    s = (b - a) / np.maximum(np.maximum(a, b), 1e-12); s[c[L] <= 1] = 0
    return float(s.mean())

def look(Z, Dv, Dr, L):
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score
    u, c = np.unique(L, return_counts=True); k = len(u); n = len(L)
    if k < 2: return [-1, -1, 0, 10, 1, 0, .1]
    pr = c / n
    try: ch = np.log1p(calinski_harabasz_score(Z, L))
    except Exception: ch = 0
    try: db = min(davies_bouldin_score(Z, L), 10)
    except Exception: db = 10
    return [sil(Dv, L), sil(Dr, L), ch, db, pr.min(), -(pr * np.log(pr)).sum() / np.log(k), k / 10]

def barcode(Dr, m=5, steps=16):
    """growing bubbles: number of groups (>= m points) at 16 bubble sizes, plus the longest-lasting count (v2)"""
    from scipy.sparse.csgraph import minimum_spanning_tree
    T = minimum_spanning_tree(Dr).tocoo(); E = sorted(zip(T.data, T.row, T.col)); n = len(Dr)
    par = list(range(n)); sz = [1] * n
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    big = n if m <= 1 else 0; ev = [(np.log(max(E[0][0], 1e-6)) - 1e-3, big)]
    for d, a, b in E:
        ra, rb = f(a), f(b)
        if ra == rb: continue
        big -= (sz[ra] >= m) + (sz[rb] >= m); par[ra] = rb; sz[rb] += sz[ra]; big += sz[rb] >= m; ev.append((np.log(max(d, 1e-6)), big))
    xs = np.array([e[0] for e in ev]); ks = np.array([e[1] for e in ev]); grid = np.linspace(xs[0], xs[-1], steps)
    cnt = ks[np.searchsorted(xs, grid, side="right") - 1]
    best, bl = 1, 0
    for i in range(len(xs) - 1):
        if ks[i] >= 2 and xs[i + 1] - xs[i] > bl: bl, best = xs[i + 1] - xs[i], ks[i]
    return np.r_[np.clip(cnt / 10, 0, 3), best / 10]

def glance(X, V, ev, Dr=None):
    """The first look a person takes: size, shape, how many directions matter, how clumpy it is."""
    from scipy.stats import skew, kurtosis
    Xz = zs(X); n, d = X.shape; e = np.zeros(8); e[:min(8, len(ev))] = ev[:8]
    r = knn_d(V["raw"], 2); mu = np.log(np.maximum(r[:, 1], 1e-12) / np.maximum(r[:, 0], 1e-12)); twonn = 1 / max(mu.mean(), 1e-3)
    def hopkins(Z, rng):
        m = min(50, len(Z) // 5); idx = rng.choice(len(Z), m, replace=False)
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=2).fit(Z); u = rng.uniform(Z.min(0), Z.max(0), (m, Z.shape[1]))
        du = nn.kneighbors(u, 1)[0].ravel(); dw = nn.kneighbors(Z[idx], 2)[0][:, 1]; return du.sum() / (du.sum() + dw.sum() + 1e-12)
    rng = np.random.default_rng(0); k10 = knn_d(V["raw"], 10)[:, -1]
    return np.r_[np.log(n), np.log(d), np.log(V["raw"].shape[1]), e, (np.searchsorted(np.cumsum(ev), .9) + 1) / max(d, 1), np.log(twonn),
                 np.clip(np.abs(skew(Xz, 0)).mean(), 0, 10), np.log1p(np.clip(np.abs(kurtosis(Xz, 0)).mean(), 0, 1e4)),
                 np.mean([len(np.unique(X[:, j][:200])) <= 2 for j in range(d)]), hopkins(V["raw"], rng), hopkins(V["pca2"], rng),
                 k10.std() / (k10.mean() + 1e-12), barcode(Dr) if Dr is not None else np.zeros(17)].astype(np.float32)

def fingerprint(Z):
    """crowding at 6 zoom levels (0.5x .. 16x the typical gap), log, standardised per zoom: the density layers"""
    from scipy.spatial.distance import cdist
    D = cdist(Z, Z); gap = np.median(np.sort(D, 1)[:, min(7, len(Z) - 1)]) + 1e-12
    F = np.stack([np.log(np.exp(-D ** 2 / (2 * (gap * .5 * 2 ** t) ** 2)).sum(1)) for t in range(6)], 1)
    return (F - F.mean(0)) / (F.std(0) + 1e-9)

def gravity_tool(Z, rs, k=10, tau=.5, rel=.8, hard_t=.4, w=4, minsz=6):
    """Asher's gravity holes (same rules as the Tool Lab tab): climb to the most crowded neighbour -> holes; rim points facing
    an empty gap are walls; holes join only through passages that are crowded AND wide (relative to the smaller group);
    small leftovers are leeched by the big group they link to most."""
    from scipy.spatial.distance import cdist
    n = len(Z); k = min(k, n - 1); D = cdist(Z, Z); nb = np.argsort(D, 1)[:, 1:k + 1]
    md = D[np.arange(n)[:, None], nb].mean(1); rho = 1 / np.maximum(md, 1e-9); rho = rho / rho.max()
    off = Z[nb].mean(1) - Z; L = np.linalg.norm(off, axis=1) + 1e-9; e = np.minimum(1, L / md); u = -off / L[:, None]
    proj = u @ Z.T - (u * Z).sum(1)[:, None]; cos = np.where(D > 0, proj / np.maximum(D, 1e-12), -1)
    gap = np.where(cos > .5, D, np.inf).min(1); hard = e * np.minimum(1, gap / (3 * md)) > hard_t
    cand = np.c_[np.arange(n), nb]; up = cand[np.arange(n), rho[cand].argmax(1)]
    root = up.copy()
    for _ in range(n):
        nr = root[root]
        if (nr == root).all(): break
        root = nr
    holes, B = np.unique(root, return_inverse=True); H = len(holes); peak = rho[holes]; size = np.bincount(B, minlength=H).astype(float)
    P = {}
    for i in range(n):
        for j in nb[i]:
            if B[i] == B[j] or (j < i and i in nb[j]): continue
            a, b = min(B[i], B[j]), max(B[i], B[j]); e_ = P.setdefault((a, b), [0.0, []])
            e_[1].append((i, j))
            if not (hard[i] or hard[j]): e_[0] = max(e_[0], min(rho[i], rho[j]))
    par = list(range(H)); pk = peak.copy(); sz = size.copy()
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    items = sorted(P.items(), key=lambda kv: -kv[1][0])
    for (a, b), (sad, links) in items:
        ra, rb = f(a), f(b)
        if ra == rb: continue
        sa, sb = set(), set()
        for (a2, b2), (_, lk) in items:
            fa, fb = f(a2), f(b2)
            if not ((fa == ra and fb == rb) or (fa == rb and fb == ra)): continue
            for i, j in lk:
                if hard[i] or hard[j]: continue
                (sa if f(B[i]) == ra else sb).add(i); (sb if f(B[i]) == ra else sa).add(j)
        if (len(sa) + len(sb)) / 2 >= max(w, rel * np.sqrt(min(sz[ra], sz[rb]))) and sad >= tau * min(pk[ra], pk[rb]):
            par[ra] = rb; pk[rb] = max(pk[ra], pk[rb]); sz[rb] += sz[ra]
    lab = np.array([f(b) for b in B]); u_, c_ = np.unique(lab, return_counts=True); big = set(u_[c_ >= minsz])
    if big:
        for _ in range(3):
            new = lab.copy()
            for i in np.where(~np.isin(lab, list(big)))[0]:
                vote = {}
                for j in nb[i]:
                    if lab[j] in big: vote[lab[j]] = vote.get(lab[j], 0) + rho[j]
                if vote: new[i] = max(vote, key=vote.get)
                else:
                    jj = np.where(np.isin(lab, list(big)))[0]; new[i] = lab[jj[np.argmin(D[i, jj])]]
            lab = new
    return np.unique(lab, return_inverse=True)[1]

def point_tokens(V, idx):
    T = np.zeros((len(TOKVIEWS), len(idx), NCOORD + 3 + NFP), np.float32)
    for i, v in enumerate(TOKVIEWS):
        Z = V[v] - V[v].mean(0); Z = Z / (Z.std() + 1e-12); c = min(NCOORD, Z.shape[1]); T[i, :, :c] = Z[idx, :c]
        kd = knn_d(Z, 15); l5, l15 = np.log(kd[:, 4] + 1e-9), np.log(kd[:, 14] + 1e-9)
        T[i, :, NCOORD] = (l5 - np.median(l5))[idx]; T[i, :, NCOORD + 1] = (l15 - np.median(l15))[idx]
        T[i, :, NCOORD + 2] = (np.argsort(np.argsort(kd[:, 9])) / len(Z))[idx]
        if NFP: T[i, :, NCOORD + 3:] = fingerprint(Z)[idx]
    return T

# ---------------- one task ----------------
_node = None
def asher(P):
    global _node
    if _node is None or _node.poll() is not None:
        _node = subprocess.Popen(["node", os.path.join(os.path.dirname(os.path.abspath(__file__)), "asher.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    _node.stdin.write(json.dumps(np.round(P, 5).tolist()) + "\n"); _node.stdin.flush()
    o = json.loads(_node.stdout.readline()); return np.array(o["eqd"]), np.array(o["kmd"])

def agreement(Ls):
    """for each answer, its mean ARI with all the other answers (pair counts via one bincount per pair)"""
    n = len(Ls[0]); R = []
    for L in Ls:
        _, a = np.unique(L, return_inverse=True); c = np.bincount(a); R.append((a, len(c), (c * (c - 1) / 2).sum()))
    tot = n * (n - 1) / 2; O = len(R); S = np.zeros((O, O))
    for i in range(O):
        ai, ki, si = R[i]
        for j in range(i + 1, O):
            aj, kj, sj = R[j]; c = np.bincount(ai * kj + aj); s = (c * (c - 1) / 2).sum()
            e = si * sj / tot; m = (si + sj) / 2; S[i, j] = S[j, i] = 1.0 if m == e else (s - e) / (m - e)
    return S.sum(1) / (O - 1)

def do_task(X, y, rs, keep_labels=False):
    from sklearn.metrics import adjusted_rand_score as ari
    from scipy.spatial.distance import cdist
    V, ev = make_views(X, rs); n = len(X)
    Dr = cdist(V["raw"], V["raw"]); res = {}
    # core view: tools see only the densest 80%, the rest take their nearest core point's group
    dens = knn_d(V["raw"], 10)[:, -1]; core = dens <= np.quantile(dens, .8)
    from sklearn.neighbors import NearestNeighbors
    nnj = NearestNeighbors(n_neighbors=1).fit(V["raw"][core]).kneighbors(V["raw"][~core])[1][:, 0]
    # shake test (v2): every tool is run again on a random 75% of the points; steadiness = ARI between the two answers there
    shk = np.sort(np.random.default_rng(rs + 1).choice(n, max(30, int(.75 * n)), replace=False)); steady = {}
    SHAKE = os.environ.get("SHAKE", "1") == "1"   # v3 runs without the shake test (v2 measures whether it helps)
    for v in VIEWS:
        if v == "core":
            sub = tools(V["raw"][core], rs)
            lab = {}
            for key, L in sub.items(): F = np.zeros(n, int); F[core] = L; F[~core] = L[nnj]; lab[key] = F
            cs = np.where(core)[0]; keep = np.isin(cs, shk); sh = tools(V["raw"][cs[keep]], rs + 1) if SHAKE else None
            for key in lab: steady[(v,) + key] = ari(sub[key][keep], sh[key]) if SHAKE else 0.0
        else:
            lab = tools(V[v], rs); sh = tools(V[v][shk], rs + 1) if SHAKE else None
            if TOOLS3 and v in NEWVIEWS:
                lab.update(tools3(V[v], rs)); sh = (dict(sh, **tools3(V[v][shk], rs + 1)) if SHAKE else None)
            if GRAVITY and v in NEWVIEWS:
                for c, (ta, re_) in GRAV_SET.items():
                    try: lab[("gravity", c)] = gravity_tool(V[v], rs, tau=ta, rel=re_)
                    except Exception: lab[("gravity", c)] = np.zeros(n, int)
                    if SHAKE: sh[("gravity", c)] = gravity_tool(V[v][shk], rs + 1, tau=ta, rel=re_)
            for key in lab: steady[(v,) + key] = ari(lab[key][shk], sh[key]) if SHAKE else 0.0
        Dv = Dr if v in ("raw", "core") else cdist(V[v], V[v])
        for key, L in lab.items(): res[(v,) + key] = (L, look(V[v], Dv, Dr, L))
    try: eqd, kmd = asher(V["pca2"]); seqd, skmd = asher(V["pca2"][shk]) if SHAKE else (eqd[shk], kmd[shk])
    except Exception: eqd = kmd = np.zeros(n, int); seqd = skmd = np.zeros(len(shk), int)
    steady[("pca2", "eqd", 0)] = ari(eqd[shk], seqd) if SHAKE else 0.0; steady[("pca2", "kmd", 0)] = ari(kmd[shk], skmd) if SHAKE else 0.0
    Dp = cdist(V["pca2"], V["pca2"])
    res[("pca2", "eqd", 0)] = (eqd, look(V["pca2"], Dp, Dr, eqd)); res[("pca2", "kmd", 0)] = (kmd, look(V["pca2"], Dp, Dr, kmd))
    A = np.array([ari(y, res[o][0]) for o in OPTS], np.float32)
    agree = agreement([res[o][0] for o in OPTS])   # tool vote (v2): mean ARI with every other answer
    M = np.array([res[o][1] + [steady[o], agree[i]] for i, o in enumerate(OPTS)], np.float32)
    idx = np.random.default_rng(rs).choice(n, NPTS, replace=n < NPTS)
    out = dict(tok=point_tokens(V, idx).astype(np.float16), glance=glance(X, V, ev, Dr), M=M, ari=A, k=len(np.unique(y)), n=n)
    if keep_labels: out["labels"] = np.array([res[o][0] for o in OPTS], np.int16)
    return out

# ---------------- task lists ----------------
def split_of(typ, group):
    if typ == "bench2d": return "test"
    r = h(typ + "|" + group) % 10
    return "test" if r < 2 else "val" if r == 2 else "train"

def make_specs(ntrain, nsyn):
    files = sorted(glob.glob("data/raw/*.npz")); info = []
    for f in files:
        z = np.load(f, allow_pickle=True); C = int(z["y"].max()) + 1
        info.append(dict(f=f, name=str(z["name"]), type=str(z["type"]), group=str(z["group"]), n=len(z["y"]), C=C, split=split_of(str(z["type"]), str(z["group"]))))
    tr = [d for d in info if d["split"] == "train"]
    wsum = sum(np.sqrt(d["n"]) * min(d["C"], 10) for d in tr) or 1
    specs = []
    for d in info:
        if d["split"] == "train": t = int(np.clip(round(ntrain * np.sqrt(d["n"]) * min(d["C"], 10) / wsum), 4, 60))
        elif d["split"] == "val": t = 3
        else: t = 2
        for j in range(t): specs.append(dict(src=d["f"], name=d["name"], type=d["type"], group=d["group"], split=d["split"], seed=h(d["f"]) % 100000 * 100 + j))
    for j in range(nsyn): specs.append(dict(src="synth", name=f"synth_{j}", type="synthetic", group=f"synth{j % 50}", split="train" if j % 10 else "val", seed=500000 + j))
    if os.environ.get("CONFIRM") == "1":
        # confirmation run: practice + val exactly as before; the old test sources and the 2-D sets are left out; the test is
        # only the fresh sources in data/fresh (never used in any earlier run), 3 slices each
        specs = [s for s in specs if s["split"] != "test"]
        for f in sorted(glob.glob("data/fresh/*.npz")):
            z = np.load(f, allow_pickle=True); d = dict(f=f, name=str(z["name"]), type=str(z["type"]), group=str(z["group"]), n=len(z["y"]), C=int(z["y"].max()) + 1, split="test")
            info.append(d)
            for j in range(3): specs.append(dict(src=f, name=d["name"], type=d["type"], group=d["group"], split="test", seed=h(f) % 100000 * 100 + j))
        return info, specs
    for j, b in enumerate(json.load(open("data/bench2d.json"))): specs.append(dict(src="bench2d", name=b["name"], type="bench2d", group="bench2d", split="test", seed=900000 + j, bi=j))
    return info, specs

_cache = {}
def load_task(s):
    rng = np.random.default_rng(s["seed"])
    if s["src"] == "synth": return synth(rng)
    if s["src"] == "bench2d":
        if "b" not in _cache: _cache["b"] = json.load(open("data/bench2d.json"))
        b = _cache["b"][s["bi"]]; return np.array(b["P"], float), np.array(b["L"])
    if s["src"] not in _cache: _cache.clear(); z = np.load(s["src"]); _cache[s["src"]] = (z["X"].astype(np.float64), z["y"].astype(int))
    X, y = _cache[s["src"]]; C = y.max() + 1
    if s["split"] == "test": cls = np.arange(C) if C <= 10 else rng.choice(C, 10, replace=False)
    elif C > 10 or rng.random() < .5: cls = rng.choice(C, int(rng.integers(2, min(C, 10) + 1)), replace=False)
    else: cls = np.arange(C)
    rows = np.where(np.isin(y, cls))[0]
    n = NMAX if s["split"] == "test" else int(rng.integers(150, NMAX + 1))
    rows = rng.choice(rows, min(n, len(rows)), replace=False); Xs = X[rows]
    if s["split"] != "test" and rng.random() < .3 and X.shape[1] > 3:
        Xs = Xs[:, rng.choice(X.shape[1], max(2, int(X.shape[1] * rng.uniform(.5, .9))), replace=False)]
    keep = Xs.std(0) > 1e-9; Xs = Xs[:, keep]
    _, yy = np.unique(y[rows], return_inverse=True); return Xs, yy

def work(s):
    t = time.time()
    try:
        X, y = load_task(s)
        if X.shape[1] < 2 or len(np.unique(y)) < 2 or len(X) < 40: return s, None
        r = do_task(X, y, s["seed"] % 2**31, keep_labels=s["type"] == "bench2d"); r["sec"] = time.time() - t; return s, r
    except Exception as e:
        return s, {"err": repr(e)[:200]}

if __name__ == "__main__":
    ntrain, nsyn = int(os.environ.get("NTRAIN", 12000)), int(os.environ.get("NSYN", 3000))
    smoke = "--smoke" in sys.argv
    info, specs = make_specs(ntrain, nsyn)
    if smoke:
        pick = lambda f, c: [s for s in specs if f(s)][:c]
        specs = pick(lambda s: s["split"] == "train", 16) + pick(lambda s: s["split"] == "val", 6) + pick(lambda s: s["type"] == "bench2d", 6) + pick(lambda s: s["split"] == "test" and s["type"] != "bench2d", 6)
    os.makedirs("data/tasks", exist_ok=True); json.dump(info, open("out/datasets.json", "w"))
    from collections import Counter
    print("datasets by type/split:", Counter((d["type"], d["split"]) for d in info))
    print("tasks by split:", Counter(s["split"] for s in specs), "total", len(specs), flush=True)
    # test and val first (they must all finish), then practice tasks; one dataset's tasks stay together so workers reuse the file
    specs.sort(key=lambda s: ({"test": 0, "val": 1, "train": 2}[s["split"]], h(s["name"] if s["src"] == "synth" else s["src"])))
    budget = float(os.environ.get("TASK_BUDGET", 4800))
    J = int(os.environ.get("JOBS", os.cpu_count())); t0 = time.time()
    buf = {sp: [] for sp in ("train", "val", "test")}; errs = 0
    with Pool(J, maxtasksperchild=1000) as pool:   # fewer restarts: each new worker re-compiles UMAP
        for i, (s, r) in enumerate(pool.imap_unordered(work, specs, chunksize=4)):
            if r is None: continue
            if "err" in r: errs += 1; print("err", s["name"], r["err"], flush=True) if errs < 30 else None; continue
            buf[s["split"]].append((s, r))
            if (i + 1) % 500 == 0: print(f"{i+1}/{len(specs)} tasks, {time.time()-t0:.0f}s, {errs} errors", flush=True)
            if time.time() - t0 > budget: print(f"time budget hit after {i+1} tasks; keeping what is done (only practice tasks are cut)", flush=True); break
    tag = "smoke_" if smoke else ""
    for sp, rows in buf.items():
        if not rows: continue
        S = [s for s, _ in rows]; R = [r for _, r in rows]
        kw = dict(tok=np.stack([r["tok"] for r in R]), glance=np.stack([r["glance"] for r in R]), M=np.stack([r["M"] for r in R]), ari=np.stack([r["ari"] for r in R]))
        np.savez(f"data/tasks/{tag}{sp}.npz", **kw)
        json.dump([dict(s, k=int(r["k"]), n=int(r["n"]), sec=round(r["sec"], 2)) for s, r in rows], open(f"data/tasks/{tag}{sp}.json", "w"))
        lab = {s["name"]: r["labels"].tolist() for s, r in rows if "labels" in r}
        if lab: json.dump(lab, open(f"data/tasks/{tag}{sp}_labels.json", "w"))
        print(sp, len(rows), "tasks saved", flush=True)
    print(f"TASKS DONE in {time.time()-t0:.0f}s, {errs} errors; mean {np.mean([r['sec'] for rows in buf.values() for _, r in rows]):.1f}s per task")
