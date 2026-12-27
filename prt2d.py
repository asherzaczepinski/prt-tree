# PRT Tree 2-D (Dec 25): two learned clusterers trained side by side on made-up 2-D sets, tested on the 143 two-D sets.
#   A  = the old PRT v2 design (each point listens to its 16 neighbours, no positions, flat detector slots), trained the
#        right way for 2-D: 64 detectors (was 16), practice sets with up to 50 groups, ~3 hours.
#   B  = the new design:
#        - every point attends to every point; pair geometry (relative distance, neighbour links, shared neighbours,
#          direction alignment) steers the attention
#        - inputs: x/y (rotated at random in practice), neighbour distances, crowding at 6 zooms, rim score, local direction
#        - a "situation" signal pooled over the whole set: tricky touching groups (told apart only by crowding, shape or
#          direction) vs normal clusters; trained with its own small loss and fed to the merge step
#        - TREE: 96 leaf detectors grab small pure pieces, the leaves talk to each other, then a merge head scores every
#          pair of pieces (links between them, crowding at the boundary vs inside, direction match, crowding gap, centre gap)
#          and pieces join bottom-up like branches until no merge is likely -> the number of groups comes free
#        - a second read-out (every pair of points: same group or not, then join) is kept; val picks the read-out
#   Neither model is told the number of groups and neither uses silhouette. The 143 test sets are never practised on.
#   Rival that must be beaten: k-means with silhouette choosing K from 2 to 60.
import os, re, sys, json, time, math, argparse, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from scipy.spatial.distance import cdist
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
K_NB, S_A, S_B = 16, 64, 96
def cores():
    """CPUs this box may really use (rented boxes show the host's 192 cores but cap us with a quota)"""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max": n = min(n, max(1, int(int(q) / int(p))))
    except Exception: pass
    return n
XY, LD, FZ, RIM, R2, DIR = slice(0, 2), slice(2, 18), slice(18, 24), 24, 25, slice(26, 29)
NPF_B, NPAIR, NLEAF = 29, 8, 7

def rot(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s], [s, c]])

# ---------------- made-up 2-D datasets ----------------
# a "unit" is one thing placed in the plane: one group (blob, ring, curve...) or a few groups that belong together
# (nested rings, moons, spirals, and the tricky touching kinds). Units are placed so they do not overlap.
def u_blob(rng, c):
    s = np.exp(rng.normal(0, .3, 2)) * (np.array([1, rng.uniform(.2, .6)]) if rng.random() < .3 else 1)
    Z = rng.standard_t(4, (c[0], 2)).clip(-4, 4) if rng.random() < .2 else rng.normal(0, 1, (c[0], 2))
    return (Z * s) @ rot(rng.uniform(0, np.pi)).T, np.zeros(c[0], int), 2.3 * float(np.max(s)), False
def u_flat(rng, c):
    if rng.random() < .5: r = np.sqrt(rng.uniform(0, 1, c[0])); u = rng.uniform(0, 2 * np.pi, c[0]); P = np.c_[r * np.cos(u), r * np.sin(u)] * 1.6; R = 1.7
    else: a = rng.uniform(1, 2.2); P = rng.uniform(-1, 1, (c[0], 2)) * [a, 1.6 / a] @ rot(rng.uniform(0, np.pi)).T; R = 1.05 * math.hypot(a, 1.6 / a)
    return P, np.zeros(c[0], int), R, False
def u_ring(rng, c):
    R = rng.uniform(1.5, 3); w = R * rng.uniform(.03, .1); arc = rng.uniform(.65, 1) * 2 * np.pi; u = rng.uniform(0, arc, c[0]); r = R + rng.normal(0, w, c[0])
    return np.c_[r * np.cos(u), r * np.sin(u)] @ rot(rng.uniform(0, 2 * np.pi)).T, np.zeros(c[0], int), R + 3 * w, False
def u_curve(rng, c):
    L, A, f, w = rng.uniform(3, 6), rng.uniform(.3, 1.5), rng.choice([1, 1.5, 2]), rng.uniform(.05, .2); t = rng.uniform(0, 1, c[0])
    P = np.c_[L * (t - .5), A * np.sin(np.pi * f * t + rng.uniform(0, 6))] + rng.normal(0, w, (c[0], 2))
    return P @ rot(rng.uniform(0, np.pi)).T, np.zeros(c[0], int), L / 2 + A + .3, False
def u_nested(rng, c):
    R = rng.uniform(2, 3); w = R * rng.uniform(.03, .08); u = rng.uniform(0, 2 * np.pi, c[0]); r = R + rng.normal(0, w, c[0]); P0 = np.c_[r * np.cos(u), r * np.sin(u)]
    if rng.random() < .5: P1 = rng.normal(0, R * rng.uniform(.08, .18), (c[1], 2))
    else: R2_ = R * rng.uniform(.3, .55); u = rng.uniform(0, 2 * np.pi, c[1]); r = R2_ + rng.normal(0, w, c[1]); P1 = np.c_[r * np.cos(u), r * np.sin(u)]
    return np.r_[P0, P1], np.r_[np.zeros(c[0], int), np.ones(c[1], int)], R + 3 * w, False
def u_moons(rng, c):
    w = rng.uniform(.04, .12); u0 = rng.uniform(0, np.pi, c[0]); u1 = rng.uniform(0, np.pi, c[1])
    P = np.r_[np.c_[np.cos(u0), np.sin(u0)], np.c_[1 - np.cos(u1), .5 - np.sin(u1)]] - [.5, .25]
    return (P + rng.normal(0, w, P.shape)) * 1.5 @ rot(rng.uniform(0, 2 * np.pi)).T, np.r_[np.zeros(c[0], int), np.ones(c[1], int)], 2.6, False
def u_spirals(rng, c):
    m = len(c); turns = rng.uniform(.6, 1.4); Ps, ys = [], []
    for k, ck in enumerate(c):
        t = rng.uniform(0, 1, ck) ** .8; th = t * turns * 2 * np.pi + 2 * np.pi * k / m; r = .3 + 3 * t
        Ps.append(np.c_[r * np.cos(th), r * np.sin(th)] + rng.normal(0, rng.uniform(.04, .1), (ck, 2)) * (1 + r[:, None] * .2)); ys.append(np.full(ck, k))
    return np.vstack(Ps), np.concatenate(ys), 3.6, False
# tricky touching kinds: the two groups touch, and only crowding, direction or shape tells them apart
def _split_region(rng, m):
    """m points spread evenly in a disk or rectangle, plus which side of a random line each falls on"""
    if rng.random() < .5: r = np.sqrt(rng.uniform(0, 1, m)); u = rng.uniform(0, 2 * np.pi, m); P = np.c_[r * np.cos(u), r * np.sin(u)] * 2.2; R = 2.3
    else: a = rng.uniform(1.2, 2); P = rng.uniform(-1, 1, (m, 2)) * [2.2 * a / 1.6, 2.2 / a]; R = 1.05 * math.hypot(2.2 * a / 1.6, 2.2 / a)
    th = rng.uniform(0, np.pi); off = rng.uniform(-.5, .5); side = (P @ [math.cos(th), math.sin(th)] > off).astype(int); return P, side, R, th
def u_density_split(rng, c):
    """one region cut in two; one side is 1.5-4x more crowded"""
    ratio = rng.uniform(1.5, 4); P, side, R, _ = _split_region(rng, 6000); n = sum(c); fa = side.mean()
    na = int(round(n * ratio * fa / (ratio * fa + (1 - fa)))); na = min(max(na, 4), n - 4)
    ia = rng.choice(np.where(side == 1)[0], na, replace=False); ib = rng.choice(np.where(side == 0)[0], n - na, replace=False)
    Q = np.r_[P[ia], P[ib]] + rng.normal(0, .03, (n, 2)); return Q @ rot(rng.uniform(0, 2 * np.pi)).T, np.r_[np.zeros(na, int), np.ones(n - na, int)], R, True
def u_dir_split(rng, c):
    """one region cut in two; each side is filled with short dashes, the two sides' dashes point different ways"""
    a = rng.uniform(0, np.pi); b = a + rng.choice([-1, 1]) * rng.uniform(np.radians(35), np.radians(90)); Pc, side, R, _ = _split_region(rng, 4000)
    Ps, ys = [], []
    for g, ang, cnt in ((0, a, c[0]), (1, b, c[1])):
        pool = Pc[side == g]; pts = []
        while sum(len(p) for p in pts) < cnt:
            ctr = pool[rng.integers(len(pool))]; L = rng.uniform(.35, .7); k = int(rng.integers(4, 8)); t = np.linspace(-L / 2, L / 2, k)
            seg = ctr + np.c_[t * math.cos(ang), t * math.sin(ang)] + rng.normal(0, .02, (k, 2)); pts.append(seg)
        Ps.append(np.vstack(pts)[:cnt]); ys.append(np.full(cnt, g))
    return np.vstack(Ps), np.concatenate(ys), R + .3, True
def u_cross_bands(rng, c):
    """two stretched bands meeting at an angle (T or L junction): they touch, their directions differ"""
    L1, W1 = rng.uniform(4, 6), rng.uniform(.3, .6); P0 = rng.uniform(-.5, .5, (c[0], 2)) * [L1, W1]
    ang = rng.uniform(np.radians(40), np.radians(90)) * rng.choice([-1, 1]); L2, W2 = rng.uniform(2.5, 4), rng.uniform(.3, .6)
    base = np.array([rng.uniform(-.4, .4) * L1, W1 / 2 + rng.uniform(0, .08)]); d = np.array([math.cos(np.pi / 2 - ang), math.sin(np.pi / 2 - ang)]); nrm = np.array([-d[1], d[0]])
    t = rng.uniform(0, L2, c[1]); s = rng.uniform(-.5, .5, c[1]) * W2; P1 = base + t[:, None] * d + s[:, None] * nrm
    P1 = P1[P1[:, 1] > W1 / 2] if (P1[:, 1] > W1 / 2).sum() >= 4 else P1   # never inside the first band
    P = np.r_[P0, P1] + rng.normal(0, .02, (len(P0) + len(P1), 2)); P -= P.mean(0)
    return P @ rot(rng.uniform(0, 2 * np.pi)).T, np.r_[np.zeros(len(P0), int), np.ones(len(P1), int)], L1 / 2 + L2, True
# Dec 26 "better data" (v2): three new shapes, a mixed mode (any shapes, very different sizes and crowding side by side,
# up to 15% background noise) and real labelled data (115 real embedding sets from Learning to Cluster: images, text, cells)
# seen through 2-D views where the classes are visible
def _rad(P): return float(np.percentile(np.linalg.norm(P, axis=1), 95)) + .25
def u_warp(rng, c):
    """a blob bent by a smooth random warp: beans, bananas, commas"""
    P = rng.normal(0, 1, (c[0], 2)) * np.exp(rng.normal(0, .3, 2)); W = rng.normal(0, .8, (2, 2)); P = P + rng.uniform(.3, 1.2) * np.sin(P @ W + rng.uniform(0, 2 * np.pi, 2)); P -= P.mean(0)
    return P @ rot(rng.uniform(0, np.pi)).T, np.zeros(c[0], int), _rad(P), False
def u_strand(rng, c):
    """a wandering strand, like a path"""
    k = 40; th = np.cumsum(rng.normal(0, .35, k)) + rng.uniform(0, 2 * np.pi); path = np.cumsum(np.c_[np.cos(th), np.sin(th)] * .15, 0); path -= path.mean(0)
    t = rng.uniform(0, k - 1, c[0]); i = np.floor(t).astype(int); f = (t - i)[:, None]; P = path[i] * (1 - f) + path[np.minimum(i + 1, k - 1)] * f + rng.normal(0, rng.uniform(.03, .1), (c[0], 2))
    return P, np.zeros(c[0], int), _rad(P), False
def u_comet(rng, c):
    """a crowded head that thins out into a tail"""
    t = rng.exponential(rng.uniform(.5, 1.5), c[0]); P = np.c_[t, rng.normal(0, .25 + .25 * t, c[0])]; P -= P.mean(0)
    return P @ rot(rng.uniform(0, 2 * np.pi)).T, np.zeros(c[0], int), _rad(P), False
REAL = None
def real2d(rng, filt=True):
    """2-15 classes of a real labelled set, 100-260 points, seen through a 2-D view; kept only if the classes are visible (85%+ of
    points have a 5-neighbour majority of their own class)"""
    global REAL
    if REAL is None: z = np.load(os.path.join(HERE, "data/real16.npz")); REAL = [(z[f"X{i}"], z[f"y{i}"]) for i in range(int(z["count"]))]
    for _ in range(25):
        X, y = REAL[rng.integers(len(REAL))]; cl = np.unique(y); k = int(rng.integers(2, min(len(cl), 15) + 1)); pick = rng.choice(cl, k, replace=False)
        n = int(rng.integers(100, 261)); w = rng.dirichlet(np.ones(k) * rng.choice([.5, 2, 8])); idx = []
        for c_, wc in zip(pick, w): pool = np.flatnonzero(y == c_); idx.append(rng.choice(pool, min(len(pool), max(4, int(round(wc * n)))), replace=False))
        idx = np.concatenate(idx); Z = X[idx].astype(np.float64); Z -= Z.mean(0); yy = np.unique(y[idx], return_inverse=True)[1]; how = rng.random()
        if how < .4:   # the 2 directions that pull the classes apart most (Fisher)
            Sw = sum(np.cov(Z[yy == g].T) * (yy == g).sum() for g in range(k) if (yy == g).sum() > 2) + 1e-3 * np.eye(Z.shape[1]); mu = np.array([Z[yy == g].mean(0) for g in range(k)])
            ev, V = np.linalg.eig(np.linalg.solve(Sw, (mu - mu.mean(0)).T @ (mu - mu.mean(0)))); V = V[:, np.argsort(-ev.real)].real
            V = np.linalg.qr(np.c_[V[:, :1], V[:, 1:2] if k > 2 else np.linalg.svd(Z, full_matrices=False)[2][0][:, None]])[0]
        elif how < .7: V = np.linalg.svd(Z, full_matrices=False)[2][:2].T   # the 2 directions of biggest spread
        else: Vt = np.linalg.svd(Z, full_matrices=False)[2][:6]; V = Vt.T @ np.linalg.qr(rng.normal(size=(len(Vt), 2)))[0]   # a random view of the top 6 (fewer if the set has fewer)
        P = Z @ V
        if not np.isfinite(P).all() or P.std() < 1e-9: continue
        P = P / P.std(); nb = np.argsort(cdist(P, P), 1)[:, 1:6]; agree = (np.array([np.bincount(yy[r], minlength=k).argmax() for r in nb]) == yy).mean()
        if agree >= .85 or not filt: return P, yy, float(agree < .95)
    return None
DATAV = "v1"   # which practice data: v1 = the generator as of the tool test, v2 = + new shapes, mixed mode, real data
MODE_P = [.2, .13, .17, .15, .25, .10]   # blobs, tiny, tinytouch, shapes, tricky, overlap
MODE_PK = [.15, .25, .27, .11, .14, .08]   # manyk: about half the sets have 8-50 groups (plain v1: 30%)
MODE_P2 = [.11, .07, .09, .09, .14, .06, .19, .25]   # v2: + mixed, real
UNITS = dict(blob=(u_blob, 1), flat=(u_flat, 1), ring=(u_ring, 1), curve=(u_curve, 1), nested=(u_nested, 2), moons=(u_moons, 2),
             spirals=(u_spirals, None), dens=(u_density_split, 2), dirs=(u_dir_split, 2), bands=(u_cross_bands, 2), warp=(u_warp, 1), strand=(u_strand, 1), comet=(u_comet, 1))

def synth2d(rng, loose_out=None, rec=None):
    """returns X (n x 2), y, tricky (1 = has touching groups told apart only by crowding / direction / shape, or thin bridges)"""
    # Dec 26 fix: + many tiny clusters pressed together (sipu a2 / s4 / st900 lost to snowballs) and some overlapping clouds (g2mg / h2mg)
    n = int(rng.integers(100, 261)); v2 = DATAV == "v2"
    if rec is not None: mode = rec["mode"]
    else: mode = rng.choice(["blobs", "tiny", "tinytouch", "shapes", "tricky", "overlap", "mixed", "real"], p=MODE_P2) if v2 else rng.choice(["blobs", "tiny", "tinytouch", "shapes", "tricky", "overlap"], p=MODE_PK if "manyk" in globals().get("ABL", ()) else MODE_P)
    if mode == "real":
        r = real2d(rng)
        if r is not None:
            synth2d.last_mode = mode
            if loose_out is not None: loose_out.append(np.zeros(len(r[0]), np.float32))
            return r
        mode = "mixed"
    if mode in ("tiny", "tinytouch"): n = int(rng.integers(180, 261))
    K = int({"blobs": rng.integers(2, 13), "tiny": rng.integers(12, 51), "tinytouch": rng.integers(8, 41), "shapes": rng.integers(2, 9), "tricky": rng.integers(2, 9), "overlap": rng.integers(2, 7), "mixed": rng.integers(2, 16)}[mode]); K = min(K, n // 5)
    if rec is not None: K = int(min(max(2, round(rec["K"] * math.exp(rng.normal(0, .1)))), n // 5))
    kinds = []; g = 0
    if mode == "tricky":
        for _ in range(int(rng.integers(1, 3))):
            if g + 2 <= max(K, 2): kinds.append(str(rng.choice(["dens", "dirs", "bands"]))); g += 2
    while g < K:
        if mode in ("blobs", "tiny", "tinytouch", "overlap"): kd = str(rng.choice(["blob", "blob", "flat"])) if mode != "overlap" else "blob"
        elif mode == "mixed": kd = str(rng.choice(["blob", "flat", "ring", "curve", "nested", "moons", "spirals", "warp", "strand", "comet", "warp", "comet"]))
        else: kd = str(rng.choice(["blob", "flat", "ring", "curve", "nested", "moons", "spirals"] + (["warp", "strand", "comet"] if v2 else [])))
        need = UNITS[kd][1] or int(rng.integers(2, 4))
        if g + need > K: kd, need = "blob", 1
        kinds.append((kd, need) if kd == "spirals" else kd); g += need
    K = g; tricky = mode in ("tricky", "tinytouch", "overlap"); synth2d.last_mode = mode
    touch = mode == "tinytouch" or (mode == "tricky" and rng.random() < .6) or (mode == "mixed" and rng.random() < .35); sep = rng.uniform(.85, 1.05) if touch else rng.uniform(1.1, 1.8 if mode != "tiny" else 2.2)
    if mode == "overlap": sep = rng.uniform(.45, .85)   # clouds may overlap; each point keeps the label of the cloud it came from
    if rec is not None: touch = rec["pack"]; sep = rec["sep"] * math.exp(rng.normal(0, .05))
    n_noise = int(n * rng.uniform(.02, .05)) if rng.random() < .25 else 0
    if mode == "mixed" and rng.random() < .4: n_noise = int(n * rng.uniform(.03, .15))
    if rec is not None: n_noise = int(n * rec["noise"])
    bridge = mode in ("tricky",) and rng.random() < .5; n_br = int(n * rng.uniform(.03, .07)) if bridge else 0
    m = n - n_noise - n_br; w = rng.dirichlet(np.ones(K) * (rec["alpha"] if rec is not None else rng.choice([.3, .8, 2, 8] if v2 else [.8, 2, 8]))); cnt = np.maximum(4, np.floor(w * m)).astype(int)
    while cnt.sum() > m: cnt[cnt.argmax()] -= 1
    cnt[rng.integers(K)] += m - cnt.sum()
    Ps, ys, radii, at = [], [], [], 0
    for kd in kinds:
        name, need = (kd if isinstance(kd, tuple) else (kd, UNITS[kd][1]))
        P, yl, R, tr = UNITS[name][0](rng, list(cnt[at:at + need])); s = math.exp(rng.normal(0, rec["ssig"] if rec is not None else .6 if mode == "mixed" else .35 if mode not in ("tiny", "tinytouch") else .2))
        Ps.append(P * s); ys.append(yl + at); radii.append(R * s); at += need; tricky = tricky or tr
    # place units one by one at random spots, never closer than sep x (sum of radii)
    Lb = math.sqrt(sum((2 * r) ** 2 for r in radii)) * 1.2; ctrs = []
    pack = touch or mode == "overlap"   # Dec 26: packed tight around the middle, so groups really press together (before, "touching" only set a minimum gap)
    for i, R in enumerate(radii):
        ok = []
        for t in range(2000):
            if t and t % 300 == 0: Lb *= 1.15
            c = rng.uniform(-Lb / 2, Lb / 2, 2)
            if all(np.hypot(*(c - c2)) >= sep * (R + r2) for c2, r2 in zip(ctrs, radii)):
                ok.append(c)
                if not pack or len(ok) >= 60: break
        c = min(ok, key=lambda v: np.hypot(*v)) if pack and ok else (ok[0] if ok else c)
        ctrs.append(c)
    X = np.vstack([P + c for P, c in zip(Ps, ctrs)]); y = np.concatenate(ys); m0 = len(X)
    if bridge and K >= 2:   # a thin bridge between two neighbouring groups; each half belongs to the nearer group
        G = [X[y == k].mean(0) for k in range(K)]; Dg = cdist(G, G) + np.eye(K) * 1e9; a, b = np.unravel_index(Dg.argmin(), Dg.shape)
        Da = cdist(X[y == a], X[y == b]); i, j = np.unravel_index(Da.argmin(), Da.shape); pa, pb = X[y == a][i], X[y == b][j]
        t = rng.uniform(0, 1, n_br); L = np.hypot(*(pb - pa)) + 1e-9; nrm = np.array([-(pb - pa)[1], (pb - pa)[0]]) / L
        Bp = pa + t[:, None] * (pb - pa) + rng.normal(0, .04 * L, n_br)[:, None] * nrm; X = np.r_[X, Bp]; y = np.r_[y, np.where(t < .5, a, b)]
    if n_noise:
        Nz = rng.uniform(X.min(0), X.max(0), (n_noise, 2)); y = np.r_[y, y[cdist(Nz, X).argmin(1)]]; X = np.r_[X, Nz]
    if loose_out is not None: lz = np.zeros(len(X), np.float32); lz[m0:] = 1; loose_out.append(lz)   # loose = bridge and scattered noise points
    _, y = np.unique(y, return_inverse=True); return X, y, float(tricky)

# Dec 26 "evolving practice data" (evo): a population of recipes, each fixing the generator's knobs (kind of set, number of groups,
# spacing, noise, unevenness of group sizes, size spread, packed or not). During training C is tested on fresh sets from every recipe;
# recipes it fails on (and whose groups are still visibly separate) get practised more and spawn mutated children, easy ones are
# replaced. Only made-up sets are ever used: the benchmark sets play no part.
EVO_MODES = ["blobs", "tiny", "tinytouch", "shapes", "tricky", "overlap", "mixed"]
def random_recipe(rng):
    mode = str(rng.choice(EVO_MODES, p=np.r_[MODE_P, .08] / np.sum(np.r_[MODE_P, .08])))
    K = int({"blobs": rng.integers(2, 13), "tiny": rng.integers(12, 51), "tinytouch": rng.integers(8, 41), "shapes": rng.integers(2, 9), "tricky": rng.integers(2, 9), "overlap": rng.integers(2, 7), "mixed": rng.integers(2, 16)}[mode])
    pack = bool(mode in ("tinytouch", "overlap") or (mode == "tricky" and rng.random() < .6) or (mode == "mixed" and rng.random() < .35))
    sep = float(rng.uniform(.45, .85) if mode == "overlap" else rng.uniform(.85, 1.05) if pack else rng.uniform(1.1, 2.2 if mode == "tiny" else 1.8))
    return dict(mode=mode, K=K, sep=round(sep, 3), pack=pack, noise=float(rng.choice([0, 0, 0, .03, .08])), alpha=float(rng.choice([.3, .8, 2, 8])),
                ssig=float(.2 if mode in ("tiny", "tinytouch") else .6 if mode == "mixed" else .35))
def mutate_recipe(r, rng):
    r = dict(r)
    if rng.random() < .1: r["mode"] = str(rng.choice(EVO_MODES))
    r["K"] = int(np.clip(round(r["K"] * math.exp(rng.normal(0, .25))), 2, 52)); r["sep"] = round(float(np.clip(r["sep"] * math.exp(rng.normal(0, .12)), .45, 2.5)), 3)
    r["noise"] = round(float(np.clip(r["noise"] + rng.normal(0, .02), 0, .2)), 3); r["ssig"] = round(float(np.clip(r["ssig"] + rng.normal(0, .08), .05, .8)), 3)
    if rng.random() < .2: r["alpha"] = float(rng.choice([.3, .8, 2, 8]))
    if rng.random() < .1: r["pack"] = not r["pack"]
    return r
def reach(X, y):
    """share of points whose 5 nearest neighbours are mostly from their own group (low = the groups aren't visibly separate)"""
    nb = np.argsort(cdist(X, X), 1)[:, 1:6]; k = int(y.max()) + 1
    return float((np.array([np.bincount(y[r], minlength=k).argmax() for r in nb]) == y).mean())

# ---------------- B's per-point inputs ----------------
def featsB(X):
    X = np.asarray(X, np.float64); X = X - X.mean(0); X = X / (np.sqrt((X ** 2).sum(1).mean()) + 1e-12)
    X = X + np.random.default_rng(0).normal(0, 1e-6, X.shape); n = len(X); D = cdist(X, X); o = np.argsort(D, 1); k = min(K_NB, n - 1)
    idx = o[:, 1:k + 1]; dist = np.take_along_axis(D, idx, 1)
    if k < K_NB: idx = np.c_[idx, np.repeat(idx[:, -1:], K_NB - k, 1)]; dist = np.c_[dist, np.repeat(dist[:, -1:], K_NB - k, 1)]
    ld = np.log(dist / (np.median(dist[:, -1]) + 1e-12) + 1e-6); gap = np.median(D[np.arange(n), o[:, min(7, n - 1)]]) + 1e-12
    F = np.stack([np.log(np.exp(-D ** 2 / (2 * (gap * .5 * 2 ** t) ** 2)).sum(1)) for t in range(6)], 1); F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    off = X[idx].mean(1) - X; rim = np.linalg.norm(off, axis=1) / (dist.mean(1) + 1e-9); r2 = np.log(dist[:, 1] / (dist[:, 0] + 1e-9) + 1e-9)
    offs = X[idx] - X[:, None, :]; C = np.einsum("nki,nkj->nij", offs, offs) / K_NB; ev, evec = np.linalg.eigh(C)
    th = np.arctan2(evec[:, 1, 1], evec[:, 0, 1]); an = (ev[:, 1] - ev[:, 0]) / (ev.sum(1) + 1e-12)   # local direction (doubled angle) and how stretched
    pf = np.c_[X, ld, F, rim, r2, an * np.cos(2 * th), an * np.sin(2 * th), an].astype(np.float32)
    return np.clip(np.nan_to_num(pf), -10, 10)

NPF_C = 2 + 2 * K_NB + 1
def featsC(X, frame=False):
    """model C's raw input per point: where it is (in typical-gap units, for the rotary positions) and its neighbourhood patch:
    its 16 nearest neighbours' offsets in units of its own gap, plus that gap (log, vs. the set's typical gap). No hand-made tools."""
    X = np.asarray(X, np.float64); mu = X.mean(0); X = X - mu; sc = np.sqrt((X ** 2).sum(1).mean()) + 1e-12; X = X / sc; X = X + np.random.default_rng(0).normal(0, 1e-6, X.shape)
    n = len(X); D = cdist(X, X); k = min(K_NB, n - 1); idx = np.argsort(D, 1)[:, 1:k + 1]
    if k < K_NB: idx = np.c_[idx, np.repeat(idx[:, -1:], K_NB - k, 1)]
    off = X[idx] - X[:, None, :]; g = np.linalg.norm(off, axis=-1).mean(1) + 1e-9; G = np.median(g)
    pf = np.clip(np.nan_to_num(np.c_[X / G, (off / g[:, None, None]).reshape(n, -1), np.log(g / G)]), -300, 300).astype(np.float32)
    return (pf, mu, sc, G) if frame else pf
NHOLE = 16
def make_pre_item(seed):
    """self-supervised practice (no answers, Model E): a set with a hole cut out around a random point (8-20% of the points);
    the model is told only where the hole's centre is and must say where the missing points were. Sets come from the v2
    generator and from real labelled data seen in 2-D WITHOUT the 'classes must be visible' filter (labels are never used)."""
    global DATAV
    rng = np.random.default_rng(seed); old = DATAV; DATAV = "v2"
    try:
        while True:   # redraw tiny sets: cutting the hole out of a 5-point set leaves 1 point and breaks featsC
            r = real2d(rng, filt=False) if rng.random() < .35 else None; X = r[0] if r is not None else synth2d(rng)[0]
            if len(X) >= 40: break
    finally: DATAV = old
    X = X @ rot(rng.uniform(0, 2 * np.pi)).T * (np.array([1, -1]) if rng.random() < .5 else 1); n = len(X)
    c = int(rng.integers(n)); m = max(4, int(n * rng.uniform(.08, .2))); hole = np.argsort(((X - X[c]) ** 2).sum(1))[:m]
    pf, mu, sc, G = featsC(np.delete(X, hole, 0), frame=True); T = (X[hole] - mu) / sc / G; hc = T.mean(0)
    assert pf.ndim == 2 and len(pf) >= 8, pf.shape
    return dict(pf=pf, hc=hc.astype(np.float32), hole=(T - hc).astype(np.float32))

def make_item(seed, which, rec=None):
    rng = np.random.default_rng(seed); lo = []; X, y, tr = synth2d(rng, lo, rec)
    if which in ("B", "C", "D"):
        X = X @ rot(rng.uniform(0, 2 * np.pi)).T * (np.array([1, -1]) if rng.random() < .5 else 1); return dict(pf=(featsB if which == "B" else featsC)(X), y=y.astype(np.int64), tr=tr, lz=lo[0])
    import prt_tree2 as P2; pf, idx, ef = P2.feats(X); return dict(pf=pf, idx=idx, ef=ef, y=y.astype(np.int64), tr=tr)

def sweep(lab_l, S, w, minpts):
    """crumb sweep: a group with fewer than minpts points joins the group it is most glued to (size-weighted average glue)"""
    lab_l = np.asarray(lab_l).copy()
    while True:
        G = np.unique(lab_l); sz = np.array([w[lab_l == g].sum() for g in G])
        if len(G) < 2 or sz.min() >= minpts: return np.unique(lab_l, return_inverse=True)[1]
        g = G[sz.argmin()]; a = lab_l == g
        sc = [(S[np.ix_(a, lab_l == h)] * w[a][:, None] * w[lab_l == h][None]).sum() / (w[a].sum() * w[lab_l == h].sum()) if h != g else -1 for h in G]
        lab_l[a] = G[int(np.argmax(sc))]

def drop_cut(merges, m, lo=.2, hi=.95):
    """cut the tree where the glue score falls most sharply (instead of at one fixed number). Returns leaf -> group.
    A cut before merge i counts only if the last merge made was fairly sure (>= lo) and the refused one is not sure (<= hi)."""
    sc = [1.] + [x[2] for x in merges] + [0.]
    best = max(((sc[i - 1] - sc[i], i) for i in range(1, len(sc)) if sc[i - 1] >= lo and sc[i] <= hi), default=(0, 1)); k = best[1]
    grp = list(range(m))
    for i, j, _ in merges[:k - 1]: grp = [i if g == j else g for g in grp]
    return np.unique(grp, return_inverse=True)[1]

def agglom(S, w, thr):
    """bottom-up merging of leaves: repeatedly join the two branches with the highest size-weighted average merge score.
    Returns the leaf -> group map at the first point where the best score falls below thr, and every merge (the tree)."""
    m = len(w); act = list(range(m)); sz = w.astype(float).copy(); ps = S * w[:, None] * w[None, :]; grp = list(range(m)); merges = []; cut = None
    while len(act) > 1:
        a = np.array(act); av = ps[np.ix_(a, a)] / (sz[a][:, None] * sz[a][None, :]); np.fill_diagonal(av, -1); i, j = np.unravel_index(av.argmax(), av.shape); sc = av[i, j]; i, j = a[i], a[j]
        if sc < thr and cut is None: cut = list(grp)
        ps[i, :] += ps[j, :]; ps[:, i] += ps[:, j]; sz[i] += sz[j]; act.remove(j); grp = [i if g == j else g for g in grp]; merges.append([int(i), int(j), float(sc)])
    if cut is None: cut = list(grp)
    _, lab = np.unique(cut, return_inverse=True); return lab, merges

if __name__ == "__main__":
    import torch, torch.nn as nn, torch.nn.functional as Fn
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score as ari
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="B"); ap.add_argument("--out", default="out_prt2d"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--minutes", type=float, default=170); ap.add_argument("--baselines", action="store_true"); ap.add_argument("--compare", action="store_true")
    ap.add_argument("--abl", default="", help="switch tools off/on for the ablation: nodir, nodens, nosit, noedge, plus")
    ap.add_argument("--tag", default="", help="suffix for this run's files"); ap.add_argument("--ablcompare", action="store_true")
    ap.add_argument("--bench", default="data/bench2d.json", help="test sets; data/lockbox2d.json = the never-seen 32, scored once at the end (FINAL=1)")
    ap.add_argument("--full", action="store_true", help="lockbox: use up to 5,000 points per set instead of 260"); ap.add_argument("--evalonly", action="store_true", help="skip training, score the saved model")
    ap.add_argument("--pretrain", type=float, default=0, help="Model E: minutes of self-supervised pre-training (fill in the hole) before the clustering practice")
    ap.add_argument("--data", default="v1", help="practice data: v1 (as in the tool test) or v2 (+ new shapes, mixed mode, real data)")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); torch.manual_seed(int(os.environ.get("SEED", 0))); dev = "cuda" if torch.cuda.is_available() else "cpu"
    BL = json.load(open(os.path.join(HERE, args.bench))); BL = BL[:5] if args.smoke else BL
    SUF = "" if args.bench == "data/bench2d.json" else "_" + os.path.basename(args.bench).split("2d")[0] + ("full" if args.full else "")
    if ("lockbox" in args.bench or "sealed" in args.bench) and os.environ.get("FINAL") != "1" and not args.smoke: sys.exit("the lockbox sets are scored once, at the very end (DECISIONS.md); set FINAL=1 to do it")
    if args.full: BL = [dict(b, P=b["PF"], L=b["LF"]) for b in BL]
    rng_b = np.random.default_rng(7)
    def boot(d):
        bs = np.array([d[rng_b.integers(0, len(d), len(d))].mean() for _ in range(10000)]); return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int((d > .01).sum()), int((d < -.01).sum())

    # ---------------- rivals on the test sets (no learning) ----------------
    if args.baselines:
        from joblib import Parallel, delayed
        def one(b):
            from sklearn.cluster import KMeans, HDBSCAN
            from sklearn.mixture import GaussianMixture
            from sklearn.metrics import silhouette_score
            from sklearn.neighbors import NearestNeighbors
            X = np.asarray(b["P"], float); y = np.unique(np.asarray(b["L"]), return_inverse=True)[1]; n = len(X); out = {}
            for tag, kmax in (("kmsil60", 60), ("kmsil10", 10)):
                best = None; t0 = time.time()
                for K in range(2, min(kmax, n // 2) + 1):
                    lab = KMeans(K, n_init=4, random_state=0).fit_predict(X); s = silhouette_score(X, lab)
                    if best is None or s > best[0]: best = (s, lab)
                out[tag] = best[1].tolist(); out["t_" + tag] = time.time() - t0
            t0 = time.time(); out["hdbscan5"] = HDBSCAN(min_cluster_size=5).fit_predict(X).tolist(); out["t_hdbscan5"] = time.time() - t0
            t0 = time.time(); best = None                        # Gaussian mixture, number of groups by BIC (1-30)
            for K in range(1, min(30, n // 5) + 1):
                g = GaussianMixture(K, n_init=2, random_state=0).fit(X); bic = g.bic(X)
                if best is None or bic < best[0]: best = (bic, g.predict(X))
            out["gmmbic"] = best[1].tolist(); out["t_gmmbic"] = time.time() - t0
            t0 = time.time(); best = None; from scipy.cluster.hierarchy import linkage, fcluster; Z = linkage(X, "ward")   # Ward tree, cut by silhouette (K 2-60)
            for K in range(2, min(60, n // 2) + 1):
                lab = fcluster(Z, K, "maxclust"); s = silhouette_score(X, lab) if len(np.unique(lab)) > 1 else -1
                if best is None or s > best[0]: best = (s, lab)
            out["wardsil"] = best[1].tolist(); out["t_wardsil"] = time.time() - t0
            import genieclust; t0 = time.time(); best = None   # Genie (Gagolewski; best known on these benchmarks when told K), K by silhouette 2-60
            for K in range(2, min(60, n // 2) + 1):
                lab = genieclust.Genie(n_clusters=K, gini_threshold=.3).fit_predict(X); s = silhouette_score(X, lab) if len(np.unique(lab)) > 1 else -1
                if best is None or s > best[0]: best = (s, lab)
            out["geniesil"] = best[1].tolist(); out["t_geniesil"] = time.time() - t0
            out["genietrueK"] = genieclust.Genie(n_clusters=max(2, len(np.unique(y[np.asarray(b["L"]) >= 0]))), gini_threshold=.3).fit_predict(X).tolist()   # TOLD the true K: a ceiling, not a rival
            idx = NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[1][:, 1:]; out["overlap"] = float((np.array([np.bincount(y[r], minlength=y.max() + 1).argmax() for r in idx]) != y).mean())
            return out
        R = Parallel(n_jobs=cores())(delayed(one)(b) for b in BL)
        for r, b in zip(R, BL): r["name"] = b["name"]; r.update({f"ari_{t}": float(ari(b["L"], r[t])) for t in ("kmsil60", "kmsil10", "hdbscan5")})
        for r, b in zip(R, BL): r.update({f"ari_{t}": float(ari(b["L"], r[t])) for t in ("gmmbic", "wardsil", "geniesil", "genietrueK")})
        json.dump(R, open(f"{args.out}/baselines{SUF}.json", "w"))
        print(f"baselines{SUF}: " + ", ".join(f"{t} {np.mean([r['ari_' + t] for r in R]):.3f} ({np.mean([r['t_' + t] for r in R]):.2f}s/set)" for t in ("kmsil60", "kmsil10", "hdbscan5", "gmmbic", "wardsil", "geniesil"))); sys.exit(0)

    # ---------------- final scoreboard (after both models ran) ----------------
    if args.compare:
        Bs = {r["name"]: r for r in json.load(open(f"{args.out}/baselines.json"))}; names = [b["name"] for b in BL]; L = open(f"{args.out}/compare.txt", "w")
        def say(s): print(s); L.write(s + "\n")
        cols = {"k-means + silhouette (K 2-60)": [Bs[n]["ari_kmsil60"] for n in names], "k-means + silhouette (K 2-10)": [Bs[n]["ari_kmsil10"] for n in names], "HDBSCAN (min size 5)": [Bs[n]["ari_hdbscan5"] for n in names]}
        M = {}
        for w in ("A", "B"):
            f = f"{args.out}/results_{w}.json"
            if os.path.exists(f): r = json.load(open(f)); M[w] = {p["name"]: p for p in r["per_set"]}; cols[f"PRT {w} ({'old design, trained right' if w == 'A' else 'new design, tree merging'})"] = [M[w][n]["ari"] for n in names]
        clean = [i for i, n in enumerate(names) if Bs[n]["overlap"] < .1]
        for title, sel in (("ALL 143 two-D sets", list(range(len(names)))), (f"sets without heavy overlap ({len(clean)})", clean)):
            say(f"\n== {title} ==   (vs = minus k-means+silhouette K 2-60, 95% interval, wins-losses)")
            base = np.array(cols["k-means + silhouette (K 2-60)"])[sel]
            for k, v in sorted(cols.items(), key=lambda x: -np.mean(np.array(x[1])[sel])):
                a = np.array(v)[sel]; c = boot(a - base); say(f"  {a.mean():.3f}  {k:42s}" + ("" if "2-60" in k else f" vs {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] W-L {c[3]}-{c[4]}"))
        say("\n(for reference, earlier runs on the same sets: best picker 0.677, HDBSCAN as run then 0.667, PRT v2 0.620)")
        view = []
        for b in BL:
            nm = b["name"]; d = dict(name=nm, P=b["P"], L=b["L"], sil=Bs[nm]["kmsil60"], ari_sil=Bs[nm]["ari_kmsil60"])
            for w in M: d[w] = M[w][nm]["lab"]; d[f"ari_{w}"] = M[w][nm]["ari"]
            if "B" in M: d["leaf"] = M["B"][nm].get("leaf"); d["merges"] = M["B"][nm].get("merges"); d["thr"] = M["B"][nm].get("thr")
            view.append(d)
        json.dump(view, open(f"{args.out}/prt2d_view.json", "w")); say("COMPARE DONE"); sys.exit(0)

    if args.ablcompare:   # scoreboard: every variant (seeds averaged) vs silhouette and vs the reference, paired over the same sets
        Bs = {r["name"]: r for r in json.load(open(os.path.join(args.out, f"baselines{SUF}.json")))}; L = open(f"{args.out}/ablation{SUF}.txt", "w")
        def say(s): print(s); L.write(s + "\n")
        names = [b["name"] for b in BL]; sil = np.array([Bs[nm]["ari_kmsil60"] for nm in names]); V = {}
        for f in sorted(os.listdir(args.out)):   # results_B_<variant>[_s<seed>]<SUF>.json; base2 = base with seed 1
            if not (re.match(r"results_[BCD]_", f) and f.endswith(SUF + ".json")) or "old" in f: continue
            tag = f[10:-5 - len(SUF)] if SUF else f[10:-5]
            if not SUF and "_" in tag and not re.search(r"_s\d+$", tag): continue   # another test set's file
            var = "base" if tag == "base2" else re.sub(r"_s\d+$", "", tag); r = json.load(open(os.path.join(args.out, f)))
            V.setdefault(var, []).append((np.array([{p["name"]: p["ari"] for p in r["per_set"]}[nm] for nm in names]), r))
        clean = np.array([Bs[nm]["overlap"] < .1 for nm in names])   # sets whose true groups are reachable: under 10% of points have a 5-neighbour majority of another group
        say(f"== {len(names)} two-D sets{(' (' + SUF[1:] + ')') if SUF else ''}; {clean.sum()} of them without heavy overlap ('reachable') ==")
        say(f"   silhouette (K 2-60) = {sil.mean():.3f} all, {sil[clean].mean():.3f} reachable; vs = minus silhouette, 95% interval over sets, wins-losses")
        for t, lbl in (("kmsil10", "k-means + silhouette K 2-10"), ("hdbscan5", "HDBSCAN (min size 5)"), ("gmmbic", "Gaussian mixture, K by BIC"), ("wardsil", "Ward tree + silhouette K 2-60"), ("geniesil", "Genie + silhouette K 2-60"), ("genietrueK", "Genie TOLD the true K (ceiling)")):
            if "ari_" + t not in next(iter(Bs.values())): continue
            a = np.array([Bs[nm]["ari_" + t] for nm in names]); m, lo, hi, w, l = boot(a - sil)
            say(f"  {a.mean():.3f} ({a[clean].mean():.3f} reachable)  {lbl:32s} vs {m:+.3f} [{lo:+.3f}, {hi:+.3f}] W-L {w}-{l} | {np.mean([Bs[nm].get('t_' + t, 0) for nm in names]):.2f}s/set")
        ref = next((k for k in ("base", "base_v2") if k in V), next(iter(V)) if V else None); refa = np.mean([a for a, _ in V[ref]], 0) if ref else None
        say(f"\n-- PRT B variants (vs ref = minus '{ref}'; seeds = separate trainings, each set's score averaged over them; spread = how far apart the seeds' means are) --")
        for k, runs in sorted(V.items(), key=lambda t: -np.mean([a.mean() for a, _ in t[1]])):
            A_ = np.array([a for a, _ in runs]); a = A_.mean(0); rs = [r for _, r in runs]; m, lo, hi, w, l = boot(a - sil)
            sp = f"seeds {len(runs)}, spread {A_.mean(1).max() - A_.mean(1).min():.3f}" if len(runs) > 1 else "seeds 1"
            s_ = f"  {k:8s} {a.mean():.3f} ({a[clean].mean():.3f} reachable) [{sp}]  vs silhouette {m:+.3f} [{lo:+.3f}, {hi:+.3f}] W-L {w}-{l}"
            if ref and k != ref: m2, lo2, hi2, w2, l2 = boot(a - refa); s_ += f" | vs ref {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}] W-L {w2}-{l2}"
            kf = np.array([p["k_found"] for p in rs[0]["per_set"]]); kt = np.array([p["k_true"] for p in rs[0]["per_set"]])
            say(s_ + f" | right K {(kf == kt).mean():.0%} | val {np.mean([r.get('val_best', 0) for r in rs]):.3f} | read-out {'; '.join(sorted({str(r['chosen'][0]) + '@' + str(r['chosen'][1]) for r in rs}))} | {np.mean([r.get('sec_per_set', 0) for r in rs]):.2f}s/set")
        say("ABLATION DONE"); sys.exit(0)

    W = args.model; NAME = W + (("_" + args.tag) if args.tag else ""); ABL = set(args.abl.split(",")) - {""}; DATAV = args.data
    if W in ("C", "D"): ABL |= {"nosit"}   # C and D have no situation signal
    FEATS = featsC if W in ("C", "D") else featsB
    LOG = open(f"{args.out}/log_{NAME}.txt", "a")
    def log(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

    # ---------------- model A: PRT v2 design with 64 detectors ----------------
    import prt_tree2 as P2
    class NbrAttn(nn.Module):
        def __init__(s, d, h=4):
            super().__init__(); s.h, s.dh = h, d // h; s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
            s.eb = nn.Sequential(nn.Linear(P2.NEF, 32), nn.GELU(), nn.Linear(32, h)); s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); s.g = nn.Linear(d, d)
        def forward(s, x, idx, ef, mask):
            B, n, d = x.shape; q, k, v = s.qkv(s.ln1(x)).chunk(3, -1); gi = idx.reshape(B, n * K_NB, 1).expand(-1, -1, d)
            kn = k.gather(1, gi).view(B, n, K_NB, s.h, s.dh); vn = v.gather(1, gi).view(B, n, K_NB, s.h, s.dh)
            att = (q.view(B, n, 1, s.h, s.dh) * kn).sum(-1) / math.sqrt(s.dh) + s.eb(ef); w = att.softmax(2); out = (w[..., None] * vn).sum(2).reshape(B, n, d)
            x = x + s.o(out); mf = mask[..., None].float(); x = x + s.g((x * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1)); return x + s.ff(s.ln2(x))
    class Slots(nn.Module):
        """learned detector slots that compete for points (Slot Attention); returns point->slot logits and the slots"""
        def __init__(s, d, S, T_=3):
            super().__init__(); s.slots = nn.Parameter(torch.randn(S, d) * .5); s.T = T_; s.lnx, s.lns = nn.LayerNorm(d), nn.LayerNorm(d)
            s.q, s.k, s.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d); s.gru = nn.GRUCell(d, d); s.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        def forward(s, x, mask):
            xs = s.lnx(x); k, v = s.k(xs), s.v(xs); B, n, d = x.shape; sl = s.slots[None].expand(B, -1, -1).contiguous()
            for _ in range(s.T):
                a = (torch.einsum("bnd,bsd->bns", k, s.q(s.lns(sl))) / math.sqrt(d)).softmax(-1) * mask[..., None]
                upd = torch.einsum("bns,bnd->bsd", a / a.sum(1, keepdim=True).clamp(min=1e-6), v); sl = s.gru(upd.reshape(-1, d), sl.reshape(-1, d)).view(B, -1, d); sl = sl + s.mlp(sl)
            return torch.einsum("bnd,bsd->bns", k, s.q(s.lns(sl))) / math.sqrt(d), sl
    class ModelA(nn.Module):
        def __init__(s, d=128, L=6):
            super().__init__(); s.inp = nn.Sequential(nn.Linear(P2.NPF, d), nn.GELU(), nn.Linear(d, d)); s.layers = nn.ModuleList([NbrAttn(d) for _ in range(L)]); s.det = Slots(d, S_A)
        def forward(s, pf, idx, ef, mask):
            x = s.inp(pf)
            for l in s.layers: x = l(x, idx, ef, mask)
            return s.det(x, mask)[0]

    # ---------------- model B: full attention + situation + tree of detectors ----------------
    def pair_feats(pf, mask):
        xy = pf[..., XY]; B, n, _ = xy.shape; D = torch.cdist(xy, xy); eye = torch.eye(n, device=xy.device, dtype=torch.bool)[None]
        big = D.masked_fill(~mask[:, None, :] | eye, 1e4); kd, ki = big.topk(min(K_NB, n - 1), -1, largest=False)
        valid = (mask[:, :, None] & mask[:, None, :]).float(); Km = torch.zeros_like(D).scatter_(2, ki, 1.) * valid
        gap = kd[..., min(6, kd.shape[-1] - 1):min(6, kd.shape[-1] - 1) + 1].clamp(min=1e-6); ldi = torch.log(D / gap + 1e-3).clamp(-6, 6)
        sh = Km @ Km.transpose(1, 2) / K_NB; c2, s2 = pf[..., 26], pf[..., 27]
        align = c2[:, :, None] * c2[:, None, :] + s2[:, :, None] * s2[:, None, :]
        dx = xy[:, None, :, 0] - xy[:, :, None, 0]; dy = xy[:, None, :, 1] - xy[:, :, None, 1]; r2_ = dx ** 2 + dy ** 2 + 1e-9; cp, sp = (dx ** 2 - dy ** 2) / r2_, 2 * dx * dy / r2_
        along_i = c2[:, :, None] * cp + s2[:, :, None] * sp; along_j = c2[:, None, :] * cp + s2[:, None, :] * sp   # does the link run along each point's direction?
        f = torch.stack([ldi, ldi.transpose(1, 2), Km, Km.transpose(1, 2), sh, align, along_i, along_j], -1) * valid[..., None]
        K5 = torch.zeros_like(D).scatter_(2, ki[..., :5], 1.) * valid
        return f, torch.maximum(Km, Km.transpose(1, 2)), K5 * K5.transpose(1, 2), kd[..., min(6, kd.shape[-1] - 1)]
    class Block(nn.Module):
        def __init__(s, d, h=8):
            super().__init__(); s.h, s.dh = h, d // h; s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        def forward(s, x, bias):
            B, n, d = x.shape; q, k, v = s.qkv(s.ln1(x)).view(B, n, 3, s.h, s.dh).permute(2, 0, 3, 1, 4)
            out = Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)); x = x + s.o(out.transpose(1, 2).reshape(B, n, d)); return x + s.ff(s.ln2(x))
    class Pool(nn.Module):
        def __init__(s, d): super().__init__(); s.w = nn.Linear(d, 1); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        def forward(s, x, mask): a = s.w(x).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1); return s.out((a[..., None] * x).sum(1))
    class ModelB(nn.Module):
        def __init__(s, d=128, L=6, h=8, LL=2):
            super().__init__(); s.L, s.h, s.d = L, h, d
            s.inp = nn.Sequential(nn.Linear(NPF_B, d), nn.GELU(), nn.Linear(d, d)); s.pe = nn.Sequential(nn.Linear(NPAIR, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
            s.pb = nn.Linear(32, L * h); s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
            s.sit1, s.sit2 = Pool(d), Pool(d); s.sit_in = nn.Linear(d, d); s.sit_head = nn.Linear(d, 1)
            s.lnp = nn.LayerNorm(d); s.pq, s.pk = nn.Linear(d, d), nn.Linear(d, d); s.pw = nn.Linear(32, 1)
            s.nleaf = NLEAF + (3 if "plus" in ABL else 0)
            pm = torch.ones(NPF_B); qm = torch.ones(NPAIR); lm = torch.ones(s.nleaf)
            if "nodir" in ABL: pm[DIR] = 0; qm[5:8] = 0; lm[5] = 0        # local direction / "momentum" everywhere
            if "nodens" in ABL: pm[FZ] = 0; lm[2:4] = 0                  # crowding at 6 zooms, saddle ratio, crowding gap
            if "noedge" in ABL: lm[:] = 0                                # every boundary feature between pieces
            s.register_buffer("pm", pm); s.register_buffer("qm", qm); s.register_buffer("lm", lm)
            s.det = Slots(d, S_B); s.le = nn.Sequential(nn.Linear(s.nleaf, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU()); s.lb = nn.Linear(32, LL * h)
            s.lblocks = nn.ModuleList([Block(d, h) for _ in range(LL)]); s.leaf_in = nn.Linear(d, d)
            s.merge = nn.Sequential(nn.Linear(2 * d + 32 + d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
            if "loose" in ABL: s.loose = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        def forward(s, pf, mask):
            B, n, _ = pf.shape; pfe, Wg, M5, gap7 = pair_feats(pf, mask); e = s.pe(pfe * s.qm); neg = (~mask)[:, None, None, :].float() * -1e4
            bias = s.pb(e).view(B, n, n, s.L, s.h).permute(3, 0, 4, 1, 2)
            x = s.inp(pf * s.pm); nosit = "nosit" in ABL
            for i, blk in enumerate(s.blocks):
                x = blk(x, bias[i] + neg)
                if i == s.L // 2 - 1 and not nosit: x = x + s.sit_in(s.sit1(x, mask))[:, None]   # halfway: tell every point what kind of set this is
            sit = s.sit2(x, mask); sit_logit = s.sit_head(sit).squeeze(-1)
            if nosit: sit = torch.zeros_like(sit)
            hp = s.lnp(x); pl = torch.einsum("bnd,bmd->bnm", s.pq(hp), s.pk(hp)) / math.sqrt(s.d) + s.pw(e).squeeze(-1); pl = (pl + pl.transpose(1, 2)) / 2
            lg, sl = s.det(x, mask); A = lg.float().softmax(-1) * mask[..., None]; A_full = A; lz = torch.zeros(B, n, device=x.device)
            if "loose" in ABL: lz = s.loose(x).squeeze(-1).float(); A = A * torch.sigmoid(-lz)[..., None]   # a loose point (bridge, stray) pulls no piece
            At = A.transpose(1, 2); Wf = Wg.float()
            links = At @ Wf @ A; il = torch.diagonal(links, dim1=1, dim2=2); conn = links / torch.sqrt(il[:, :, None] * il[:, None, :] + 1e-2)
            rho = torch.sigmoid(pf[..., 19].float()); WR = Wf * torch.minimum(rho[:, :, None], rho[:, None, :]); sadd = (At @ WR @ A) / (links + 1e-3)
            size = A.sum(1); mrho = (At @ rho[..., None]).squeeze(-1) / (size + 1e-3); ratio = sadd / (torch.minimum(mrho[:, :, None], mrho[:, None, :]) + 1e-3)
            dd = (torch.log(mrho + 1e-3)[:, :, None] - torch.log(mrho + 1e-3)[:, None, :]).abs()
            xy = pf[..., XY].float(); cen = At @ xy / (size[..., None] + 1e-3); var = (At @ (xy ** 2).sum(-1, keepdim=True)).squeeze(-1) / (size + 1e-3) - (cen ** 2).sum(-1)
            spr = (var.clamp(min=0) + 1e-6).sqrt(); cdist_ = (((cen[:, :, None, :] - cen[:, None, :, :]) ** 2).sum(-1) + 1e-6).sqrt()   # no sqrt(0): its slope is infinite
            cd = torch.log(cdist_ / (spr[:, :, None] + spr[:, None, :] + 1e-3) + 1e-3)
            dv = At @ pf[..., 26:28].float() / (size[..., None] + 1e-3); dal = dv @ dv.transpose(1, 2)
            lfl = [torch.log1p(links), conn, ratio.clamp(0, 5), dd.clamp(0, 5), cd.clamp(-6, 4), dal, torch.log1p(torch.minimum(size[:, :, None], size[:, None, :]))]
            if "plus" in ABL:   # new tools: crowding dip along the straight line between two pieces, strict (mutual 5-NN) links, size of the bigger piece
                with torch.no_grad(), torch.autocast(xy.device.type, enabled=False):   # full precision: squared distances in bf16 are too rough
                    h = gap7.float().masked_fill(~mask, float("nan")).nanmedian(1).values.clamp(min=1e-4)[:, None, None]; c0 = cen.detach().float(); S_ = c0.shape[1]
                    def kde(Q): d2 = (Q ** 2).sum(-1, keepdim=True) + (xy ** 2).sum(-1)[:, None] - 2 * Q @ xy.transpose(1, 2); return (torch.exp(-d2.clamp(min=0) / (2 * h ** 2)) * mask[:, None].float()).sum(-1)
                    dq = torch.stack([kde((c0[:, :, None] + t * (c0[:, None] - c0[:, :, None])).reshape(B, -1, 2)).view(B, S_, S_) for t in (.25, .5, .75)], -1).amin(-1)
                    dc = kde(c0); valley = (torch.log(dq + 1e-3) - torch.log(torch.minimum(dc[:, :, None], dc[:, None]) + 1e-3)).clamp(-6, 2)
                lfl += [valley, torch.log1p(At @ M5.float() @ A), torch.log1p(torch.maximum(size[:, :, None], size[:, None, :]))]
            lf = torch.stack(lfl, -1) * s.lm
            el = s.le(lf.to(x.dtype)); S = sl.shape[1]; lneg = (size < .5).detach()[:, None, None, :].float() * -1e4
            lbias = s.lb(el).view(B, S, S, -1, s.h).permute(3, 0, 4, 1, 2); u = sl + s.leaf_in(sit)[:, None]
            for i, blk in enumerate(s.lblocks): u = blk(u, lbias[i] + lneg)
            ui, uj = u[:, :, None, :].expand(-1, -1, S, -1), u[:, None, :, :].expand(-1, S, -1, -1)
            M = s.merge(torch.cat([ui * uj, (ui - uj).abs(), el, sit[:, None, None, :].expand(-1, S, S, -1)], -1)).squeeze(-1).float(); M = (M + M.transpose(1, 2)) / 2
            M = M + torch.eye(S, device=M.device)[None] * 30
            return dict(pl=pl.float(), lg=lg.float(), M=M, A=A_full, sit=sit_logit.float(), loose=lz)

    # ---------------- model C: built the way modern LLMs are ----------------
    # tokenizer + vocabulary: a small network reads each point's neighbourhood patch, and the result snaps to one of 64 learned
    #   "point-words" (each with one shared embedding used in every set, like a word embedding; "soft" = a mix of point-words)
    # positions: 2-D rotary embeddings (RoPE) inside every attention layer, so attention sees where words sit relative to each other
    # blocks: pre-RMSNorm, multi-head attention, SwiGLU feed-forward, no biases (Llama-style); no hand-made pair numbers at all
    # group tokens: 96 learned tokens ride along in the same sequence (like [CLS] / register tokens); each word ends up belonging to
    #   one of them, and glue between group tokens feeds the same merge tree as B
    # masked-word practice (BERT-style): 10% of words hide behind a [MASK] token and the model names their point-word from context
    # "alibi": every head of every layer also gets its own learnable distance penalty, score - lambda_h * D^2 (D in typical gaps),
    #   started at reaches of 1 to ~38 gaps so heads can settle on different scales (ALiBi-style); "norope" drops the rotary positions
    def rope2d(t, pos, fr):
        h2 = t.shape[-1] // 2; ang = torch.cat([pos[..., :1] * fr, pos[..., 1:] * fr], -1)[:, None]; c, s_ = ang.cos().to(t.dtype), ang.sin().to(t.dtype)
        t1, t2 = t[..., :h2], t[..., h2:]; return torch.cat([t1 * c - t2 * s_, t1 * s_ + t2 * c], -1)
    class RMS(nn.Module):
        def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
        def forward(s, x): return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * s.g.to(x.dtype)
    class BlockC(nn.Module):
        def __init__(s, d, h=8):
            super().__init__(); s.h, s.dh = h, d // h; s.n1, s.n2 = RMS(d), RMS(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
            f = int(8 * d / 3); s.w1, s.w3, s.w2 = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False), nn.Linear(f, d, bias=False)
            s.lam = nn.Parameter(-math.log(2) - 2 * math.log(2) * .75 * torch.arange(h).float()) if "alibi" in ABL else None   # log lambda_h; reach_h = 2^(.75 h) gaps
        def forward(s, x, pos, fr, am, d2=None):
            B, n, d = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, n, 3, s.h, s.dh).permute(2, 0, 3, 1, 4)
            if "norope" not in ABL: q, k = rope2d(q, pos, fr), rope2d(k, pos, fr)
            if s.lam is not None: am = am - s.lam.exp()[None, :, None, None] * d2
            x = x + s.o(Fn.scaled_dot_product_attention(q, k, v, attn_mask=am.to(q.dtype)).transpose(1, 2).reshape(B, n, d)); h_ = s.n2(x)
            return x + s.w2(Fn.silu(s.w1(h_)) * s.w3(h_))
    class VQ(nn.Module):
        """the vocabulary: V learned point-words; a word's vector snaps to the closest one (cosine), or with soft=True becomes a mix"""
        def __init__(s, d, V=64, dc=16, soft=False):
            super().__init__(); s.down, s.up = nn.Linear(d, dc, bias=False), nn.Linear(dc, d, bias=False); s.code = nn.Parameter(torch.randn(V, dc)); s.soft = soft
            s.temp = nn.Parameter(torch.tensor(2.3)); s.register_buffer("use", torch.ones(V) / V); s.last = None
        def forward(s, z, mask):
            q = Fn.normalize(s.down(z).float(), dim=-1); c = Fn.normalize(s.code.float(), dim=-1); sim = q @ c.t(); idx = sim.argmax(-1)
            if s.training:
                s.use.mul_(.99).add_(.01 * Fn.one_hot(idx[mask], c.shape[0]).float().mean(0)); s.last = q[mask].detach()
            if s.soft: return s.up((sim * s.temp.exp()).softmax(-1) @ c), idx, torch.zeros((), device=z.device)
            cq = c[idx]; lvq = (((q.detach() - cq) ** 2).sum(-1)[mask]).mean() + .25 * (((q - cq.detach()) ** 2).sum(-1)[mask]).mean()
            return s.up(q + (cq - q).detach()), idx, lvq
        @torch.no_grad()
        def revive(s):   # point-words nobody uses move onto real words, so the whole vocabulary stays in use
            dead = (s.use < .1 / len(s.use)).nonzero().flatten()
            if len(dead) and s.last is not None and len(s.last): s.code.data[dead] = s.last[torch.randint(0, len(s.last), (len(dead),), device=s.last.device)]; s.use[dead] = 1 / len(s.use)
            return int((s.use >= .1 / len(s.use)).sum())
    class ModelC(nn.Module):
        def __init__(s, d=128, L=8, h=8, V=64, G_=S_B):
            super().__init__(); s.d, s.G = d, G_
            s.tok = nn.Sequential(nn.Linear(2 * K_NB + 1, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            s.vq = VQ(d, V, soft="soft" in ABL); s.mask_tok = nn.Parameter(torch.randn(d) * .02); s.grp = nn.Parameter(torch.randn(G_, d) * .02)
            s.blocks = nn.ModuleList([BlockC(d, h) for _ in range(L)]); s.nf = RMS(d); s.register_buffer("fr", 2.0 ** (-1.5 * torch.arange(d // h // 4).float()))
            s.pq, s.pk, s.aq, s.ak = (nn.Linear(d, d, bias=False) for _ in range(4)); s.merge = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1)); s.wordhead = nn.Linear(d, V, bias=False)
            if "count" in ABL: s.cpool, s.chead = Pool(d), nn.Linear(d, 1)   # Model E: how many groups? (log)
            if args.pretrain > 0: s.hole_q, s.hole_out = nn.Parameter(torch.randn(NHOLE, d) * .02), nn.Linear(d, 2)   # Model E: fill-in-the-hole queries
        def forward(s, pf, mask, hole=None):
            B, n, _ = pf.shape; dv_ = pf.device; pos = pf[..., :2].float(); x, idx, lvq = s.vq(s.tok(pf[..., 2:]), mask)
            hid = (torch.rand(B, n, device=dv_) < .1) & mask if s.training else torch.zeros(B, n, dtype=torch.bool, device=dv_)
            x = torch.where(hid[..., None], s.mask_tok.to(x.dtype).expand_as(x), x); nh = NHOLE if hole is not None else 0
            if nh: x = torch.cat([x, s.hole_q[None].expand(B, -1, -1).to(x.dtype)], 1); pos = torch.cat([pos, hole[:, None, :].expand(-1, nh, -1)], 1)
            x = torch.cat([x, s.grp[None].expand(B, -1, -1).to(x.dtype)], 1); P = torch.cat([pos, torch.zeros(B, s.G, 2, device=dv_)], 1)
            am = (~torch.cat([mask, torch.ones(B, nh + s.G, dtype=torch.bool, device=dv_)], 1))[:, None, None, :].float() * -1e4
            d2 = None
            if "alibi" in ABL:   # squared distance in typical gaps between words (and hole queries); 0 for anything involving a group token
                d2 = torch.zeros(B, 1, n + nh + s.G, n + nh + s.G, device=dv_); d2[:, 0, :n + nh, :n + nh] = torch.cdist(pos, pos).pow(2).clamp(max=1e4)
            for blk in s.blocks: x = blk(x, P, s.fr, am, d2)
            x = s.nf(x)
            if nh: return dict(hpred=s.hole_out(x[:, n:n + nh]).float(), lvq=lvq, lword=Fn.cross_entropy(s.wordhead(x[:, :n][hid]).float(), idx[hid]) if bool(hid.any()) else torch.zeros((), device=dv_))
            hp, hg = x[:, :n], x[:, n:]
            pl = torch.einsum("bnd,bmd->bnm", s.pq(hp), s.pk(hp)) / math.sqrt(s.d); pl = (pl + pl.transpose(1, 2)) / 2
            lg = torch.einsum("bnd,bsd->bns", s.ak(hp), s.aq(hg)) / math.sqrt(s.d)
            ui, uj = hg[:, :, None, :].expand(-1, -1, s.G, -1), hg[:, None, :, :].expand(-1, s.G, -1, -1)
            M = s.merge(torch.cat([ui * uj, (ui - uj).abs()], -1)).squeeze(-1).float(); M = (M + M.transpose(1, 2)) / 2 + torch.eye(s.G, device=dv_)[None] * 30
            lw = Fn.cross_entropy(s.wordhead(hp[hid]).float(), idx[hid]) if bool(hid.any()) else torch.zeros((), device=dv_)
            o = dict(pl=pl.float(), lg=lg.float(), M=M, A=lg.float().softmax(-1) * mask[..., None], sit=torch.zeros(B, device=dv_), loose=torch.zeros(B, n, device=dv_), lvq=lvq, lword=lw, idx=idx)
            if "count" in ABL: o["logk"] = s.chead(s.cpool(hp, mask)).squeeze(-1).float()
            return o

    # ---------------- model D: words first, then a group combiner (Asher, Dec 26) ----------------
    # stage 1: C's word-level reading (point-words + rotary positions), 2 rounds ("pl4" = 4)
    # stage 2: 96 group tokens gather the words (Slot Attention), sit at their members' centre with their size and spread, and for
    #   4 rounds read the words again (cross-attention, rotary positions relative to the group's centre) and talk to each other
    #   (self-attention, rotary positions of the centres; "alibi" adds each head's own distance penalty in both stages)
    # glue between the final group tokens feeds the same merge tree as B and C
    class CrossC(nn.Module):
        def __init__(s, d, h=8):
            super().__init__(); s.h, s.dh = h, d // h; s.nq, s.nk = RMS(d), RMS(d); s.q = nn.Linear(d, d, bias=False); s.kv = nn.Linear(d, 2 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        def forward(s, g_, gpos, x, xpos, fr, am):
            B, S, d = g_.shape; n = x.shape[1]; q = s.q(s.nq(g_)).view(B, S, s.h, s.dh).transpose(1, 2); k, v = s.kv(s.nk(x)).view(B, n, 2, s.h, s.dh).permute(2, 0, 3, 1, 4)
            if "norope" not in ABL: q, k = rope2d(q, gpos, fr), rope2d(k, xpos, fr)
            return g_ + s.o(Fn.scaled_dot_product_attention(q, k, v, attn_mask=am.to(q.dtype)).transpose(1, 2).reshape(B, S, d))
    class ModelD(nn.Module):
        def __init__(s, d=128, h=8, V=64, G_=S_B, L2=4):
            super().__init__(); s.d, s.G = d, G_; L1 = 4 if "pl4" in ABL else 2
            s.tok = nn.Sequential(nn.Linear(2 * K_NB + 1, 2 * d), nn.GELU(), nn.Linear(2 * d, d)); s.vq = VQ(d, V, soft="soft" in ABL); s.mask_tok = nn.Parameter(torch.randn(d) * .02)
            s.blocks = nn.ModuleList([BlockC(d, h) for _ in range(L1)]); s.nf, s.ng = RMS(d), RMS(d); s.register_buffer("fr", 2.0 ** (-1.5 * torch.arange(d // h // 4).float()))
            s.slots = Slots(d, G_); s.gsz = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
            s.gself = nn.ModuleList([BlockC(d, h) for _ in range(L2)]); s.gcross = nn.ModuleList([CrossC(d, h) for _ in range(L2)])
            s.pq, s.pk, s.aq, s.ak = (nn.Linear(d, d, bias=False) for _ in range(4)); s.merge = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1)); s.wordhead = nn.Linear(d, V, bias=False)
            if "count" in ABL: s.cpool, s.chead = Pool(d), nn.Linear(d, 1)
            if args.pretrain > 0: s.hole_q, s.hole_out = nn.Parameter(torch.randn(NHOLE, d) * .02), nn.Linear(d, 2)
        def forward(s, pf, mask, hole=None):
            B, n, _ = pf.shape; dv_ = pf.device; pos = pf[..., :2].float(); x, idx, lvq = s.vq(s.tok(pf[..., 2:]), mask)
            hid = (torch.rand(B, n, device=dv_) < .1) & mask if s.training else torch.zeros(B, n, dtype=torch.bool, device=dv_)
            x = torch.where(hid[..., None], s.mask_tok.to(x.dtype).expand_as(x), x); nh = NHOLE if hole is not None else 0; mk = mask
            if nh: x = torch.cat([x, s.hole_q[None].expand(B, -1, -1).to(x.dtype)], 1); pos = torch.cat([pos, hole[:, None, :].expand(-1, nh, -1)], 1); mk = torch.cat([mask, torch.ones(B, nh, dtype=torch.bool, device=dv_)], 1)
            am = (~mk)[:, None, None, :].float() * -1e4
            d2 = torch.cdist(pos, pos).pow(2).clamp(max=1e4)[:, None] if "alibi" in ABL else None
            for blk in s.blocks: x = blk(x, pos, s.fr, am, d2)
            if nh: x = s.nf(x); return dict(hpred=s.hole_out(x[:, n:]).float(), lvq=lvq, lword=Fn.cross_entropy(s.wordhead(x[:, :n][hid]).float(), idx[hid]) if bool(hid.any()) else torch.zeros((), device=dv_))
            hp = s.nf(x); lg0, gs = s.slots(hp, mask); A0 = lg0.float().softmax(-1) * mask[..., None]; sz = A0.sum(1); At = A0.transpose(1, 2)
            cen = At @ pos / (sz[..., None] + 1e-3); spr = ((At @ (pos ** 2).sum(-1, keepdim=True)).squeeze(-1) / (sz + 1e-3) - (cen ** 2).sum(-1)).clamp(min=0).add(1e-3).sqrt()
            g_ = gs + s.gsz(torch.stack([torch.log1p(sz), torch.log(spr)], -1)).to(gs.dtype); gam = (sz < .5).detach()[:, None, None, :].float() * -1e4
            gd2 = torch.cdist(cen, cen).pow(2).clamp(max=1e4)[:, None] if "alibi" in ABL else None
            for sb, cb in zip(s.gself, s.gcross): g_ = cb(g_, cen, hp, pos, s.fr, am); g_ = sb(g_, cen, s.fr, gam, gd2)
            hg = s.ng(g_)
            pl = torch.einsum("bnd,bmd->bnm", s.pq(hp), s.pk(hp)) / math.sqrt(s.d); pl = (pl + pl.transpose(1, 2)) / 2
            lg = torch.einsum("bnd,bsd->bns", s.ak(hp), s.aq(hg)) / math.sqrt(s.d)
            ui, uj = hg[:, :, None, :].expand(-1, -1, s.G, -1), hg[:, None, :, :].expand(-1, s.G, -1, -1)
            M = s.merge(torch.cat([ui * uj, (ui - uj).abs()], -1)).squeeze(-1).float(); M = (M + M.transpose(1, 2)) / 2 + torch.eye(s.G, device=dv_)[None] * 30
            lw = Fn.cross_entropy(s.wordhead(hp[hid]).float(), idx[hid]) if bool(hid.any()) else torch.zeros((), device=dv_)
            o = dict(pl=pl.float(), lg=lg.float(), M=M, A=lg.float().softmax(-1) * mask[..., None], sit=torch.zeros(B, device=dv_), loose=torch.zeros(B, n, device=dv_), lvq=lvq, lword=lw, idx=idx)
            if "count" in ABL: o["logk"] = s.chead(s.cpool(hp, mask)).squeeze(-1).float()
            return o

    def collate(items, train=False):
        nmax = max(len(it["y"]) for it in items); B = len(items); mask = torch.zeros(B, nmax, dtype=torch.bool); ys = []; tr = torch.tensor([it.get("tr", 0.) for it in items])
        if W in ("B", "C", "D"):
            pf = torch.zeros(B, nmax, NPF_B if W == "B" else NPF_C); LZ = torch.zeros(B, nmax)
            for b, it in enumerate(items):
                n = len(it["y"]); pf[b, :n] = torch.from_numpy(it["pf"]); mask[b, :n] = True; ys.append(it["y"])
                if "lz" in it: LZ[b, :n] = torch.from_numpy(np.asarray(it["lz"], np.float32))
            return (pf, mask), ys, torch.cat([tr[:, None].float(), LZ], 1)
        pf = torch.zeros(B, nmax, P2.NPF); idx = torch.zeros(B, nmax, K_NB, dtype=torch.long); ef = torch.zeros(B, nmax, K_NB, P2.NEF)
        for b, it in enumerate(items):
            n = len(it["y"]); pf[b, :n] = torch.from_numpy(it["pf"]); idx[b, :n] = torch.from_numpy(it["idx"]); ef[b, :n] = torch.from_numpy(it["ef"]); mask[b, :n] = True; ys.append(it["y"])
            if train: pf[b, :n, P2.LAP0:P2.LAP0 + 8] *= (torch.randint(0, 2, (8,)) * 2 - 1).float()
        return (pf, idx, ef, mask), ys, tr

    def loss_A(lg, mask, ys):
        lp = lg.float().log_softmax(-1); tot, cnt = 0, 0
        for b, y in enumerate(ys):
            n = len(y); Lb = lp[b, :n]; yt = torch.from_numpy(y).to(lg.device); K = int(y.max()) + 1
            cost = -torch.zeros(K, lg.shape[-1], device=lg.device).index_add_(0, yt, Lb).detach().cpu().numpy(); r, c = linear_sum_assignment(cost)
            tot = tot + Fn.nll_loss(Lb, torch.from_numpy(c[np.argsort(r)]).to(lg.device)[yt], reduction="sum"); cnt += n
        return tot / cnt
    def loss_B(o, mask, ys, tr):
        B, n = mask.shape; Y = torch.full((B, n), -1, dtype=torch.long, device=mask.device)
        for b, y in enumerate(ys): Y[b, :len(y)] = torch.from_numpy(y).to(mask.device)
        valid = mask[:, :, None] & mask[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=mask.device)[None]; same = (Y[:, :, None] == Y[:, None, :]) & valid; diff = valid & ~same
        sf, df = same.float(), diff.float()
        def bal(Lm): return (((Lm * sf).sum((1, 2)) / sf.sum((1, 2)).clamp(min=1) + (Lm * df).sum((1, 2)) / df.sum((1, 2)).clamp(min=1)) / 2).mean()
        Lpair = bal(Fn.binary_cross_entropy_with_logits(o["pl"], sf, reduction="none"))
        A = o["A"]; Pg = torch.nan_to_num(A @ torch.sigmoid(o["M"]) @ A.transpose(1, 2), nan=.5).clamp(1e-5, 1 - 1e-5); Ltree = bal(Fn.binary_cross_entropy(Pg, sf, reduction="none"))
        Lpure = (((A @ A.transpose(1, 2)) * df).sum((1, 2)) / df.sum((1, 2)).clamp(min=1)).mean()   # a leaf should not hold two true groups
        tr = tr.to(mask.device); LZ = tr[:, 1:1 + n]; tr = tr[:, 0]
        Lsit = Fn.binary_cross_entropy_with_logits(o["sit"], tr)
        Lloose = Fn.binary_cross_entropy_with_logits(o["loose"][mask], LZ[mask], pos_weight=torch.tensor(5., device=mask.device)) if "loose" in ABL else torch.zeros((), device=mask.device)
        return Lpair + Ltree + Lpure + (0 if "nosit" in ABL else .2) * Lsit + .3 * Lloose, dict(pair=Lpair.item(), tree=Ltree.item(), pure=Lpure.item(), sit=Lsit.item(), loose=Lloose.item())

    def run(model, batch):
        x = [t.to(dev) for t in batch]
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"): return model(*x)
    def predict(model, items, readouts=(("tree", .5),)):
        """labels for each item under each (read-out, threshold); B also returns the tree"""
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(items), 16):
                chunk = items[i:i + 16]; batch, _, _ = collate([dict(it, y=np.zeros(len(it["pf"]), np.int64)) for it in chunk]); o = run(model, batch)
                for b, it in enumerate(chunk):
                    n = len(it["pf"]); res = {"sit": float(torch.sigmoid(o["sit"][b])) if W != "A" else 0.}
                    if W == "A": res[("slots", 0)] = dict(lab=o[b, :n].argmax(-1).cpu().numpy()); out.append(res); continue
                    leaf = o["lg"][b, :n].argmax(-1).cpu().numpy(); keep = np.ones(n, bool)
                    if "loose" in ABL:
                        keep = torch.sigmoid(o["loose"][b, :n]).cpu().numpy() < .5
                        if keep.sum() < .5 * n: keep[:] = True
                    near = np.arange(n)
                    if not keep.all(): xy_ = np.asarray(it["pf"])[:, :2]; ki = np.flatnonzero(keep); near = ki[cdist(xy_, xy_[ki]).argmin(1)]
                    Ls, inv_k = np.unique(leaf[keep], return_inverse=True); sM = torch.sigmoid(o["M"][b]).cpu().numpy()[np.ix_(Ls, Ls)]; w_ = np.bincount(inv_k).astype(float)
                    full = np.zeros(n, int); full[keep] = inv_k; inv = full[near]   # leaf of every point (loose points: their nearest kept point's)
                    P = torch.sigmoid(o["pl"][b, :n, :n]).cpu().numpy(); kh = int(np.clip(round(math.exp(float(o["logk"][b]))), 1, n)) if "logk" in o else None
                    for ro, thr in readouts:
                        if ro in ("drop", "dropsweep"):
                            _, merges = agglom(sM, w_, -1); lab_l = drop_cut(merges, len(w_))
                            if ro == "dropsweep": lab_l = sweep(lab_l, sM, w_, max(5, .02 * n))
                            res[(ro, thr)] = dict(lab=lab_l[inv], leaf=inv.tolist(), merges=merges)
                        elif ro in ("tree", "sweep"):
                            lab_l, merges = agglom(sM, w_, thr)
                            if ro == "sweep": lab_l = sweep(lab_l, sM, w_, max(5, .02 * n))
                            res[(ro, thr)] = dict(lab=lab_l[inv], leaf=inv.tolist(), merges=merges)
                        elif ro == "count":   # Model E: cut the piece tree where it has the predicted number of groups
                            _, merges = agglom(sM, w_, -1); m_ = len(w_); grp = list(range(m_))
                            for i, j, _ in merges[:m_ - min(kh, m_)]: grp = [i if g == j else g for g in grp]
                            res[(ro, thr)] = dict(lab=np.unique(grp, return_inverse=True)[1][inv], leaf=inv.tolist(), merges=merges)
                        else:
                            from scipy.cluster.hierarchy import linkage, fcluster
                            Dm = 1 - (P + P.T) / 2; np.fill_diagonal(Dm, 0); Z = linkage(Dm[np.triu_indices(n, 1)], "average")
                            if ro == "pairsauto":   # this set's own cut-off: the one whose groups score the best silhouette on 1 - pair probability
                                from sklearn.metrics import silhouette_score
                                best_, lab_ = -2, np.zeros(n, int)
                                for t_ in (.3, .4, .5, .6, .7, .8, .9):
                                    l_ = fcluster(Z, 1 - t_, "distance") - 1; k_ = len(np.unique(l_))
                                    if 2 <= k_ < n and (sc_ := silhouette_score(Dm, l_, metric="precomputed")) > best_: best_, lab_ = sc_, l_
                                res[(ro, thr)] = dict(lab=lab_)
                            else: res[(ro, thr)] = dict(lab=(fcluster(Z, kh, "maxclust") if ro == "pairsk" else fcluster(Z, 1 - thr, "distance")) - 1)
                    out.append(res)
        model.train(); return out

    model = {"A": ModelA, "B": ModelB, "C": ModelC, "D": ModelD}[W]().to(dev); opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.02)
    log(f"switched off/on: {sorted(ABL) or 'nothing (full model)'}"); log(f"PRT 2-D model {W}: {sum(p.numel() for p in model.parameters())/1e6:.2f}M weights, {S_A if W == 'A' else S_B} detectors; practice data {DATAV}")
    vr = np.random.default_rng(123); VAL = []
    for t in range(20 if args.smoke else 300):
        lo = []; X, y, tr = synth2d(vr, lo)
        if W != "A": VAL.append(dict(pf=FEATS(X), y=y, tr=tr, lz=lo[0]))
        else: pf, idx, ef = P2.feats(X); VAL.append(dict(pf=pf, idx=idx, ef=ef, y=y, tr=tr))
    log(f"val: {len(VAL)} made-up sets ({int(sum(v['tr'] for v in VAL))} tricky)")
    def val_score(readouts=None):
        ro = readouts or ((("slots", 0),) if W == "A" else (("tree", .5),)); P = predict(model, VAL, ro)
        return {k: float(np.mean([ari(v["y"], p[k]["lab"]) for v, p in zip(VAL, P)])) for k in ro}

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(s):
            wi = torch.utils.data.get_worker_info(); base = (wi.id if wi else 0) * 10 ** 7 + int(time.time() * 1000) % 10 ** 6 + (0 if W == "A" else 5 * 10 ** 8)
            if "evo" not in ABL:
                for t in range(10 ** 9): yield make_item(base + t, W)
            cr = np.random.default_rng(base + 3); pop, wts, mt = None, None, -1
            for t in range(10 ** 9):
                if t % 64 == 0 and os.path.exists(CUR) and os.path.getmtime(CUR) != mt:
                    try: mt = os.path.getmtime(CUR); d_ = json.load(open(CUR)); pop, wts = d_["pop"], np.asarray(d_["w"], float)
                    except Exception: pass
                rec = pop[cr.choice(len(pop), p=wts / wts.sum())] if pop is not None and cr.random() > EVO_BASE else None
                yield make_item(base + t, W, rec)
    nw = 2 if args.smoke else max(3, min(int(os.environ.get("WORKERS", 99)), (cores() - 3) // 2))   # two models share the box
    CUR, EVO_BASE, EVO_N, EVO_EVERY = f"{args.out}/curric_{NAME}.json", .3, 64, (10 if args.smoke else 2000)   # 30% of practice stays on the normal generator
    if "evo" in ABL:
        er = np.random.default_rng(int(os.environ.get("SEED", 0)) + 99); POP = [random_recipe(er) for _ in range(EVO_N)]; PRI = np.full(EVO_N, .5); EVO_HIST = []
        json.dump(dict(pop=POP, w=[1.] * EVO_N), open(CUR + ".tmp", "w")); os.replace(CUR + ".tmp", CUR)
        def evolve(step):
            """test on 3 fresh sets per recipe; priority = (1 - ARI) x how visibly separate the groups are; reweight; replace the 12 easiest"""
            global POP, PRI
            items, who, rch = [], [], []
            for i, r in enumerate(POP):
                for j in range(3):
                    rng_ = np.random.default_rng(10 ** 9 + step * 1000 + i * 3 + j); X, y, _ = synth2d(rng_, None, r)
                    items.append(dict(pf=featsC(X), y=y, X=X)); who.append(i); rch.append(reach(X, y))
            P_ = predict(model, items, (("pairs", .6),)); a_ = np.array([ari(it["y"], p[("pairs", .6)]["lab"]) for it, p in zip(items, P_)]); who = np.array(who); rch = np.array(rch)
            A_ = np.array([a_[who == i].mean() for i in range(EVO_N)]); Rc = np.array([rch[who == i].mean() for i in range(EVO_N)])
            if "evo2" in ABL:   # regret: how far C falls short of the best simple method that is told the true number of groups
                from sklearn.cluster import KMeans, AgglomerativeClustering
                def ref_(it):
                    X_, y_ = it["X"], it["y"]; k_ = len(np.unique(y_))
                    return max(ari(y_, KMeans(k_, n_init=2, random_state=0).fit_predict(X_)), *(ari(y_, AgglomerativeClustering(k_, linkage=l_).fit_predict(X_)) for l_ in ("single", "ward")))
                rf = np.array([ref_(it) for it in items]); G_ = np.array([np.clip(rf - a_, 0, 1)[who == i].mean() for i in range(EVO_N)])
                PRI = .5 * PRI + .5 * G_; Rc = np.array([rf[who == i].mean() for i in range(EVO_N)])   # (logged as "reach": the simple methods' score)
            else: PRI = .5 * PRI + .5 * (1 - A_) * np.clip((Rc - .6) / .35, 0, 1)   # sets whose groups even a person couldn't separate count for nothing
            order = np.argsort(PRI); top = order[-EVO_N // 4:]
            for i in order[:12]: POP[i] = mutate_recipe(POP[int(er.choice(top))], er); PRI[i] = PRI[top].mean()
            w = np.exp((PRI - PRI.max()) / .1); json.dump(dict(pop=POP, w=w.tolist()), open(CUR + ".tmp", "w")); os.replace(CUR + ".tmp", CUR)
            wn = w / w.sum(); ks = np.array([r["K"] for r in POP]); md = {m_: round(float(wn[[r["mode"] == m_ for r in POP]].sum()), 3) for m_ in EVO_MODES}
            EVO_HIST.append(dict(step=step, ari=float(A_.mean()), reach=float(Rc.mean()), K_weighted=float((wn * ks).sum()), sep_weighted=float((wn * np.array([r["sep"] for r in POP])).sum()), modes=md, pop=POP))
            json.dump(EVO_HIST, open(f"{args.out}/evo_hist_{NAME}.json", "w"))
            log(f"evolve @ {step}: recipe ARI {A_.mean():.3f}; practice now leans to K {(wn * ks).sum():.1f} (all recipes {ks.mean():.1f}); modes {md}")
    if args.pretrain > 0 and W in ("C", "D") and not args.evalonly:   # Model E stage 1: fill in the hole, no answers used
        class PreStream(torch.utils.data.IterableDataset):
            def __iter__(s):
                wi = torch.utils.data.get_worker_info(); base = (wi.id if wi else 0) * 10 ** 7 + int(time.time() * 1000) % 10 ** 6 + 7 * 10 ** 8
                for t in range(10 ** 9):
                    try: yield make_pre_item(base + t)
                    except Exception as e: print("pre item skipped:", repr(e)[:120], flush=True)
        def collate_pre(items):
            B_ = len(items); nmx = max(len(it["pf"]) for it in items); hmx = max(len(it["hole"]) for it in items)
            pf = torch.zeros(B_, nmx, NPF_C); mk = torch.zeros(B_, nmx, dtype=torch.bool); hc = torch.zeros(B_, 2); H = torch.zeros(B_, hmx, 2); hm = torch.zeros(B_, hmx, dtype=torch.bool)
            for b, it in enumerate(items):
                n_, k_ = len(it["pf"]), len(it["hole"]); pf[b, :n_] = torch.from_numpy(it["pf"]); mk[b, :n_] = True; hc[b] = torch.from_numpy(it["hc"]); H[b, :k_] = torch.from_numpy(it["hole"]); hm[b, :k_] = True
            return pf, mk, hc, H, hm
        nwp = 2 if args.smoke else max(3, min(int(os.environ.get("WORKERS", 99)), (cores() - 3) // 2))
        dlp = torch.utils.data.DataLoader(PreStream(), batch_size=8 if args.smoke else 32, num_workers=nwp, collate_fn=collate_pre, prefetch_factor=4)
        t0p, sp, bp = time.time(), 0, (1.0 if args.smoke else args.pretrain) * 60
        for pf_, mk_, hc_, H_, hm_ in dlp:
            for g_ in opt.param_groups: g_["lr"] = 3e-4 * min(1, sp / 500) * (0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0p) / bp))) * .9 + .1)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"): o = model(pf_.to(dev), mk_.to(dev), hole=hc_.to(dev))
            H_, hm_ = H_.to(dev), hm_.to(dev); dd = torch.cdist(o["hpred"], H_)   # chamfer: every guess near a missing point, every missing point near a guess
            ch = dd.masked_fill(~hm_[:, None, :], 1e4).min(-1).values.mean(-1) + (dd.min(1).values * hm_).sum(-1) / hm_.sum(-1).clamp(min=1)
            loss = ch.mean() + o["lvq"] + .2 * o["lword"]
            if not torch.isfinite(loss): opt.zero_grad(); sp += 1; continue
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sp += 1
            if sp % 200 == 0: model.vq.revive()
            if sp % (10 if args.smoke else 1000) == 0 or time.time() - t0p > bp: log(f"pre-training step {sp} ({(time.time()-t0p)/60:.0f} min): hole error {ch.mean().item():.3f} gaps, word {float(o['lword']):.3f}")
            if time.time() - t0p > bp: break
        del dlp; log(f"pre-training done: {sp} steps, {sp * (8 if args.smoke else 32)} sets, no answers used"); opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.02)
    dl = [] if args.evalonly else torch.utils.data.DataLoader(Stream(), batch_size=8 if args.smoke else 32, num_workers=nw, collate_fn=lambda items: collate(items, True), prefetch_factor=4)
    t0 = time.time(); best, step, budget = -1, 0, (1.5 if args.smoke else args.minutes) * 60
    if args.evalonly and os.path.exists(f"{args.out}/results_{NAME}.json"): _r = json.load(open(f"{args.out}/results_{NAME}.json")); best, step = _r.get("val_best", -1), _r.get("steps", 0)
    for batch, ys, tr in dl:
        lr = 3e-4 * min(1, step / 500) * (0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / budget))) * .95 + .05)
        for g in opt.param_groups: g["lr"] = lr
        o = run(model, batch)
        if W == "A": loss = loss_A(o, batch[-1], ys); parts = {}
        else: loss, parts = loss_B(o, batch[1].to(dev), ys, tr)
        if W in ("C", "D"): loss = loss + o["lvq"] + .2 * o["lword"]; parts.update(vq=float(o["lvq"]), word=float(o["lword"]))
        if "count" in ABL:
            Lk = Fn.smooth_l1_loss(o["logk"], torch.tensor([math.log(len(np.unique(y))) for y in ys], device=dev)); loss = loss + .3 * Lk; parts["count"] = float(Lk)
        if not torch.isfinite(loss): log(f"step {step}: loss not finite, batch skipped"); opt.zero_grad(); step += 1; continue
        opt.zero_grad(); loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None): log(f"step {step}: bad gradient, batch skipped"); opt.zero_grad(); step += 1; continue
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        if W in ("C", "D") and step % 200 == 0: parts["words_in_use"] = model.vq.revive()
        if "evo" in ABL and step % EVO_EVERY == 0: evolve(step)
        if step % (10 if args.smoke else 1000) == 0 or time.time() - t0 > budget:
            v = list(val_score().values())[0]
            if v > best: best = v; torch.save(model.state_dict(), f"{args.out}/model_{NAME}.pt")
            log(f"step {step} ({(time.time()-t0)/60:.0f} min, {step*dl.batch_size} sets seen) loss {loss.item():.3f} {' '.join(f'{k} {x:.3f}' for k, x in parts.items())} val ARI {v:.3f} (best {best:.3f})")
        if time.time() - t0 > budget: break
    model.load_state_dict(torch.load(f"{args.out}/model_{NAME}.pt")); model.eval()

    # choose the read-out on val only (B): tree or pairs, and the merge threshold
    if W != "A":
        grid = tuple((ro, t) for ro in ("tree", "sweep") for t in (.4, .5, .6, .7, .8, .9)) + (("drop", 0), ("dropsweep", 0)) + tuple(("pairs", t) for t in (.4, .5, .6)) + ((("count", 0), ("pairsk", 0)) if "count" in ABL else ())
        if "wide" in ABL: grid += tuple(("pairs", t) for t in (.7, .8, .9)) + (("pairsauto", 0),)   # Dec 26: val kept picking pairs@0.6, the top of the old list
        Pg = predict(model, VAL, grid); AV = {k: np.array([ari(v["y"], p[k]["lab"]) for v, p in zip(VAL, Pg)]) for k in grid}; vs = {k: float(a.mean()) for k, a in AV.items()}
        log("val by read-out: " + ", ".join(f"{r}@{t}: {v:.3f}" for (r, t), v in vs.items())); chosen = max(vs, key=vs.get)
        # situation-chosen cut: the situation signal says tricky or normal, and each kind gets its own best read-out
        sv = np.array([p["sit"] for p in Pg]) > .5; kn = max(grid, key=lambda k: AV[k][~sv].sum()); kt_ = max(grid, key=lambda k: AV[k][sv].sum())
        sit_score = float(np.where(sv, AV[kt_], AV[kn]).mean()); log(f"situation-chosen: normal -> {kn}, tricky -> {kt_}: val {sit_score:.3f} (one read-out for all: {vs[chosen]:.3f})")
        if sit_score > vs[chosen] + .002: chosen = ("sit", f"{kn[0]}@{kn[1]}|{kt_[0]}@{kt_[1]}")
        log(f"chosen on val: {chosen[0]} read-out, threshold {chosen[1]}")
    else: chosen = ("slots", 0)
    def pick(p):   # the labels for one set under the chosen read-out
        if chosen[0] != "sit": return p[chosen]
        return p[kt_] if p["sit"] > .5 else p[kn]
    need = (kn, kt_) if chosen[0] == "sit" else (chosen,)
    # tricky vs normal on val, for the log
    Pv = predict(model, VAL, need); a_v = np.array([ari(v["y"], pick(p)["lab"]) for v, p in zip(VAL, Pv)]); trv = np.array([v["tr"] for v in VAL])
    log(f"val ARI: normal sets {a_v[trv == 0].mean():.3f}, tricky touching sets {a_v[trv == 1].mean():.3f}")
    if W in ("C", "D") and "alibi" in ABL: log("learned reach per head (gaps; round: heads 1-8): " + " | ".join(" ".join(f"{(1 / (2 * l)) ** .5:.1f}" for l in b.lam.exp().tolist()) for b in model.blocks) + ("  || groups: " + " | ".join(" ".join(f"{(1 / (2 * l)) ** .5:.1f}" for l in b.lam.exp().tolist()) for b in model.gself) if W == "D" else ""))

    # ---------------- the test sets, read once ----------------
    # bigger than the practice sets (100-260 points): B sees 260 random points, every other point takes its nearest seen point's group
    NMAX = 260; SUB = [np.sort(np.random.default_rng(0).permutation(len(b["P"]))[:NMAX]) for b in BL]; t_te = time.time()
    TE = [dict(pf=FEATS(np.asarray(b["P"], float)[s_])) if W != "A" else dict(zip(("pf", "idx", "ef"), P2.feats(np.asarray(b["P"], float)[s_]))) for b, s_ in zip(BL, SUB)]
    PT = predict(model, TE, need); per = []
    for b, p, s_ in zip(BL, PT, SUB):
        r = pick(p); X_ = np.asarray(b["P"], float); lab = np.asarray(r["lab"])
        if len(s_) < len(X_): lab = lab[cdist(X_, X_[s_]).argmin(1)]
        d = dict(name=b["name"], ari=float(ari(b["L"], lab)), lab=lab.tolist(), k_found=int(len(np.unique(lab))), k_true=int(len(set(b["L"]))))
        if "leaf" in r and len(s_) == len(X_): d.update(leaf=r["leaf"], merges=r["merges"], thr=chosen[1])
        per.append(d)
    sec = (time.time() - t_te) / len(BL)
    a = np.array([p["ari"] for p in per]); kf = np.array([p["k_found"] for p in per]); kt = np.array([p["k_true"] for p in per])
    log(f"\n== PRT 2-D model {W} TEST{SUF}: {len(per)} two-D sets ({sec:.2f}s per set): ARI {a.mean():.3f}; groups found = true number on {(kf == kt).mean():.0%} of sets (too few {(kf < kt).mean():.0%}, too many {(kf > kt).mean():.0%})")
    json.dump(dict(val_best=best, steps=step, chosen=list(chosen), data=DATAV, seed=int(os.environ.get("SEED", 0)), abl=sorted(ABL), sec_per_set=sec, per_set=per), open(f"{args.out}/results_{NAME}{SUF}.json", "w"))
    log(f"PRT2D {NAME} DONE")
