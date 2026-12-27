# PRT Tree v2 = v1 + graph coordinates (Dec 25): Laplacian positions (the neighbour graph's first 8 vibration patterns; they split
# at narrow necks), random-walk return chances (1-8 steps; low at waists between groups), local shape (round / line / sheet).
# Still no real coordinates, so still dimension-free. Everything else is exactly v1, so v2 - v1 = what the graph coordinates add.
# v1 header follows.
# PRT Tree = Point-Relation Transformer Tree (v6, Dec 25): the network builds its own detectors instead of choosing from fixed tools.
#   input   no coordinates at all, only relationships, so the same model works in 2 or 2,000 dimensions:
#           per point = distances to its 16 nearest neighbours (relative), crowding at 6 zooms (density layers), rim score,
#           local spread ratio; per link to a neighbour = relative distance, shared neighbours, mutual or not, rank
#   body    6 neighbour-attention layers (each point listens to its 16 neighbours, link features steer the attention)
#   detectors  16 learned slots (Slot Attention): each round every slot attends over all points and the slots compete for
#           them; after 3 rounds each point belongs to one slot. Slots that win no points are simply unused -> K comes free.
#   practice  an endless stream of made-up datasets in 2..100 dimensions (blobs, stretched blobs, curves, rings, slabs,
#           heavy tails, mixed crowding, hidden directions, noise points, nested groups) mixed with slices of the real
#           practice datasets. Loss: each true group is matched to its best slot (Hungarian), then cross-entropy.
#   test    the 58 fresh confirmation datasets (same slices, compared per slice with the stored crowd / UMAP+k-means /
#           two-step / k-means scores, one vote per source family) and the 143 two-D sets.
import os, sys, json, time, math, glob, argparse, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
os.environ.setdefault("TOOLS3", "1"); os.environ.setdefault("GRAVITY", "0"); os.environ.setdefault("FPRINT", "0")
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as T
K_NB, NPF, NEF, S_SLOTS = 16, 51, 4, 16
LAP0 = 24   # where the 8 Laplacian positions sit in each point's features (their signs are flipped at random in practice)

# ---------------- relationship features (dimension-free) ----------------
def feats(X):
    from sklearn.neighbors import NearestNeighbors
    from scipy.spatial.distance import cdist
    X = np.asarray(X, np.float64); X = X[:, X.std(0) > 1e-9] if X.shape[1] > 1 else X; X = T.zs(X)
    if X.shape[1] > 50:
        from sklearn.decomposition import PCA; X = PCA(50, random_state=0).fit_transform(X)
    X = X + np.random.default_rng(0).normal(0, 1e-6, X.shape); n = len(X); k = min(K_NB, n - 1)
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X); dist, idx = dist[:, 1:], idx[:, 1:]
    if k < K_NB: idx = np.c_[idx, np.repeat(idx[:, -1:], K_NB - k, 1)]; dist = np.c_[dist, np.repeat(dist[:, -1:], K_NB - k, 1)]
    med = np.median(dist[:, -1]) + 1e-9; ld = np.log(dist / med + 1e-6)
    D = cdist(X, X); gap = np.median(np.sort(D, 1)[:, min(7, n - 1)]) + 1e-12
    F = np.stack([np.log(np.exp(-D ** 2 / (2 * (gap * .5 * 2 ** t) ** 2)).sum(1)) for t in range(6)], 1); F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    off = X[idx].mean(1) - X; rim = np.linalg.norm(off, axis=1) / (dist.mean(1) + 1e-9); r2 = np.log(dist[:, 1] / (dist[:, 0] + 1e-9) + 1e-9)
    B = np.zeros((n, n), np.float32); B[np.arange(n)[:, None], idx] = 1; Sh = B @ B.T
    # graph coordinates: eigenvectors of the normalised neighbour graph (Laplacian positions) and random-walk return chances
    Adj = np.maximum(B, B.T); dg = Adj.sum(1); Dh = 1 / np.sqrt(dg + 1e-9); lam, U = np.linalg.eigh(Adj * Dh[:, None] * Dh[None, :])
    o = np.argsort(-lam); lam, U = lam[o], U[:, o]; m = min(9, n)
    lap = np.zeros((n, 8)); lap[:, :m - 1] = U[:, 1:m] * np.sqrt(n); eig = np.zeros(8); eig[:m - 1] = lam[1:m]
    rw = np.stack([(U ** 2 * lam[None, :] ** t).sum(1) for t in range(1, 9)], 1) * K_NB
    offs = X[idx] - X[:, None, :]; sv = np.linalg.svd(offs, compute_uv=False) ** 2; sv = sv / (sv.sum(1, keepdims=True) + 1e-12)
    shape = np.zeros((n, 3)); shape[:, :min(3, sv.shape[1])] = sv[:, :3]
    pf = np.c_[ld, F, rim, r2, lap, rw, shape, np.repeat(eig[None], n, 0)].astype(np.float32)
    sig = dist[:, min(6, K_NB - 1)] + 1e-9
    ef = np.stack([np.log(dist / sig[:, None] + 1e-6), Sh[np.arange(n)[:, None], idx] / K_NB, B[idx, np.arange(n)[:, None]], np.tile(np.arange(K_NB) / K_NB, (n, 1))], -1).astype(np.float32)
    return np.clip(np.nan_to_num(pf), -10, 10), idx.astype(np.int64), np.clip(np.nan_to_num(ef), -10, 10)

# ---------------- made-up datasets in any dimension ----------------
def synth(rng):
    n = int(rng.integers(150, 401)); K = int(rng.integers(2, 11)); d = int(rng.choice([2, 2, 3, 5, 8, 10, 20, 50, 100]))
    di = int(min(d, rng.choice([2, 2, 3, 5, 10]))); w = rng.dirichlet(np.ones(K) * rng.choice([.7, 2, 8])); y = rng.choice(K, n, p=w)
    spread = rng.uniform(2, 8) * (di ** -.25 if di > 3 else 1); X = np.zeros((n, di)); dens = rng.uniform(0, .8)
    for k in range(K):
        m = y == k; nk = int(m.sum())
        if nk == 0: continue
        kind = rng.choice(["blob", "blob", "aniso", "curve", "ring", "slab", "heavy"]); c = rng.normal(0, spread, di)
        Q, _ = np.linalg.qr(rng.normal(size=(di, di))); s = np.exp(rng.normal(0, dens))
        if kind in ("blob", "aniso", "heavy"):
            Z = rng.standard_t(3, (nk, di)) if kind == "heavy" else rng.normal(0, 1, (nk, di))
            X[m] = (Z * np.exp(rng.normal(0, .9 if kind == "aniso" else .2, di)) * s) @ Q.T + c
        elif kind == "curve":
            t = rng.uniform(0, 1, nk)[:, None]; P = c + t * rng.normal(0, 4, di)
            for f in range(1, 4): P = P + rng.uniform(.3, 1.5) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * rng.normal(0, 1, di)
            X[m] = P + rng.normal(0, rng.uniform(.05, .3) * s, (nk, di))
        elif kind == "ring":
            u = rng.uniform(0, 2 * np.pi, nk)[:, None]; r = rng.uniform(1, 4); e1, e2 = Q[:, 0], Q[:, min(1, di - 1)]
            X[m] = c + r * (np.cos(u) * e1 + np.sin(u) * e2) + rng.normal(0, rng.uniform(.05, .3) * s, (nk, di))
        else: X[m] = (rng.uniform(-1, 1, (nk, di)) * rng.uniform(.5, 3, di) * s) @ Q.T + c
    if d > di: Q, _ = np.linalg.qr(rng.normal(size=(d, d))); X = np.c_[X, np.zeros((n, d - di))] @ Q.T
    X = X + rng.normal(0, rng.uniform(0, .3), X.shape)
    if rng.random() < .3:   # background noise points keep the label of the nearest real point
        q = int(n * rng.uniform(.02, .08)); ix = rng.choice(n, q, replace=False); keep = np.setdiff1d(np.arange(n), ix)
        X[ix] = rng.uniform(X.min(0), X.max(0), (q, X.shape[1])); from scipy.spatial.distance import cdist; y[ix] = y[keep][cdist(X[ix], X[keep]).argmin(1)]
    if rng.random() < .1 and K > 3: y = np.array([min(v, rng.integers(1, K)) if v > K // 2 else v for v in y])   # nested: some groups merged in the truth
    _, y = np.unique(y, return_inverse=True); return X, y

# ---------------- real practice slices ----------------
REAL = []
def real_slice(rng, files):
    f = files[int(rng.integers(len(files)))]
    with np.load(f) as z: X, y = z["X"].astype(np.float64), z["y"].astype(int)
    C = y.max() + 1; cls = rng.choice(C, int(rng.integers(2, min(C, 10) + 1)), replace=False) if (C > 10 or rng.random() < .5) else np.arange(C)
    rows = np.where(np.isin(y, cls))[0]; rows = rng.choice(rows, min(int(rng.integers(150, 401)), len(rows)), replace=False)
    Xs = X[rows]; _, yy = np.unique(y[rows], return_inverse=True); return Xs, yy

def make_item(seed, files, p_real):
    rng = np.random.default_rng(seed)
    for _ in range(5):
        try:
            X, y = real_slice(rng, files) if (files and rng.random() < p_real) else synth(rng)
            if len(np.unique(y)) < 2 or len(X) < 40: continue
            pf, idx, ef = feats(X); return dict(pf=pf, idx=idx, ef=ef, y=y.astype(np.int64))
        except Exception: continue
    X, y = synth(rng); pf, idx, ef = feats(X); return dict(pf=pf, idx=idx, ef=ef, y=y.astype(np.int64))

if __name__ == "__main__":
    import torch, torch.nn as nn, torch.nn.functional as Fn
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score as ari
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out_prt2"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--minutes", type=float, default=60)
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
    LOG = open(f"{args.out}/prt2_log.txt", "a")
    def log(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

    def split_files(sp):
        out = []
        for f in sorted(glob.glob("data/raw/*.npz")):
            with np.load(f, allow_pickle=True) as z: typ, grp = str(z["type"]), str(z["group"])
            if T.split_of(typ, grp) == sp: out.append(f)
        return out
    TRF, VAF = split_files("train"), split_files("val")
    log(f"real practice files {len(TRF)}, val files {len(VAF)}")

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(s):
            wi = torch.utils.data.get_worker_info(); base = (wi.id if wi else 0) * 10 ** 7 + int(time.time()) % 10 ** 6
            for t in range(10 ** 9): yield make_item(base + t, TRF, .35)
    def collate(items, train=False):
        nmax = max(len(it["y"]) for it in items); B = len(items)
        pf = torch.zeros(B, nmax, NPF); idx = torch.zeros(B, nmax, K_NB, dtype=torch.long); ef = torch.zeros(B, nmax, K_NB, NEF); mask = torch.zeros(B, nmax, dtype=torch.bool); ys = []
        for b, it in enumerate(items):
            n = len(it["y"]); pf[b, :n] = torch.from_numpy(it["pf"]); idx[b, :n] = torch.from_numpy(it["idx"]); ef[b, :n] = torch.from_numpy(it["ef"]); mask[b, :n] = True; ys.append(it["y"])
            if train: pf[b, :n, LAP0:LAP0 + 8] *= (torch.randint(0, 2, (8,)) * 2 - 1).float()   # an eigenvector's sign means nothing
        return pf, idx, ef, mask, ys

    class NbrAttn(nn.Module):
        def __init__(s, d, h=4):
            super().__init__(); s.h, s.dh = h, d // h; s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
            s.eb = nn.Sequential(nn.Linear(NEF, 32), nn.GELU(), nn.Linear(32, h)); s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); s.g = nn.Linear(d, d)
        def forward(s, x, idx, ef, mask):
            B, n, d = x.shape; q, k, v = s.qkv(s.ln1(x)).chunk(3, -1)
            gi = idx.reshape(B, n * K_NB, 1).expand(-1, -1, d)
            kn = k.gather(1, gi).view(B, n, K_NB, s.h, s.dh); vn = v.gather(1, gi).view(B, n, K_NB, s.h, s.dh)
            att = (q.view(B, n, 1, s.h, s.dh) * kn).sum(-1) / math.sqrt(s.dh) + s.eb(ef)
            w = att.softmax(2); out = (w[..., None] * vn).sum(2).reshape(B, n, d)
            x = x + s.o(out); mf = mask[..., None].float(); glob_ = (x * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1)
            x = x + s.g(glob_); return x + s.ff(s.ln2(x))
    class Detector(nn.Module):
        def __init__(s, d=128, L=6, S=S_SLOTS, T_=3):
            super().__init__(); s.inp = nn.Sequential(nn.Linear(NPF, d), nn.GELU(), nn.Linear(d, d)); s.layers = nn.ModuleList([NbrAttn(d) for _ in range(L)])
            s.slots = nn.Parameter(torch.randn(S, d) * .5); s.T = T_; s.lnx, s.lns = nn.LayerNorm(d), nn.LayerNorm(d)
            s.q, s.k, s.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d); s.gru = nn.GRUCell(d, d); s.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        def forward(s, pf, idx, ef, mask, return_all=False):
            x = s.inp(pf)
            for l in s.layers: x = l(x, idx, ef, mask)
            xs = s.lnx(x); k, v = s.k(xs), s.v(xs); B, n, d = x.shape; sl = s.slots[None].expand(B, -1, -1).contiguous()
            for _ in range(s.T):
                lg = torch.einsum("bnd,bsd->bns", k, s.q(s.lns(sl))) / math.sqrt(d); a = lg.softmax(-1) * mask[..., None]   # slots compete for each point
                wts = a / a.sum(1, keepdim=True).clamp(min=1e-6); upd = torch.einsum("bns,bnd->bsd", wts, v)
                sl = s.gru(upd.reshape(-1, d), sl.reshape(-1, d)).view(B, -1, d); sl = sl + s.mlp(sl)
            lg = torch.einsum("bnd,bsd->bns", k, s.q(s.lns(sl))) / math.sqrt(d)
            return (lg, sl) if return_all else lg

    def match_loss(lg, mask, ys):
        """each true group is matched to the slot that fits it best (Hungarian), then cross-entropy on those targets"""
        lp = lg.log_softmax(-1); tot, cnt = 0, 0
        for b, y in enumerate(ys):
            n = len(y); L = lp[b, :n]; yt = torch.from_numpy(y).to(lg.device); K = int(y.max()) + 1
            cost = -torch.zeros(K, lg.shape[-1], device=lg.device).index_add_(0, yt, L).detach().cpu().numpy()
            r, c = linear_sum_assignment(cost); tgt = torch.from_numpy(c[np.argsort(r)]).to(lg.device)[yt]
            tot = tot + Fn.nll_loss(L, tgt, reduction="sum"); cnt += n
        return tot / cnt

    def labels_of(model, it):
        with torch.no_grad():
            pf, idx, ef, mask, _ = collate([dict(it, y=np.zeros(len(it["pf"]), np.int64))])
            lg = model(pf.to(dev), idx.to(dev), ef.to(dev), mask.to(dev)); return lg[0].argmax(-1).cpu().numpy()

    model = Detector().to(dev); opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.02)
    log(f"PRT Tree v2 (graph coordinates): {sum(p.numel() for p in model.parameters())/1e6:.2f}M weights, {S_SLOTS} detector slots, {K_NB} neighbours")
    # fixed validation: real val slices + made-up, built once
    rng = np.random.default_rng(123); VAL = []
    for t in range(20 if args.smoke else 300):
        try: X, y = (real_slice(rng, VAF) if (VAF and t % 2 == 0) else synth(rng)); pf, idx, ef = feats(X); VAL.append(dict(pf=pf, idx=idx, ef=ef, y=y))
        except Exception: pass
    def val_score():
        model.eval(); s = np.mean([ari(it["y"], labels_of(model, it)) for it in VAL]); model.train(); return s
    dl = torch.utils.data.DataLoader(Stream(), batch_size=16 if args.smoke else 32, num_workers=2 if args.smoke else max(4, min(48, os.cpu_count() - 4)), collate_fn=lambda items: collate(items, True), prefetch_factor=4)
    t0 = time.time(); best, step, budget = -1, 0, (1.5 if args.smoke else args.minutes) * 60
    sched_total = 30 if args.smoke else 10 ** 9
    for pf, idx, ef, mask, ys in dl:
        lr = 3e-4 * min(1, step / 500) * (0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / budget))) * .95 + .05)
        for g in opt.param_groups: g["lr"] = lr
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg = model(pf.to(dev), idx.to(dev), ef.to(dev), mask.to(dev))
        loss = match_loss(lg.float(), mask, ys); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        if step % (10 if args.smoke else 1000) == 0 or time.time() - t0 > budget or step >= sched_total:
            v = val_score()
            if v > best: best = v; torch.save(model.state_dict(), f"{args.out}/detector.pt")
            log(f"step {step} ({(time.time()-t0)/60:.0f} min, {step*dl.batch_size} practice sets seen) loss {loss.item():.3f} val ARI {v:.3f} (best {best:.3f})")
        if time.time() - t0 > budget or step >= sched_total: break
    model.load_state_dict(torch.load(f"{args.out}/detector.pt")); model.eval()

    # ---------------- test 1: the fresh confirmation slices, per slice against the stored scores ----------------
    rng_b = np.random.default_rng(7)
    def boot(a, b):
        d = a - b; bs = np.array([d[rng_b.integers(0, len(d), len(d))].mean() for _ in range(10000)]); return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d > .01).sum()), int((d < -.01).sum())
    res = {"val_best": float(best), "steps": step}
    CF = "out_confirm"
    if os.path.exists(f"{CF}/test.npz") and glob.glob("data/fresh/*.npz") and not args.smoke:
        z = np.load(f"{CF}/test.npz"); meta = json.load(open(f"{CF}/test.json")); R = json.load(open(f"{CF}/results.json")); A, M = z["ari"], z["M"]; O = T.OPTS
        assert A.shape[1] == len(O), "option list differs from the confirmation run"
        kms = [i for i, o in enumerate(O) if o[0] == "raw" and o[1] == "kmeans"]; br = R["best_recipe"]; bix = [i for i, o in enumerate(O) if o[0] == br[0] and o[1] == br[1]]
        col = {"sil": 0, "silraw": 1, "ch": 2, "db": 3, "steady": 7, "agree": 8}.get(br[2]); sg = -1 if br[2] == "db" else 1
        two = np.array([t["ari"] for t in R["test_tasks"]]); rows = {k: [] for k in ("detector", "two-step picker", "crowd's pick", "best fixed (UMAP+k-means)", "k-means + silhouette", "best possible")}
        groups = []; done = 0
        for i, mm in enumerate(meta):
            f = mm["src"]; sp = dict(src=f, split="test", seed=mm["seed"])
            if not os.path.exists(f): continue
            X, y = T.load_task(sp)
            if len(X) != mm["n"] or len(np.unique(y)) != mm["k"]: log(f"  slice mismatch {mm['name']} (n {len(X)} vs {mm['n']}); skipped"); continue
            pf, idx, ef = feats(X); lab = labels_of(model, dict(pf=pf, idx=idx, ef=ef))
            rows["detector"].append(ari(y, lab)); rows["two-step picker"].append(two[i]); rows["crowd's pick"].append(A[i, M[i, :, 8].argmax()])
            rows["best fixed (UMAP+k-means)"].append(A[i, bix[int((sg * M[i, bix, col]).argmax())]] if col is not None else A[i, bix[0]])
            rows["k-means + silhouette"].append(A[i, kms[int(M[i, kms, 0].argmax())]]); rows["best possible"].append(A[i].max()); groups.append((mm["type"], mm["group"])); done += 1
        log(f"\n== PRT2 TEST fresh confirmation slices: {done} slices ==")
        G = sorted(set(groups)); gi = {g: [j for j, x in enumerate(groups) if x == g] for g in G}
        per = {k: np.array([np.mean([v[j] for j in gi[g]]) for g in G]) for k, v in rows.items()}
        out = {}
        for k, a in sorted(per.items(), key=lambda x: -x[1].mean()):
            c = boot(per["detector"], a) if k != "detector" else (0, 0, 0, 0, 0); out[k] = dict(mean=float(a.mean()), detector_minus_this=[float(x) for x in c])
            log(f"  {a.mean():.3f}  {k:28s}" + ("" if k == "detector" else f"  detector minus this: {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] W-L {c[3]}-{c[4]}"))
        for typ in sorted({g[0] for g in G}):
            sel = [j for j, g in enumerate(G) if g[0] == typ]; log(f"    {typ}: " + " | ".join(f"{k[:16]} {per[k][sel].mean():.3f}" for k in per))
        res["fresh"] = dict(n_groups=len(G), scores=out)
    # ---------------- test 2: the 143 two-D sets ----------------
    BL = json.load(open("data/bench2d.json")); d2 = []
    for b in (BL[:5] if args.smoke else BL):
        X, y = np.array(b["P"], float), np.array(b["L"]); pf, idx, ef = feats(X); d2.append(ari(y, labels_of(model, dict(pf=pf, idx=idx, ef=ef))))
    res["bench2d_mean"] = float(np.mean(d2)); log(f"\n== PRT2 TEST 2-D sets: detector {np.mean(d2):.3f} on {len(d2)} sets (k-means 0.627, HDBSCAN 0.667, v1 picker 0.660 on the same sets)")
    # detector maps for the Tool Lab: which points each slot grabbed, on a few 2-D sets
    demo = []
    for nm in ["deric/2d-4c", "deric/zelnik4", "fcps/twodiamonds", "sipu/flame", "wut/twosplashes", "sipu/compound", "deric/longsquare", "sipu/jain"]:
        b = next((x for x in BL if x["name"] == nm), None)
        if b is None: continue
        X = np.array(b["P"], float); pf, idx, ef = feats(X)
        with torch.no_grad():
            p_, i_, e_, m_, _ = collate([dict(pf=pf, idx=idx, ef=ef, y=np.zeros(len(X), np.int64))]); lg = model(p_.to(dev), i_.to(dev), e_.to(dev), m_.to(dev))[0].float().softmax(-1).cpu().numpy()
        demo.append(dict(name=nm, P=b["P"], L=b["L"], soft=np.round(lg, 3).tolist(), ari=float(ari(b["L"], lg.argmax(1)))))
    json.dump(demo, open(f"{args.out}/prt2_demo.json", "w")); json.dump(res, open(f"{args.out}/results_prt2.json", "w"))
    log("PRT2 DONE")
