# Dec 27: head-to-head with learned clusterers and stronger classic rivals (rules: DECISIONS.md "Head-to-head").
#   python rivals2.py classic <bench.json> <out.json>     spectral (self-tuning, eigengap K) + HDBSCAN (min size by DBCV, and best-by-labels ceiling)
#   python rivals2.py tabclust <bench.json> <out.json>    TabClustPFN auto K / told K   (run from anywhere; repo path via RIVALS)
#   python rivals2.py clusterpfn <bench.json> <out.json>  Cluster-PFN hard/easy, auto K / told K
import os, sys, json, time, ast, warnings
import numpy as np
warnings.filterwarnings("ignore")
MODE, BENCH, OUT = sys.argv[1:4]; OUT = os.path.abspath(OUT)
RIV = os.environ.get("RIVALS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rivals_ext"))
sets = json.load(open(BENCH))
from sklearn.metrics import adjusted_rand_score as ari
def tk(y): return len(set(v for v in y if v != -1))

def classic():
    from scipy.sparse.csgraph import laplacian
    from scipy.linalg import eigh
    from sklearn.cluster import KMeans, HDBSCAN
    from sklearn.neighbors import NearestNeighbors
    import hdbscan.validity as hv
    def spectral(X):
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); s = np.sort(D, 1)[:, min(7, len(X) - 1)] + 1e-12
        A = np.exp(-D ** 2 / (s[:, None] * s[None])); np.fill_diagonal(A, 0)
        L = laplacian(A, normed=True); w, V = eigh(L); kmax = min(20, len(X) - 1)
        k = int(np.argmax(np.diff(w[:kmax + 1])[1:]) + 2)   # gap after the k-th smallest eigenvalue, k in 2..kmax
        U = V[:, :k]; U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
        return KMeans(k, n_init=10, random_state=0).fit_predict(U)
    GRID = (5, 10, 15, 20, 25, 30, 40, 50)
    def hdb(X, y):
        labs, scores = {}, {}
        for m in GRID:
            if m >= len(X) // 2: continue
            l = HDBSCAN(min_cluster_size=m).fit_predict(X); labs[m] = l
            try: scores[m] = float(hv.validity_index(X.astype(np.float64), l)) if len(set(l) - {-1}) >= 2 else -1.0
            except Exception: scores[m] = -1.0
        mdb = max(scores, key=lambda m: (scores[m], -m)); mbest = max(labs, key=lambda m: ari(y, labs[m]))
        return labs[mdb], mdb, labs[mbest], mbest
    out = []
    for b in sets:
        X = np.asarray(b["P"], float); y = b["L"]; r = {"name": b["name"], "k_true": tk(y)}
        t0 = time.time(); l = spectral(X); r["spectral"] = l.tolist(); r["t_spectral"] = time.time() - t0
        t0 = time.time(); a, ma, c, mc = hdb(X, y); r["hdbdbcv"] = a.tolist(); r["m_hdbdbcv"] = ma; r["hdbbest"] = c.tolist(); r["m_hdbbest"] = mc; r["t_hdb"] = time.time() - t0
        out.append(r); print(b["name"], {k: round(ari(y, r[k]), 3) for k in ("spectral", "hdbdbcv", "hdbbest")}, flush=True)
    return out

def tabclust():
    import torch, pandas as pd
    repo = os.path.join(RIV, "TabClustPFN"); sys.path.insert(0, repo); os.chdir(repo)
    from cluster import load_model
    from configs.inference_config import InferenceConfig, MgrConfig
    from utils.preprocess import DataPreprocessor
    src = open(os.path.join(repo, "exp", "run_Softari.py")).read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "predict_labels")
    ns = {"torch": torch, "np": np}; exec(compile(ast.Module(body=[fn], type_ignores=[]), "run_Softari.predict_labels", "exec"), ns); pl = ns["predict_labels"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model = load_model(os.path.join(repo, "checkpoints", "step-10000.ckpt"), dev)
    mgr = MgrConfig(use_amp=False, device=dev); icfg = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, CLUSTER_CONFIG=mgr, K_BATCH_SIZE=None)
    prep = lambda xs: DataPreprocessor(categorical_encoding="label", nan_strategy="zero", normalization="z-norm", remove_zero_variance=True).fit_transform(pd.DataFrame(xs))
    @torch.no_grad()
    def run(xs, k=None):
        X = torch.from_numpy(prep(xs).astype(np.float64)).float().to(dev).unsqueeze(0)
        if k is None:
            o = model(X, num_classes=torch.tensor([model.max_classes], device=dev), predict_k=True, inference_config=icfg); p, kk = pl(o, None, config={"use_true_k": False})
        else:
            kt = torch.tensor([k], device=dev); o = model(X, num_classes=kt, inference_config=icfg, predict_k=False); p, kk = pl(o if isinstance(o, tuple) else (o,), kt, config={"use_true_k": True})
        return p.squeeze(0).cpu().numpy().tolist()
    out = []
    for b in sets:
        X = np.asarray(b["P"], float); y = b["L"]; k = tk(y); r = {"name": b["name"], "k_true": k}
        t0 = time.time(); r["tabauto"] = run(X); r["t_tabauto"] = time.time() - t0
        r["tabtrueK"] = run(X, min(k, model.max_classes)) if k >= 2 else [0] * len(X)
        out.append(r); print(b["name"], round(ari(y, r["tabauto"]), 3), round(ari(y, r["tabtrueK"]), 3), flush=True)
    return out

def clusterpfn():
    import torch
    from sklearn.preprocessing import MinMaxScaler
    repo = os.path.join(RIV, "Cluster-PFN"); sys.path.insert(0, repo); import transformer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); transformer.device = dev
    def load(path):
        m = transformer.Transformer(256, 4, 512, 4, in_features=2, buckets_size=10)
        m.load_state_dict(torch.load(os.path.join(repo, path), map_location="cpu", weights_only=True)["model_state_dict"]); return m.to(dev).eval()
    M = {"hard": load("models/models_original/pfn_hard_2D.pt"), "easy": load("models/models_original/pfn_easy_2D.pt")}
    @torch.no_grad()
    def run(xs, w, k=None):
        X = torch.tensor(np.nan_to_num(MinMaxScaler().fit_transform(xs)), dtype=torch.float32, device=dev).unsqueeze(1)
        if k is None:
            _, co = M[w](X, torch.full((1, 1), 0, dtype=torch.long, device=dev)); k = int(torch.argmax(co, dim=-1).item()) + 1
        k = min(k, 10); lg, _ = M[w](X, torch.full((1, 1), k, dtype=torch.long, device=dev))
        return torch.argmax(lg.squeeze(1), dim=1).cpu().numpy().tolist()
    out = []
    for b in sets:
        X = np.asarray(b["P"], float); y = b["L"]; k = tk(y); r = {"name": b["name"], "k_true": k}
        for w in ("hard", "easy"):
            t0 = time.time(); r[f"cpfn{w}"] = run(X, w); r[f"t_cpfn{w}"] = time.time() - t0; r[f"cpfn{w}trueK"] = run(X, w, max(k, 1))
        out.append(r); print(b["name"], {kk: round(ari(y, r[kk]), 3) for kk in ("cpfnhard", "cpfneasy", "cpfnhardtrueK")}, flush=True)
    return out

R = {"classic": classic, "tabclust": tabclust, "clusterpfn": clusterpfn}[MODE]()
for r, b in zip(R, sets):
    for k in [k for k in list(r) if isinstance(r[k], list)]: r["ari_" + k] = float(ari(b["L"], r[k]))
json.dump(R, open(OUT, "w")); print("RIVALS DONE", MODE, len(R), {k[4:]: round(float(np.mean([r[k] for r in R])), 3) for k in R[0] if k.startswith("ari_")})
