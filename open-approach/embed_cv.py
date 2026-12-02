"""LOCAL. Step 2: do embeddings add anything to the current model?   python embed_cv.py
Compares the edit-feature blend (0.7 RF + 0.3 Ridge) with the same blend plus embedding features, on the shared
folds AND on 10 repeated splits (paired), because a single CV number misled us once before (the LLM score).
Embedding feature sets (any encoder files emb_train_<name>.npz found in this folder are used):
  +cos      : cosine(q, r) per encoder (1 feature per encoder)
  +cos+pca  : cosine + the first 8 PCA components of the change vector (r - q), PCA fit on training folds only
"""
import sys, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent / "submission"))
from open_features import feature_matrix
import train_open as T

df = pd.read_csv(T.CSV); y = df.manual_grade.values.astype(float); M, _ = feature_matrix(df.q, df.r)
shared = pd.read_csv("folds.csv").set_index("id").loc[df["id"], "fold"].values
strat = pd.cut(y, [-1, 50, 70, 85, 100], labels=False)
E = {}
for p in sorted(glob.glob("emb_train_*.npz")):
    z = np.load(p, allow_pickle=False); name = Path(p).stem.replace("emb_train_", "")
    order = pd.Series(range(len(z["ids"])), index=z["ids"]).loc[df["id"].astype(str)].values
    E[name] = (z["q_vectors"][order], z["r_vectors"][order])
assert E, "no emb_train_*.npz found - run embed_encode_train.py first"
print("encoders:", {k: v[0].shape for k, v in E.items()})
COS = np.column_stack([(q * r).sum(1) for q, r in E.values()])

def preds(use_cos, use_pca, folds):
    p = np.zeros(len(y))
    for k in range(5):
        tr, te = folds != k, folds == k
        parts_tr, parts_te = [M[tr]], [M[te]]
        if use_cos: parts_tr.append(COS[tr]); parts_te.append(COS[te])
        if use_pca:
            for q, r in E.values():
                d = r - q; pca = PCA(8, random_state=0).fit(d[tr])
                parts_tr.append(pca.transform(d[tr])); parts_te.append(pca.transform(d[te]))
        A, B = np.hstack(parts_tr), np.hstack(parts_te)
        rf, rd = T.make_rf().fit(A, y[tr]), T.make_ridge().fit(A, y[tr])
        p[te] = np.clip(0.7 * rf.predict(B) + 0.3 * rd.predict(B), 0, 100)
    return p
rm = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))

print("\n== Signal check ==")
for i, n in enumerate(E): print(f"{n}: corr(cos(q,r), grade) = {np.corrcoef(COS[:, i], y)[0,1]:+.2f}   (positive = more similar -> higher grade)")
res = {"edit features only": preds(0, 0, shared), "+ cos": preds(1, 0, shared), "+ cos + pca": preds(1, 1, shared)}
print("\n== Shared folds (folds.csv) ==")
for k, p in res.items(): print(f"{k:22s} RMSE {rm(p):.2f}  MAE {np.mean(abs(p-y)):.2f}  Pearson {np.corrcoef(p,y)[0,1]:.2f}  under/over {(p<y).sum()}/{(p>y).sum()}")

print("\n== 10 repeated splits, paired against 'edit features only' ==")
d1, d2 = [], []
for s in range(10):
    f = np.zeros(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(M, strat)): f[te] = k
    b = rm(preds(0, 0, f)); d1.append(rm(preds(1, 0, f)) - b); d2.append(rm(preds(1, 1, f)) - b)
    print(f"seed {s}: base {b:.2f} | +cos {d1[-1]:+.2f} | +cos+pca {d2[-1]:+.2f}", flush=True)
for n, d in (("+ cos", d1), ("+ cos + pca", d2)):
    d = np.array(d); print(f"{n:12s} mean change {d.mean():+.2f} (std {d.std():.2f}), better in {(d<0).sum()}/10 splits")
print("\nWorth building only if the mean change is about -0.25 or better AND it helps in at least 8/10 splits.")
print("(Embeddings are deterministic, so unlike the LLM score there is no call-to-call noise to worry about.)")
