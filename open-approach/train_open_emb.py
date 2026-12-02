"""LOCAL ONLY. Trains the final Open Approach: edit features + embedding cosines. Writes the weights the grader loads.
Needs emb_train_minilm.npz and emb_train_jina_code.npz (from embed_encode_train.py), training_data_Part2.csv, folds.csv.

  python train_open_emb.py                      # CV check + fit + save submission/weights/approach6.joblib
  python train_open_emb.py --out /tmp/w/approach6.joblib   # save elsewhere (testing)

The artifact keeps TWO blends: edit-features only (used for any row with no embedding cosine) and
edit features + cosines (used otherwise).
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "submission"))
from open_features import feature_matrix
import train_open as T

MODELS = ["minilm", "jina_code"]          # order matters: must match approach6.py (it reads art["emb"]["models"])
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(T.OUT)); a = ap.parse_args()
df = pd.read_csv(T.CSV); y = df.manual_grade.values.astype(float); M, names = feature_matrix(df.q, df.r)
assert not np.isnan(M).any()
cols = []
for n in MODELS:
    z = np.load(f"emb_train_{n}.npz", allow_pickle=False)
    order = pd.Series(range(len(z["ids"])), index=z["ids"]).loc[df["id"].astype(str)].values
    cols.append((z["q_vectors"][order] * z["r_vectors"][order]).sum(axis=1))
C = np.column_stack(cols); X2 = np.hstack([M, C])
print("cosine(q,r) correlation with grade:", {n: round(float(np.corrcoef(C[:, i], y)[0, 1]), 2) for i, n in enumerate(MODELS)})

fold = pd.read_csv("folds.csv").set_index("id").loc[df["id"], "fold"].values
def cv(X):
    p = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        rf, rd = T.make_rf().fit(X[tr], y[tr]), T.make_ridge().fit(X[tr], y[tr])
        p[te] = np.clip(T.W_RF * rf.predict(X[te]) + (1 - T.W_RF) * rd.predict(X[te]), 0, 100)
    return T.metrics(y, p)
print(pd.DataFrame({"edit features only": cv(M), "edit features + cosines": cv(X2)}).T.round(2).to_string())

art = dict(rf=T.make_rf().fit(M, y), ridge=T.make_ridge().fit(M, y), names=names, w_rf=T.W_RF, shift=T.SHIFT,
           train_mean=float(y.mean()),
           emb=dict(rf=T.make_rf().fit(X2, y), ridge=T.make_ridge().fit(X2, y), models=MODELS))
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); joblib.dump(art, out, compress=3)
print("saved", out, out.stat().st_size, "bytes")
