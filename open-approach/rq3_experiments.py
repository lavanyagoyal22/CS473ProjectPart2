"""RQ3 for the Open Approach (Approach 6): two design choices, everything else held fixed.
  Experiment 1: blend weight on the random forest (Ridge only ... RF only)
  Experiment 2: which feature groups the model sees (text / AST / clause-change / combinations)

Every setting is scored two ways:
  - shared folds: the team's folds.csv (the same folds used for every approach)
  - 5 random stratified splits (seeds 0-4): mean +/- std of RMSE, to show how much of a difference is just noise
Nothing is fit outside a training fold. Run with the grader-pinned environment:

  python rq3_experiments.py

Needs training_data_Part2.csv and folds.csv in this folder. Writes rq3_blend_weight.csv, rq3_feature_groups.csv
and (if matplotlib is installed: pip install matplotlib) rq3_blend_weight.png, rq3_feature_groups.png.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent / "submission"))
from open_features import feature_matrix
import train_open as T

df = pd.read_csv(T.CSV); y = df.manual_grade.values.astype(float)
M, names = feature_matrix(df.q, df.r); idx = {n: i for i, n in enumerate(names)}
shared = pd.read_csv("folds.csv").set_index("id").loc[df["id"], "fold"].values
strat = pd.cut(y, [-1, 50, 70, 85, 100], labels=False)
SEEDS = [0, 1, 2, 3, 4]

TEXT = ["char_lev_norm", "tok_lev", "tok_lev_norm", "len_q", "len_r", "len_ratio"]
AST = ["ins", "rem", "upd", "mov", "keep", "nq", "nr", "ast_edits", "ast_edit_norm", "ast_edit_frac_r", "parse_fail"]
CLAUSE = [n for n in names if n.startswith("d_")]
GROUPS = {"text only": TEXT, "AST only": AST, "clause changes only": CLAUSE,
          "text + AST": TEXT + AST, "all features (submitted)": names}
WEIGHTS = {"Ridge only": 0.0, "0.3 RF + 0.7 Ridge": 0.3, "0.5 RF + 0.5 Ridge": 0.5,
           "0.7 RF + 0.3 Ridge (submitted)": 0.7, "RF only": 1.0}

def folds_for(seed):
    if seed == "shared":
        return shared
    f = np.zeros(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(M, strat)):
        f[te] = k
    return f

def oof(cols, weights, fold):
    """Out-of-fold predictions for several blend weights at once (RF and Ridge are fit once per fold)."""
    X = M[:, [idx[c] for c in cols]]; P = {w: np.zeros(len(y)) for w in weights}
    for k in range(5):
        tr, te = fold != k, fold == k
        rf, rd = T.make_rf().fit(X[tr], y[tr]), T.make_ridge().fit(X[tr], y[tr])
        a, b = rf.predict(X[te]), rd.predict(X[te])
        for w in weights:
            P[w][te] = np.clip(w * a + (1 - w) * b, 0, 100)
    return P

def summarize(rows):
    """rows: {setting: {'shared': preds, seed: preds, ...}} -> table."""
    out = {}
    for name, runs in rows.items():
        sh = T.metrics(y, runs["shared"])
        rm = [T.metrics(y, runs[s])["RMSE"] for s in SEEDS]
        mm = [T.metrics(y, runs[s]) for s in SEEDS]
        out[name] = {"RMSE (shared folds)": sh["RMSE"], "MAE (shared)": sh["MAE"], "Pearson (shared)": sh["Pearson"],
                     "under (shared)": sh["under"], "over (shared)": sh["over"],
                     "RMSE mean (5 splits)": np.mean(rm), "RMSE std (5 splits)": np.std(rm)}
    return pd.DataFrame(out).T

def plot(tab, title, path):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        print(f"  (matplotlib not installed - skipped {path}; run: pip install matplotlib)"); return
    fig, ax = plt.subplots(figsize=(8, 0.8 * len(tab) + 1.8))
    m, sd = tab["RMSE mean (5 splits)"].values, tab["RMSE std (5 splits)"].values
    ax.errorbar(m, range(len(tab)), xerr=sd, fmt="o", color="#4C72B0", ecolor="#4C72B0", capsize=4, markersize=7)
    ax.set_yticks(range(len(tab))); ax.set_yticklabels(tab.index); ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3)
    ax.set_xlim((m - sd).min() - 0.3, (m + sd).max() + 0.7)
    ax.set_xlabel("CV RMSE (lower is better): mean +/- std over 5 random splits"); ax.set_title(title)
    for i, (v, e) in enumerate(zip(m, sd)): ax.text(v + e + 0.06, i, f"{v:.2f}", va="center", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); print("  saved", path)

splits = ["shared"] + SEEDS
# ---- Experiment 1: blend weight (all features) ----
runs1 = {n: {} for n in WEIGHTS}
for s in splits:
    P = oof(names, list(WEIGHTS.values()), folds_for(s))
    for n, w in WEIGHTS.items(): runs1[n][s] = P[w]
t1 = summarize(runs1)
print("== Experiment 1: blend weight (all features) =="); print(t1.round(2).to_string())
t1.round(3).to_csv("rq3_blend_weight.csv"); plot(t1, "RQ3 - blend weight (all features)", "rq3_blend_weight.png")

# ---- Experiment 2: feature groups (0.7 / 0.3 blend) ----
runs2 = {n: {} for n in GROUPS}
for s in splits:
    f = folds_for(s)
    for n, cols in GROUPS.items(): runs2[n][s] = oof(cols, [0.7], f)[0.7]
t2 = summarize(runs2)
print("\n== Experiment 2: feature groups (0.7 RF + 0.3 Ridge) =="); print(t2.round(2).to_string())
t2.round(3).to_csv("rq3_feature_groups.csv"); plot(t2, "RQ3 - feature groups (0.7 RF + 0.3 Ridge)", "rq3_feature_groups.png")

# ---- Paired comparison of the close calls: same 5 splits, so split-to-split difficulty cancels out ----
def paired(ra, rb):
    d = np.array([T.metrics(y, ra[s])["RMSE"] - T.metrics(y, rb[s])["RMSE"] for s in SEEDS])
    return {"mean RMSE difference (first - second)": d.mean(), "std of difference": d.std(),
            "first setting better in (of 5 splits)": int((d < 0).sum())}
sub = "0.7 RF + 0.3 Ridge (submitted)"; allf = "all features (submitted)"
pc = pd.DataFrame({
    "0.7 blend vs RF only": paired(runs1[sub], runs1["RF only"]),
    "0.7 blend vs 0.5 blend": paired(runs1[sub], runs1["0.5 RF + 0.5 Ridge"]),
    "all features vs AST only": paired(runs2[allf], runs2["AST only"]),
    "all features vs text + AST": paired(runs2[allf], runs2["text + AST"]),
}).T
print("\n== Paired comparisons on the same 5 splits (negative = first setting has lower RMSE) =="); print(pc.round(3).to_string())
pc.round(3).to_csv("rq3_paired_comparisons.csv")

print("\nConstant-prediction baseline RMSE for reference: %.2f" % T.metrics(y, np.full(len(y), y.mean()))["RMSE"])
