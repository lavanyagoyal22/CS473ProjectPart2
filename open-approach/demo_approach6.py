"""LOCAL. Live demo of Approach 6 for the presentation (loads the saved weights - no training).

  python demo_approach6.py --ids 85 6 111 --step   # pairs from training_data_Part2.csv by id; Enter = next pair
  python demo_approach6.py --q "SELECT ..." --r "SELECT ..."   # type your own pair live
  python demo_approach6.py --csv my_pairs.csv      # any CSV with columns q and r (id and manual_grade optional)

For each pair it shows: the two queries, the AST edits, the edit features, the embedding similarities
(MiniLM and Jina Code), the prediction with edit features only and the final prediction, and the manual grade.
Note: the training pairs were part of the training data, so this shows HOW the tool works, not its accuracy.
Needs the staff encoders for the embedding lines (create_environment.py --download-encoders); without them the
demo still runs and shows the edit-features-only prediction.
"""
import argparse, json, sys, textwrap
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="training_data_Part2.csv")
ap.add_argument("--ids", nargs="*", type=int, default=[85, 6, 111])
ap.add_argument("--q", default=None, help="a custom original query (use with --r)")
ap.add_argument("--r", default=None, help="a custom repaired query (use with --q)")
ap.add_argument("--step", action="store_true", help="wait for Enter after each pair (lets you talk)")
ap.add_argument("--weights", default=str(HERE / "submission" / "weights"))
ap.add_argument("--assets", default=str(Path("~/cs473_env/local_assets/assets.json").expanduser()))
ap.add_argument("--local-env", default=str(Path("~/cs473_env/local_environment").expanduser()))
a = ap.parse_args()
sys.path.insert(0, str(HERE / "submission"))
if Path(a.local_env).exists(): sys.path.insert(0, a.local_env)       # so embedding_assets can be imported
import approach6
from open_features import parse, feature_matrix, features
from sqlglot.diff import diff, Insert, Remove, Update, Move

assets = json.loads(Path(a.assets).read_text()) if Path(a.assets).exists() else {}
model = approach6.load_model(a.weights, {"threads": 4}, assets)
if a.q and a.r:
    df = pd.DataFrame([{"id": "custom", "q": a.q, "r": a.r}])
else:
    df = pd.read_csv(a.csv)
    if "id" in df.columns and a.ids and a.csv.endswith("training_data_Part2.csv"):
        df = df.set_index("id").loc[[i for i in a.ids if i in set(df["id"])]].reset_index()   # keep the order given in --ids
df = df.reset_index(drop=True)
rows = [dict(id=str(r.get("id", i)), q=r["q"], r=r["r"]) for i, r in df.iterrows()]
import io, contextlib
with contextlib.redirect_stderr(io.StringIO()):      # hide the internal log lines for a clean screen
    out = model.predict(rows, {})
final = [o["score"] for o in out]
M, _ = feature_matrix([r["q"] for r in rows], [r["r"] for r in rows])
base = model.w * model.rf.predict(M) + (1 - model.w) * model.ridge.predict(M) + model.shift
cos = {}
if model.emb:
    import io, contextlib
    with contextlib.redirect_stderr(io.StringIO()):
        cos = model._cosines(rows, np.ones(len(rows), bool))

def short(x, n=44): x = " ".join(str(x).split()); return x if len(x) <= n else x[: n - 1] + "..."
def edits(q, r):
    try:
        lst = []
        for e in diff(parse(q), parse(r), delta_only=True):
            if isinstance(e, Insert): lst.append("+ insert  " + short(e.expression.sql()))
            elif isinstance(e, Remove): lst.append("- remove  " + short(e.expression.sql()))
            elif isinstance(e, Update): lst.append("~ update  " + short(e.source.sql(), 22) + "  ->  " + short(e.target.sql(), 22))
            elif isinstance(e, Move): lst.append("> move    " + short(e.source.sql()))
        return lst
    except Exception: return []

if model.emb and cos and all(np.isnan(v).all() for v in cos.values()):
    print("NOTE: embedding encoders not found -> embedding lines show n/a (run create_environment.py --download-encoders)")
bar = "=" * 78
for i, r in enumerate(rows):
    f = features(r["q"], r["r"]); title = f"Pair {r['id']}"
    if "hw_num" in df.columns: title += f"   (HW{df.hw_num[i]} Q{df.question_number[i]})"
    print(f"\n{bar}\n{title}\n{bar}")
    print("q (student):\n" + textwrap.indent(textwrap.fill(" ".join(r["q"].split()), 74), "  "))
    print("r (repaired):\n" + textwrap.indent(textwrap.fill(" ".join(r["r"].split()), 74), "  "))
    print("-" * 78); ed = edits(r["q"], r["r"])
    print(f"AST edits needed to turn q into r: {len(ed)} shown (of {int(f['ast_edits'])} total nodes changed)")
    for line in ed[:6]: print("    " + line)
    print(f"Edit features: insert {int(f['ins'])}, remove {int(f['rem'])}, update {int(f['upd'])}, move {int(f['mov'])} | "
          f"token edit distance (normalized) {f['tok_lev_norm']:.2f} | length ratio q/r {f['len_ratio']:.2f}")
    if cos:
        print("Embedding similarity cos(q, r): " + " | ".join(f"{n} {cos[n][i]:.3f}" if np.isfinite(cos[n][i]) else f"{n} n/a" for n in model.emb["models"]))
    else: print("Embedding similarity: not available here (encoders not found) -> edit features only")
    print(f"Prediction: edit features only {base[i]:5.1f}   |   final model {final[i]:5.1f}"
          + (f"   |   manual grade {df.manual_grade[i]:.0f}" if "manual_grade" in df.columns else ""))
    if a.step and i < len(rows) - 1: input("\n[press Enter for the next pair] ")
