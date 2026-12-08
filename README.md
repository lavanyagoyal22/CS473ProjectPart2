[README (1).md](https://github.com/user-attachments/files/36062326/README.1.md)

# SQL Partial Credit Prediction (CS473 Part 2)

**Team Feynmanians:** Lavanya Goyal, Iris Yan, Aayushi Sahgal, Nandini Sachdeva

Given a student's incorrect SQL query `q` and a minimally repaired version `r`, each approach predicts a partial-credit grade from 0 to 100. No approach runs the queries or uses the instructor's solution.

This README explains how to set up the environment, run every approach, retrain it, and build the submission. The dataset and databases are described in [DATA.md](DATA.md).

| Approach | Idea | CV RMSE | Held-out RMSE |
|---|---|---:|---:|
| Baseline | Always predict the training mean (73.1) | 21.47 | — |
| 1A | AST edit distance, unit cost | 19.20 | 20.39 |
| 1B | AST edit distance, IDF-weighted | 19.23 | 20.55 |
| 1C | AST edit distance, learned clause deductions | 18.98 | 20.13 |
| 2 | Token-level Levenshtein distance | 18.48 | 21.24 |
| 3 | TF-IDF similarity plus 6 features, ridge | 17.12 | 19.16 |
| **6** | **0.7 random forest + 0.3 ridge, 46 edit and embedding features** | **15.84** | **18.33** |

CV = 5-fold cross-validation on the 174 labeled pairs. Held-out = the course leaderboard.

---

## Where each approach lives

The approaches were developed on separate branches, and not all of them are merged into `main` yet.

| Approach | Branch | Folder | Grader entrypoint | Weights | Training script |
|---|---|---|---|---|---|
| 1 (A, B, C) | `approach1` | repo root | `approach1_option1.py`, `approach1_option2.py`, `approach1_option3.py` | `weights/approach1_option{1,2,3}.json` | `train_approach1.py` |
| 2 | `approach2` | repo root | `approach2.py` | `weights/approach2.joblib` | `train_approach2.py` |
| 3 | `main` | repo root | `approach3.py` | `weights/approach3_tfidf.json` (see note) | `train_approach3.py` |
| 6 | `main` | `open-approach/` | `submission/approach6.py` | `submission/weights/approach6.joblib` | `train_open.py`, `train_open_emb.py` |

Helper modules that must sit next to the entrypoints: `sql_ast.py` and `approach1_models.py` (Approach 1), `text_models.py` (Approach 2), and `open_features.py` (Approach 6).

To see a branch's files:

```bash
git fetch origin
git checkout approach1        # or approach2, main
```

---

## 1. Set up the environment (once)

Use Python 3.10–3.12 (3.12 recommended). From the repo root, on `main`:

```bash
python3 local_environment/create_environment.py      # Windows: py -3.12 local_environment/create_environment.py
source .part2-venv/bin/activate                       # Windows: .\.part2-venv\Scripts\Activate.ps1
```

This installs the grader's pinned versions, including `sqlglot==26.16.4`, `scikit-learn==1.6.1`, `numpy==1.26.4` and `Levenshtein==0.27.1`. Use this environment for everything below. Saved weights and SQLGlot's diff output can change with other versions.

Approach 6's final model also uses the staff embedding encoders. Download them once (this needs internet and a few GB of disk space):

```bash
python local_environment/create_environment.py --download-encoders
```

This writes `local_assets/assets.json`, which the commands below refer to.

---

## 2. Quick check: run every approach through the grader interface

This copies every approach's entrypoint, helpers and weights from its branch into one folder, `final_submission/`, then runs the course checker on all 174 training rows. Run it from the repo root on `main`, on Mac or Linux (in Git Bash on Windows):

```bash
git fetch origin
mkdir -p final_submission/weights
S=final_submission

# Approach 1 (branch approach1)
for f in approach1_option1.py approach1_option2.py approach1_option3.py approach1_models.py sql_ast.py \
         weights/approach1_option1.json weights/approach1_option2.json weights/approach1_option3.json; do
  git show origin/approach1:$f > $S/$f
done

# Approach 2 (branch approach2)
for f in approach2.py text_models.py weights/approach2.joblib; do
  git show origin/approach2:$f > $S/$f
done

# Approach 3 (main): retrain so the weights file has the name approach3.py loads (see Approach 3 below)
cp approach3.py $S/
python train_approach3.py training_data_Part2.csv $S/weights

# Approach 6 (main)
cp open-approach/submission/approach6.py open-approach/submission/open_features.py $S/
cp open-approach/submission/weights/approach6.joblib $S/weights/

python local_environment/local_test.py --submission-dir final_submission --csv training_data_Part2.csv
```

Expected output: six `OK: 174 predictions` lines (approach1_option1, approach1_option2, approach2, approach3, approach6 and approach1_option3), then `Valid submission: 1`.

Without encoders, Approach 6 prints `[approach6] local encoding failed for minilm ...` and uses its edit-feature fallback. That's expected and still valid. To let it use embeddings instead, add `--assets local_assets/assets.json` to the last command.

The checker only tests the interface. It doesn't compute RMSE. Scores on the training rows are not a fair accuracy estimate, because the models were trained on them. The CV numbers come from the training scripts below.

---

## 3. Approach 1: SQL AST edit distance (Options A, B, C)

Branch `approach1`. Both queries are parsed into SQLGlot ASTs, `sqlglot.diff` (ChangeDistiller) lists the Insert, Remove, Update and Move edits, and the edits are turned into a grade:

- **Option A** counts every edit as 1.
- **Option B** weights each edit by the IDF of the node it touches.
- **Option C** learns a non-negative point deduction for each clause and each kind of edit.

The edit count is normalized by query size, and the result is mapped to 0–100 by linear regression. The 4 pairs that don't parse fall back to a token-level edit count. Details are in `APPROACH1_README.md`.

```bash
git checkout approach1
git show origin/main:training_data_Part2.csv > training_data_Part2.csv   # the CSV is not on this branch

python train_approach1.py --csv training_data_Part2.csv                   # about 35 s
```

This runs nested 5-fold CV on `folds.csv` (Approach 1's own stratified folds, seed 473) and prints RMSE, MAE, Pearson and under/over counts for A, B and C. It writes:

- `results/approach1_cv_results.json`, the metrics
- `results/approach1_oof_predictions.csv`, the out-of-fold predictions
- `weights/approach1_option{1,2,3}.json`, the models refit on all rows

Only `sqlglot` is needed for prediction. Training also uses NumPy and SciPy.

---

## 4. Approach 2: text edit distance

Branch `approach2`. Both queries are cleaned (comments and trailing `;` stripped, whitespace collapsed, lower-cased) and split into SQL tokens. The token-level Levenshtein distance is divided by the number of tokens in `q`, and the result is mapped linearly: `grade ≈ 79.9 − 23.1 × distance`. Cross-validation chose this setting from 76 configurations.

```bash
git checkout approach2
git show origin/main:training_data_Part2.csv > training_data_Part2.csv
git show origin/main:open-approach/folds.csv > folds_shared.csv           # the team's shared folds

python train_approach2.py --csv training_data_Part2.csv --folds-csv folds_shared.csv
```

This prints a CV summary: RMSE 18.48, MAE 14.56 and Pearson 0.51 on the shared folds. It also writes:

- `cv_results_approach2.csv`, every configuration
- `oof_predictions_approach2.csv`
- `approach2_summary.json`
- `weights/approach2.joblib`, the best configuration refit on all rows

Without `--folds-csv`, it builds its own folds (seed 42), and the numbers differ slightly.

---

## 5. Approach 3: TF-IDF vector similarity

Branch `main`, repo root. Queries are tokenized as SQL and turned into TF-IDF vectors, with IDF fit on training queries only. The cosine similarity and six more features (bigram cosine, IDF mass removed and added, keyword change, length difference, log length of `r`) go into a ridge regression with α = 10.

```bash
git checkout main
cp open-approach/folds.csv .        # optional: use the team's shared folds

python train_approach3.py training_data_Part2.csv weights
```

This prints a CV table for every feature set and α, then saves the best model to `weights/approach3_tfidf.json`.

> **Note:** `approach3.py` loads `weights/approach3_tfidf.json`. The older `approach3.json` files in the repo (at the root and in `my_submission/weights/`) are **not** loaded. With only those files present, Approach 3 silently falls back to plain cosine × 100, which is much less accurate. Always run the command above, or copy the `approach3_tfidf.json` it creates, before testing or submitting.

---

## 6. Approach 6: open approach (submitted model)

Branch `main`, folder `open-approach/`. Each pair gets 46 features, all from `q` and `r` only:

- **Text (6):** character and token Levenshtein distances, and query lengths.
- **AST (11):** SQLGlot diff counts, tree sizes, and normalized edits.
- **Clause changes (27):** the change in counts of JOIN, WHERE, GROUP BY, subqueries, aggregates and so on.
- **Embedding similarity (2):** the cosine between the `q` and `r` embeddings from the staff `minilm` and `jina_code` encoders.

The model is `0.7 × random forest + 0.3 × ridge`, clipped to 0–100. If a row has no embedding, a second blend trained on the 44 edit features is used instead.

```bash
cd open-approach
cp ../training_data_Part2.csv .

# Edit-feature model: 5-fold CV (prints RMSE 16.26) and writes folds.csv
python train_open.py cv

# Final model with embeddings (needs the encoders from section 1)
python embed_encode_train.py --assets ../local_assets/assets.json --local-env ../local_environment
python train_open_emb.py               # CV with and without cosines, then saves submission/weights/approach6.joblib
```

`embed_encode_train.py` writes `emb_train_minilm.npz` and `emb_train_jina_code.npz`. `train_open_emb.py` reads those files, `folds.csv` and the training CSV.

> **Note:** `python train_open.py train` saves the **edit-feature-only** model to the same `submission/weights/approach6.joblib` path, overwriting the submitted model. Only run it if that's what you want.

**Research question 3 experiments** (blend weight and feature groups, on the shared folds and 10 random splits):

```bash
python rq3_new_code.py      # writes rq3_new_*.csv and, if matplotlib is installed, rq3_new_*.png
```

The other scripts in `open-approach/` (`analysis.py`, `embed_cv.py`, `llm_*.py`, `rq3_experiments.py`, `train_open_llm.py`) are earlier experiments for the report, including the LLM-score feature we dropped. They aren't needed to reproduce the submitted model.

---

## 7. Building the submission ZIP

The grader expects a flat ZIP containing entrypoints and helpers at the root and every artifact under `weights/`. That's exactly the `final_submission/` folder from section 2:

```
final_submission/
  approach1_option1.py  approach1_option2.py  approach1_option3.py
  approach1_models.py   sql_ast.py
  approach2.py          text_models.py
  approach3.py
  approach6.py          open_features.py
  weights/
    approach1_option1.json  approach1_option2.json  approach1_option3.json
    approach2.joblib  approach3_tfidf.json  approach6.joblib
```

```bash
cd final_submission && zip -r ../submission.zip . -x "*__pycache__*" && cd ..
```

Before zipping, run the checker (section 2) and confirm that it prints `Valid submission: 1`. Don't include training scripts, CSVs, `results/` or `__pycache__/`. The grader loads saved weights and never trains.

---

## Validation rules we followed

- Every approach uses 5-fold cross-validation on the 174 labeled pairs, stratified by grade.
- Approaches 2, 3 and 6 share one fold file (`open-approach/folds.csv`, seed 42). Approach 1 uses its own stratified folds (seed 473) with nested CV, so its numbers are close to the others but not directly comparable.
- IDF tables, vocabularies, scalers and regression weights are fit on training folds only.
- Final weights are refit on all 174 rows after the settings are chosen.
- The leaderboard was used only as a final check, never for tuning.
