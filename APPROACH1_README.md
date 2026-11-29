# Approach 1: SQL AST Edit Distance (Options A, B, C)

## Files

| File | Role |
|---|---|
| `approach1_option1.py` | Grader entrypoint, Option A (required): library AST edit distance |
| `approach1_option2.py` | Grader entrypoint, Option B (required): IDF-weighted AST edits |
| `approach1_option3.py` | Grader entrypoint, Option C (optional): learned clause/edit-type deductions |
| `sql_ast.py` | Shared parsing, canonicalization, SQLGlot diff, clause tagging, token fallback |
| `approach1_models.py` | Scoring and explanation at prediction time (pure Python), plus fitting helpers |
| `train_approach1.py` | Offline training and nested 5-fold CV. The grader never runs it |
| `weights/approach1_option{1,2,3}.json` | Fitted artifacts (JSON, no pickles) |
| `folds.csv` | Shared 5-fold assignment. **Reuse it for Approaches 2–6** |
| `results/` | CV metrics (JSON) and out-of-fold predictions (CSV, also usable for Approach 6 stacking) |

Prediction needs only `sqlglot==26.16.4` (the course-pinned version). Training also uses NumPy/SciPy.

Retrain with:

```bash
python train_approach1.py --csv training_data_Part2.csv
```

This takes about 35 s. It reuses `folds.csv` if present.

## Method

**Parsing.** SQLGlot with the SQLite dialect (both course databases are SQLite). Cleanup is minimal: prose before the first `SELECT`/`WITH` is dropped (one training row starts with "Edited Student SQL:"), and only the first statement is used.

**Optional canonicalization (chosen by CV).** Table aliases are replaced by their table names (`A.salary` → `agent.salary`), and identifiers are lower-cased and unquoted (`[order]`, `"order"` and `` `order` `` become equal). No query rewriting is done. Justification: renaming an alias is not a grading error, but without this step it shows up as many Column edits. CV selected canonicalization for A and B in every fold. It lowered the best selection-CV RMSE by about 0.2–0.3 for A and B, and made little difference for C.

**Edit script.** `sqlglot.diff(q, r)` (ChangeDistiller) gives node-level operations. With q the student query and r the repair:

- **Insert**: a node in r that is missing from q, i.e. a *missing* component.
- **Remove**: a node in q that is not in r, i.e. an *extra* component.
- **Update**: a matched node whose label changed (`>` → `>=`, column `a` → `b`).
- **Move**: a matched node in a different position.
- Keep operations are ignored.

SQLGlot reports every node of an inserted or removed subtree separately, so one missing subquery can produce 100+ edits. Each edit is also tagged with its clause (select, distinct, from, join, where, group, having, order, limit, set-op, other), found by walking up to the nearest enclosing `SELECT`. Each edit also records whether it is the root of an inserted or removed subtree.

**Option A (baseline).** Distance = number of Insert + Remove + Update + Move operations (unit cost). The score is `a + b·g(d)`, where `g` is chosen by CV from {log1p, sqrt, d/size, log1p(100·d/size), sqrt(100·d/size)} and size = |q| + |r| nodes. The selected `g` was `log1p(100·d/size)`, a size-normalized share of the tree that changed.

**Option B (IDF).** Each edit costs the IDF of the node label it touches: Update uses the max of the source and target IDF, and Move uses IDF × a move factor. IDF is computed as `log((N+1)/(df+1)) + 1` over training documents only. In CV it is recomputed inside every training fold and never sees held-out or test rows. Labels never seen in training get the maximum IDF. Hyperparameters chosen by CV:

- **Label granularity**: node type (`Column`, `Join`, `GT`), or type plus identifier name (`Column:salary`, `Join:left`, with literal values collapsed to `Literal:str`/`Literal:num`).
- **Document unit**: each query, or each question's pooled queries. Per-question pooling down-weights constructs every question uses and up-weights ones that characterize a few questions.
- **Move factor**: 0, 0.5 or 1.
- **Transform**: the same choices as A.

Selected: type labels, per-question documents, move factor 1, size-normalized transform.

**Option C (learned deductions, a "data-driven rubric").** The features are edit counts per clause and per edit kind, with each count transformed by `f`. The score is `b − Σ w_j·f(count_j)`, with `w_j ≥ 0` (a deduction can never add points). The fit is non-negative least squares with a ridge penalty (`scipy.optimize.lsq_linear`). CV chooses the count unit (every node, subtree roots only, or roots weighted by log size), `f`, and the ridge strength. The final weights are human-readable, for example:

- start at 87.0 points
- a missing component (insert) costs 5.9·√(100·n/size)
- a structural or set-op change costs 6.4·…
- a LIMIT change costs 3.4·…
- most clause weights shrank to 0

`model.explain(q, r)` lists each edit and its point deduction (useful for the explainability section and the demo).

**Parse-failure fallback.** 4 of 174 training pairs do not parse (all are student syntax errors in q: `WHRE`, a missing comma, unbalanced parentheses). For these rows every option uses a token-level model, `a + b·log1p(#token edits)`. Token edits come from a difflib alignment of SQLGlot tokens, because the tokenizer works on broken SQL. That model is fit on all training rows. If even that fails, the option predicts the training mean. Scores are always clipped to [0, 100].

## Validation protocol

5 folds, stratified by question and by score level within each question, so every question appears in each training split. The assignment is saved in `folds.csv` and should be used by every approach. CV is **nested**: hyperparameters for each outer fold are chosen by an inner 5-fold CV on that fold's training rows. The selection-only CV RMSE is optimistic (C: 17.6 vs nested 19.0), so report the nested numbers.

## Results (nested 5-fold CV, n = 174)

| Method | RMSE | MAE | Pearson r | Under | Over |
|---|---:|---:|---:|---:|---:|
| Training-fold mean (reference) | 21.51 | 16.43 | — | 104 | 70 |
| A: SQLGlot diff, unit cost | 19.20 | 15.09 | 0.45 | 98 | 76 |
| B: IDF-weighted diff | 19.23 | 14.96 | 0.45 | 96 | 78 |
| C: learned clause deductions | **18.98** | 15.08 | **0.47** | 95 | 79 |

RMSE by database:

| Method | Instacart (HW1–2) | Spy (HW3–4) |
|---|---:|---:|
| A | 21.51 | 16.83 |
| B | 21.63 | 16.74 |
| C | 20.90 | 17.05 |

**RQ2 notes.**
- The three options are within noise of each other. Paired bootstrap 95% CIs of the RMSE difference vs A are [−0.18, 0.23] for B and [−1.41, 1.02] for C.
- IDF weighting adds little here. The repairs are mostly small, so the *amount* of change relative to query size carries most of the signal; *which* rare label changed adds little. Size normalization was the single biggest design choice.
- All options do much worse on Instacart. Its queries are longer and nested, and several repairs are full rewrites (e.g. rows 148/149: r is a different query, but the grade is 95), which no AST distance can reconcile.
- Underpredictions outnumber overpredictions for every option. This is undesirable per the handout, and could be shifted with an asymmetric loss or an offset if your team prefers.
