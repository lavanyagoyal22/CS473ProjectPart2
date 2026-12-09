# Approach 2: Text Edit Distance (Levenshtein)

Predicts a partial-credit grade (0-100) from how many token edits separate the student's query `q` from the repaired query `r`. It is a pure text method: no SQL parsing, no query execution, no instructor solution, so nothing can fail to parse.

| | |
|---|---|
| Cross-validated RMSE / MAE / Pearson | **18.48** / 14.56 / 0.509 (5-fold, shared fold file, n = 174) |
| Under / over-predictions | 100 / 74 |
| Baseline (predict the training mean) | 21.47 RMSE |
| Held-out RMSE (course leaderboard) | **21.24** |
| Prediction time | about 0.25 s on the grader |

## Files

| File | Needed by the grader? | Purpose |
|---|---|---|
| `approach2.py` | yes | Grader entrypoint: `load_model(weights_dir, config, assets)` |
| `text_models.py` | yes | Helper imported by `approach2.py` (cleaning, tokenizing, distance, mapping, `explain`) |
| `weights/approach2.joblib` | yes | Fitted model (a plain dict of numbers, no custom classes) |
| `train_approach2.py` | no | Local cross-validation, configuration search, and weight export |
| `demo_approach2.py` | no | Inference-only demo: loads the saved weights (no training) and scores three example pairs |

`approach2.py`, `text_models.py` and `weights/` must sit together in the submission folder. At prediction time the model needs only `numpy` and `joblib`. If `python-Levenshtein` is installed (it is in the course environment) it is used, otherwise a pure-Python fallback gives identical results.

## How it works

For every pair `(q, r)`:

1. **Clean** both queries: strip comments and the trailing `;`, collapse whitespace, lowercase.
2. **Tokenize** with a regular expression: keywords and identifiers, numbers, quoted strings and identifiers, and operators (`>=`, `<>`, `!=`, `||`) each count as one token. Changing `12000` to another number is one edit, not five.
3. **Distance**: Levenshtein distance between the two token sequences (insertions, deletions and substitutions, each cost 1). Each distinct token is mapped to one symbol so the standard algorithm runs on tokens.
4. **Normalize**: divide by the number of tokens in `q`, so the same edit counts for more in a short query.
5. **Map to a grade** with a linear fit made on training data only:

   `grade = 79.88 - 23.12 x (distance / tokens in q)`, clipped to [0, 100]

   So an unchanged query predicts about 80, and every 10% of the original tokens that must change costs about 2.3 points.

**Worked example** (training pair, instructor grade 80): the student's query ends with `HAVING order_count > 12000` and the repair deletes that clause. That is 4 tokens deleted from a 19-token query, so the normalized distance is 4 / 19 = 0.21 and the prediction is 79.88 - 23.12 x 0.21 = 75.0 (error 5).

## Design choices

`train_approach2.py` cross-validates 76 configurations and picks the one with the lowest RMSE:

- **Unit:** characters or SQL tokens.
- **Case:** keep or lowercase.
- **Normalization:** raw, by max length, by length of `q` plus `r`, by length of `q`, by length of `r`.
- **Mapping:** linear, isotonic, linear in `[d, sqrt(d)]`, and the unfitted reference rule `100 x (1 - d)`.

Selected: **token level, lowercase, normalized by length of `q`, linear mapping.** The unfitted rule `100 x (1 - d)` is much worse (RMSE 25.85), so the fitted line matters.

## Results

All numbers are 5-fold cross-validation on the 174 labeled pairs, with the mapping fit on training folds only.

| Setting | RMSE | MAE | Pearson | Under / Over |
|---|---|---|---|---|
| Baseline: training mean | 21.47 | 16.41 | n/a | 104 / 70 |
| **Approach 2 (shared fold file, used in the report)** | **18.48** | **14.56** | **0.509** | 100 / 74 |
| Approach 2, question-grouped folds (unseen questions) | 18.64 | n/a | n/a | n/a |
| Approach 2, held-out leaderboard | 21.24 | 15.44 | 0.444 | n/a |

If you instead let `train_approach2.py` build its own stratified folds (seed 42, the default), the CV RMSE is 18.60. The fold split changes the result by about 0.1, which is within noise for 174 pairs. Held-out RMSE is higher than cross-validated RMSE for every approach in this project, so read differences below about 0.5 cautiously.

## Reproduce

Use the course environment (`.part2-venv` from `local_environment/create_environment.py`) and run from the folder that holds these files.

```bash
# 1. Retrain and re-run cross-validation. Writes weights/approach2.joblib and the CV outputs.
#    --folds-csv reuses the shared fold file and reproduces the 18.48 above.
python train_approach2.py --csv training_data_Part2.csv --folds-csv open-approach/folds.csv

# 2. Grader-style check of the entrypoint
python local_environment/local_test.py --submission-dir <folder with approach2.py> --csv <your_csv>
```

Training reproduces the committed weights exactly (slope -23.1227, intercept 79.8805). Other outputs of step 1 are `cv_results_approach2.csv` (all 76 configurations), `oof_predictions_approach2.csv`, `approach2_summary.json` and `folds_5fold.csv`. Leave them out of the submission.

**Demo (no training):** run from the folder that holds these files, in the course environment.

```bash
python demo_approach2.py
```

It loads `weights/approach2.joblib` and prints, for three query pairs, the token edit, the edit distance, the normalized distance, and the predicted score. Two pairs come from the training data (predicted 75.0 for instructor grade 80, and 63.7 for grade 70). The third is made up: changing `>` to `>=` is a 1-token edit, so it scores about 78 even though the change matters.

To score pairs from Python:

```python
import approach2
model = approach2.load_model("weights", {}, {})
print(model.predict([{"id": "1", "q": "SELECT a FROM t", "r": "SELECT a FROM t WHERE b > 1"}], {}))
print(model.explain("SELECT a FROM t", "SELECT a FROM t WHERE b > 1"))   # distance and the exact token edits
```

## Explainability and limits

- **Explainable:** `explain(q, r)` returns the distance, the normalized distance, the exact token edits, and the score. A grade can be justified as "N tokens changed out of M".
- **Blind to meaning:** it counts how much text changed, not how much the change matters. A one-token edit such as `>` to `>=` looks cheap but changes which rows match, and a long harmless rewrite looks expensive.
- **Compressed range:** the base grade is about 80, so predictions cluster between roughly 60 and 80. Very low and very high grades are pulled toward the middle.
- **Easy to pad:** adding identical unused code to both queries lowers the length-normalized distance, so the predicted grade rises (in our test, 60 extra always-true conditions raised the mean prediction from 73.1 to 78.4). Comments are stripped, so identical comments have no effect.
- **Small data:** 174 pairs and two databases, with noisy labels.
