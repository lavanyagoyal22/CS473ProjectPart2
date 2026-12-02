# RQ3: Which design choices of our best approach matter? (final model)

*Draft for the research report. All numbers come from `rq3_new_code.py` and are saved in
`rq3_new_blend_weight.csv`, `rq3_new_feature_groups.csv` and `rq3_new_paired_comparisons.csv`. The figures are
`rq3_new_blend_weight.png` and `rq3_new_feature_groups.png`. This replaces the earlier draft, which described a
44-feature model without the embedding features.*

---

## 1. Summary

**What RQ3 asks.** Take the best approach from RQ1, change at least two design choices one at a time while keeping
everything else the same, and report the settings, the RMSE of each, and a short analysis.

**What we did.** Our best approach is Approach 6, the Open Approach. We tested two design choices:

1. **Blend weight:** how much of the final prediction comes from a random forest versus a Ridge regression.
2. **Feature groups:** which kinds of features (text, AST, clause changes, embedding similarity) the model may use.

**Main findings**

- **Embedding similarity gave the largest improvement we found.** Adding the cosine similarity between the
  embeddings of the original and repaired query (two numbers) lowered RMSE by 0.51 on average (16.71 to 16.21),
  and it helped on **all 10** of 10 random splits.
- **AST features remain the strongest single group** among the edit features (16.75 alone), and the embedding
  similarity alone is only moderate (19.08). The two kinds of information are complementary: AST plus embeddings
  (16.28) is much better than either one alone.
- **The forest-heavy blend is best.** The submitted 0.7 forest + 0.3 Ridge blend has the lowest error (16.21) and
  beats the forest alone on all 10 splits.
- **Clause-change and text features add little once AST and embedding features are present.** A 13-feature model
  (AST + embeddings, 16.28) is statistically tied with our full 46-feature model (16.21).
- Every setting beats the "predict the average grade" baseline (RMSE 21.46).

---

## 2. Background: what is being varied

**Approach 6 in one paragraph.** For each submission we have the original query `q` and its repaired version `r`. We
compute 46 numbers (features) describing how they differ, and a trained model converts them into a predicted partial
credit score between 0 and 100. We never run the queries, and the final model does not use an LLM.

**The 46 features come in four groups:**

| Group | Features | What it measures |
|---|---|---|
| **Text** | 6 | Character-level and token-level edit (Levenshtein) distance between q and r, the length of each query in tokens, and their length ratio |
| **AST** | 11 | Counts of insertions, removals, updates, moves and unchanged nodes from SQLGlot's syntax-tree diff, the size of each tree, edits relative to tree size, and a flag for queries that could not be parsed |
| **Clause changes** | 27 | How much q and r differ in the count of each SQL construct: JOIN, WHERE, GROUP BY, HAVING, subqueries, UNION/INTERSECT/EXCEPT, aggregates, LIKE, IN, BETWEEN and others, plus their total |
| **Embedding similarity** | 2 | Cosine similarity between the embeddings of q and r from two encoders (explained below) |

**What an embedding similarity is.** An embedding encoder is a pretrained neural network that turns a piece of text
into a list of numbers (a vector) so that texts with similar content get similar vectors. We use two encoders
supplied by the course staff: **MiniLM** (`all-MiniLM-L6-v2`, a general-purpose sentence encoder, 384 numbers per
query) and **Jina Code** (`jina-embeddings-v2-base-code`, trained on source code, 768 numbers per query). The cosine
similarity between the vector for q and the vector for r is close to 1 when the two queries are very similar and
lower when the repair changed more. Across our data the average cosine is 0.95 (MiniLM) and 0.92 (Jina), and each
one is correlated with the manual grade at about +0.45 to +0.48. Unlike the edit features, this similarity can reflect
changes in meaning that a count of edited characters or nodes cannot see.

**The model.** Two regressors are trained on the features and their predictions are averaged:

`prediction = w x RandomForest + (1 - w) x Ridge`, clipped to the range 0 to 100.

The random forest (300 trees) can learn non-linear patterns. Ridge is a linear model with a regularization penalty.
Our submitted setting is `w = 0.7`. If a row has no embedding similarity available at grading time, the model falls
back to the same blend trained without the two embedding features.

---

## 3. Metrics used

- **RMSE** (root mean squared error): the typical size of the prediction error in grade points, with large errors
  counting extra. **Lower is better.** It is the main leaderboard metric.
- **MAE** (mean absolute error): the average size of the error in grade points. Lower is better.
- **Pearson correlation:** whether students with higher manual grades also get higher predictions. Higher is better.
- **Under / over:** how many of the 174 predictions are below / above the manual grade. Under-prediction is the
  more harmful error because it can disadvantage a student.
- **Reference baseline:** predicting the training-set average grade (73.1) for everyone gives RMSE 21.46.

---

## 4. Experimental protocol

To keep the comparisons fair, in both experiments **only one thing changes at a time** and:

- The data (174 labeled examples), the feature definitions, the random seeds and the model hyperparameters are identical.
- We use **5-fold cross-validation**, stratified by score level (<=50, 50 to 70, 70 to 85, >85).
- Each setting is scored two ways:
  1. on the **shared folds** (`folds.csv`), the same folds used for every approach in our team;
  2. on **10 additional random splits**, reported as the mean and standard deviation of RMSE. The standard
     deviation shows how much RMSE changes from one split to another.
- For the close comparisons we also use a **paired comparison**: both settings are run on the same 10 splits and we
  count on how many splits one beats the other. This is fairer than comparing means, because easy or hard splits
  affect both settings equally.
- Nothing is learned from the validation fold: the forest, Ridge, its scaler and the embedding features' models are
  refit on the training part of each fold. The embedding vectors themselves come from fixed pretrained encoders and
  involve no training on our data.
- Settings were compared using cross-validation, not leaderboard feedback.

---

## 5. Experiment 1: blend weight (all 46 features)

**Question.** How much should the prediction rely on the random forest versus Ridge regression?
**Held fixed:** all 46 features, model settings, folds. **Varied:** the weight `w` on the forest.

| Setting | RMSE (shared folds) | MAE | Pearson | Under / Over | RMSE, mean ± std over 10 splits |
|---|---|---|---|---|---|
| Ridge only (w = 0) | 16.35 | 12.86 | 0.65 | 99 / 75 | 16.96 ± 0.22 |
| w = 0.3 | 15.98 | 12.38 | 0.67 | 96 / 78 | 16.47 ± 0.19 |
| w = 0.5 | 15.86 | 12.22 | 0.68 | 93 / 81 | 16.28 ± 0.20 |
| **w = 0.7 (submitted)** | **15.84** | 12.13 | 0.68 | 91 / 83 | **16.21 ± 0.22** |
| Random forest only (w = 1) | 16.10 | 12.32 | 0.66 | 95 / 79 | 16.42 ± 0.27 |

![Blend weight](rq3_new_blend_weight.png)

*Figure 1. Cross-validated RMSE for each blend weight (lower is better). Dots are means over 10 random splits and
bars are one standard deviation.*

**Findings**

- **Ridge alone is the weakest** (16.96), but the gap to the best setting is smaller than before we added
  embeddings: the embedding similarity relates fairly smoothly to the grade, which suits a linear model.
- **The forest-heavy blend is best.** RMSE falls as the forest's weight rises up to 0.7, and w = 0.7 has the lowest
  mean error (16.21) and the lowest shared-fold error (15.84).
- **The blend beats the forest alone.** w = 0.7 is better than the forest alone on all 10 splits (by 0.21 on
  average). The advantage of 0.7 over 0.5 is small (0.07; 9 of 10 splits), so those two are close.
- **Under-prediction is lowest at the submitted weight** (91 of 174 on the shared folds), compared with 95 to 99
  for the other weights.

---

## 6. Experiment 2: feature groups (blend weight 0.7)

**Question.** Which kinds of features does the model need? **Held fixed:** the 0.7 / 0.3 blend, model settings and
folds. **Varied:** which feature groups the model sees.

| Setting | Features | RMSE (shared folds) | MAE | Pearson | Under / Over | RMSE, mean ± std over 10 splits |
|---|---|---|---|---|---|---|
| Text only | 6 | 17.15 | 13.38 | 0.61 | 99 / 75 | 17.40 ± 0.21 |
| AST only | 11 | 16.37 | 12.88 | 0.65 | 99 / 75 | 16.75 ± 0.22 |
| Clause changes only | 27 | 18.62 | 14.65 | 0.52 | 104 / 70 | 19.04 ± 0.34 |
| Embedding similarity only | 2 | 19.02 | 14.58 | 0.46 | 102 / 72 | 19.08 ± 0.16 |
| AST + embeddings | 13 | 15.99 | 12.53 | 0.67 | 98 / 76 | 16.28 ± 0.17 |
| Edit features (text + AST + clause) | 44 | 16.26 | 12.64 | 0.66 | 101 / 73 | 16.71 ± 0.25 |
| **Edit features + embeddings (submitted)** | 46 | **15.84** | 12.13 | 0.68 | 91 / 83 | **16.21 ± 0.22** |

![Feature groups](rq3_new_feature_groups.png)

*Figure 2. Cross-validated RMSE for each feature set (lower is better). Dots are means over 10 random splits and
bars are one standard deviation.*

*Note on rounding: the CSV files keep three decimals, so a few values sit on a rounding boundary (for example the
submitted model's mean is 16.205 in the CSV and appears as 16.21 here, and the edit-features mean is 16.715 and
appears as 16.71).*

**Findings**

- **Adding the two embedding similarities helps a lot relative to their size.** Edit features alone give 16.71;
  with embeddings 16.21. AST alone gives 16.75; AST with embeddings 16.28, an improvement of about 0.47.
- **Embedding similarity is not enough on its own** (19.08, only about 2.4 points better than the average-grade
  baseline). Two numbers cannot say what kind of change was made. Its value comes from combining it with the edit
  features, which describe what changed.
- **AST features are the most informative edit features:** 16.75 alone, versus 17.40 for text-edit features and 19.04
  for clause-change counts.
- **Text and clause features add little once AST and embeddings are present.** AST + embeddings (13 features,
  16.28) and the full model (46 features, 16.21) are tied within noise (see Section 7).
- **The full model has fewer under-predictions** (91 of 174, versus 101 for the model without embeddings),
  which matters because under-predicting a student's grade is the more harmful error.

---

## 7. Are the differences real?

Some gaps are small compared with the split-to-split standard deviation (about 0.2). To check them fairly, we compared
pairs of settings **on the same 10 splits**. A negative difference means the first setting has the lower RMSE.

| Comparison | Mean RMSE difference | Std of difference | First setting better in |
|---|---|---|---|
| Edit + embeddings vs edit features only | **-0.510** | 0.064 | **10 of 10 splits** |
| Edit + embeddings vs AST only | -0.548 | 0.120 | 10 of 10 splits |
| 0.7 blend vs forest only | -0.213 | 0.097 | 10 of 10 splits |
| 0.7 blend vs 0.5 blend | -0.072 | 0.071 | 9 of 10 splits |
| Edit + embeddings vs AST + embeddings | -0.079 | 0.117 | 6 of 10 splits |

**Interpretation**

- **Embeddings help, reliably.** The 0.51 improvement appears on every split and is about eight times larger than
  its own standard deviation (0.064). This is the clearest result of RQ3.
- **The blend beats the forest alone, reliably** (all 10 splits), but by a modest 0.21.
- **0.7 versus 0.5** is a small advantage (0.07) that appears on 9 of 10 splits, so we call the two nearly equal and
  keep 0.7.
- **The full model versus AST + embeddings** is a tie (better on 6 of 10 splits, with a mean gain smaller than the
  spread). We kept the full model because it is slightly lower on average and costs nothing extra to run, but the
  13-feature model is almost as accurate and would be simpler to explain.

---

## 8. Conclusion for RQ3

1. The best setting is the **0.7 random forest + 0.3 Ridge blend on all 46 features** (cross-validated RMSE 15.84 on
   the shared folds and 16.21 averaged over 10 random splits).
2. **Embedding similarity is the most valuable addition we tested.** Two numbers lowered RMSE by 0.51 on average and
   helped on every one of the 10 splits.
3. **The structure of the SQL edit (AST) and a meaning-level similarity (embeddings) are complementary.** Neither
   alone is as good as the two together. Text-distance and clause-count features add little on top of them.
4. **A forest-heavy blend is best,** and mixing in Ridge helps more than it did without the embedding features.
5. All settings beat the average-grade baseline (21.46) by between 2.4 and 5.3 points.

**Held-out confirmation.** On the leaderboard's held-out set, Approach 6 improved from RMSE 18.547 (edit features
only) to **18.331** (edit features + embeddings). The gain on held-out data (0.22) is smaller than in cross-validation
(0.51); this is expected, because the held-out set is small and RMSE is dominated by a few large errors.

---

## 9. Additional observation: an LLM-score feature (not used in the final submission)

Earlier we tested adding a score from the LLM `gpt-oss:120b` (Purdue GenAI Studio, temperature 0, one call per
query pair) as an extra feature.

| Evidence | Result |
|---|---|
| Cross-validated RMSE on the shared folds, without / with the LLM score | 16.26 / 15.94 |
| Average change over 10 repeated random splits | -0.35 (improved in 10 of 10 splits) |
| Held-out RMSE without the LLM score | 18.547 |
| Held-out RMSE with the LLM score (two runs, same files) | 18.544 and 18.714 |

The LLM feature showed a consistent cross-validation gain but no gain on the held-out set, and two runs with identical
files differed by 0.17 RMSE, because LLM output varies from call to call even at temperature 0. In contrast, the
embedding feature is deterministic (a fixed pretrained encoder, no sampling) and its gain carried over to the
held-out set. We therefore kept the embedding feature and dropped the LLM.

---

## 10. Limitations

- **Small dataset:** 174 labeled examples. Differences below about 0.1 RMSE cannot be told apart from noise; the
  paired comparisons in Section 7 show which differences are consistent.
- **Different RMSE numbers.** The shared-fold RMSE (15.84) is lower than the average over random splits (16.21), so
  the shared folds happen to be slightly favorable and the average is the more cautious estimate. The held-out RMSE
  (18.33) is higher still, as expected for an RMSE dominated by a few large errors on a small test set.
- **Explainability:** embedding similarity comes from a neural encoder, so the two embedding features are harder to
  explain than edit counts. A grader can see "the queries differ in meaning-level similarity", but not which
  construct caused it.
- **One-at-a-time comparisons:** we varied one design choice at a time and did not search jointly over all choices
  (for example, forest size or depth, or other encoders such as E5 or BGE).
- **Noisy labels:** near-identical query pairs received very different manual grades, which no feature based on the
  q-to-r change can explain.
- **Encoder dependence:** the model needs the same staff encoders (or their cached vectors) at prediction time. If
  neither is available for a row, that row falls back to the model without embeddings.

---

## 11. Short version for the report (about 250 words)

> **RQ3: design choices of the Open Approach.** We examined two design choices of Approach 6, our best approach in
> RQ1, holding everything else fixed and using the same 5-fold cross-validation as the other approaches. We also
> report the mean and standard deviation of RMSE over ten additional random splits, and paired comparisons on those
> splits.
>
> *Feature groups.* The model uses edit features (text, AST and clause-change counts) and, in its final version, the
> cosine similarity between the embeddings of the original and repaired query from two encoders (MiniLM and Jina
> Code). Adding these two numbers lowered RMSE from 16.71 to 16.21 and helped on all ten splits (mean paired
> difference -0.51). Embedding similarity alone was weak (19.08) and AST features alone were the best edit features
> (16.75), so the two kinds of information are complementary. Text and clause features added little once AST and
> embedding features were present (AST + embeddings 16.28 versus 16.21 for all features, a tie).
>
> *Blend weight.* The model averages a random forest and a Ridge regression. Ridge alone had the highest error
> (16.96), and RMSE fell as the forest's weight rose, reaching 16.21 at a weight of 0.7. The blend beat the forest
> alone (16.42) on all ten splits.
>
> On the held-out leaderboard, adding embeddings improved RMSE from 18.55 to 18.33. Differences among the top
> settings are small (about 0.1 RMSE), so we avoid claiming a clear winner among them.

(Edit this in your own words, and add Figures 1 and 2 and the two tables.)

---

## 12. Reproduce

```bash
# grader-pinned environment; in this folder: training_data_Part2.csv, folds.csv,
# emb_train_minilm.npz and emb_train_jina_code.npz (from embed_encode_train.py)
python rq3_new_code.py
```

It writes the three CSV files and, if matplotlib is installed, the two figures
(`pip install "matplotlib==3.9.2" "numpy==1.26.4"` keeps numpy at the pinned version).
