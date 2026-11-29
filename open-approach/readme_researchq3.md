# RQ3: Which design choices of our best approach matter?

*Draft for the research report. All numbers come from `rq3_experiments.py` and are saved in
`rq3_blend_weight.csv`, `rq3_feature_groups.csv` and `rq3_paired_comparisons.csv`. The figures are
`rq3_blend_weight.png` and `rq3_feature_groups.png`.*

---

## 1. Summary

**What RQ3 asks.** Take the best approach from RQ1, change at least two design choices one at a time while
keeping everything else the same, and report the settings, the RMSE of each, and a short analysis.

**What we did.** Our best approach is Approach 6, the Open Approach (held-out leaderboard RMSE 18.547,
compared with 19.16 for TF-IDF, the next best). We tested two design choices:

1. **Blend weight:** how much of the final prediction comes from a random forest versus a Ridge regression.
2. **Feature groups:** which kinds of features (text, AST, clause-change counts) the model is allowed to use.

**Main findings**

- The **random forest does most of the work.** Ridge regression alone is clearly worse (RMSE 17.70 versus
  16.56 for our final blend). Mixing the two helps slightly.
- **AST features carry most of the information.** Using only AST features gives RMSE 16.67, close to the full
  model's 16.56, and clearly better than text features alone (17.33) or clause-change counts alone (18.86).
- **Several of the differences are small.** The final blend beats the random forest alone by only 0.07 RMSE, and
  all features beat AST-only by only about 0.10. With 174 labeled examples we cannot call those clear wins.
- Every setting we tried beats the "predict the average grade" baseline (RMSE 21.46).

---

## 2. Background: what is being varied

**Approach 6 in one paragraph.** For each student, we have the original query `q` and its repaired version `r`. We
measure how different they are using 44 numbers (features), and a trained model converts those numbers into a predicted
partial-credit score between 0 and 100. We never run the queries, and we do not use an LLM in the final model.

**The 44 features come in three groups:**

| Group | Number of features | What it measures |
|---|---|---|
| **Text** | 6 | Character-level and token-level edit (Levenshtein) distance between q and r, the length of each query in tokens, and their length ratio |
| **AST** | 11 | Counts of insertions, removals, updates, moves and unchanged nodes from SQLGlot's AST diff, the size of each query's syntax tree, the number of edits relative to tree size, and a flag for queries that could not be parsed |
| **Clause changes** | 27 | How much q and r differ in the count of each SQL construct: JOIN, WHERE, GROUP BY, HAVING, subqueries, UNION/INTERSECT/EXCEPT, aggregates (COUNT, AVG, SUM, MIN, MAX), LIKE, IN, BETWEEN, and others, plus their total |

**The model.** Two regressors are trained on the features and their predictions are averaged:

`prediction = w x RandomForest + (1 - w) x Ridge`, clipped to the range 0 to 100.

The random forest (300 trees) can learn non-linear patterns, such as "a few edits cost little but many edits cost a lot".
Ridge is a linear model with a regularization penalty. Our submitted setting is `w = 0.7`.

---

## 3. Metrics used

- **RMSE** (root mean squared error): the typical size of the prediction error in grade points, with large errors
  counting extra. **Lower is better.** It is the main leaderboard metric.
- **MAE** (mean absolute error): the average size of the error in grade points. Lower is better.
- **Pearson correlation:** whether students with higher manual grades also get higher predictions. Higher is better.
- **Under / over:** how many of the 174 predictions are below / above the manual grade. Under-prediction is the
  more harmful error, because it can disadvantage a student.
- **Reference baseline:** predicting the training-set average grade (73.1) for everyone gives RMSE 21.46.

---

## 4. Experimental protocol

To make the comparisons fair, in both experiments **only one thing changes at a time** and:

- The data (174 labeled examples), the features' definitions, the random seeds and the model hyperparameters are identical.
- We use **5-fold cross-validation**, stratified by score level (<=50, 50 to 70, 70 to 85, >85), so each fold covers
  the range of grades.
- Each setting is scored in two ways:
  1. on the **shared folds** (`folds.csv`), the same folds the whole team uses for every approach;
  2. on **5 additional random splits**, reported as the mean and standard deviation of RMSE. The standard
     deviation tells us how much RMSE changes from one split to another, so we can judge whether a difference
     between settings is bigger than ordinary noise.
- Nothing is learned from the validation fold: the forest, Ridge and its scaler are refit on the training part of
  every fold.
- Settings were compared using cross-validation, not leaderboard feedback.

---

## 5. Experiment 1: blend weight

**Question.** How much should the final prediction rely on the random forest versus Ridge regression?
**Held fixed:** all 44 features, forest and Ridge settings, folds. **Varied:** the weight `w` on the forest.

| Setting | RMSE (shared folds) | MAE | Pearson | Under / Over | RMSE, mean ± std over 5 splits |
|---|---|---|---|---|---|
| Ridge only (w = 0) | 16.90 | 13.22 | 0.62 | 99 / 75 | 17.70 ± 0.31 |
| w = 0.3 | 16.45 | 12.77 | 0.65 | 98 / 76 | 17.03 ± 0.23 |
| w = 0.5 | 16.29 | 12.61 | 0.66 | 96 / 78 | 16.73 ± 0.19 |
| **w = 0.7 (submitted)** | **16.26** | 12.64 | 0.66 | 101 / 73 | **16.56 ± 0.15** |
| Random forest only (w = 1) | 16.47 | 12.84 | 0.64 | 98 / 76 | 16.63 ± 0.14 |

![Blend weight](rq3_blend_weight.png)

*Figure 1. Cross-validated RMSE for each blend weight (lower is better). Dots are means over 5 random splits and
bars are one standard deviation.*

**How to read it.** Moving down the table, the model relies more on the forest, and RMSE falls until w = 0.7, then
levels off.

**Findings**

- **Ridge alone is clearly the weakest** (17.70). A straight-line model cannot capture how edit size relates to
  grade, whereas the forest can.
- **The forest dominates.** Going from Ridge only to w = 0.5 lowers average RMSE by about 1 point. Past that,
  changes are small.
- **The submitted weight (0.7) is the best on average, but only just.** It beats the forest alone by 0.07, and
  beats w = 0.5 by 0.17 (see Section 7 for how reliable each comparison is).
- **The weight does not change under-prediction much.** The number of under-predictions stays between 96 and 101
  out of 174 for every setting.

---

## 6. Experiment 2: feature groups

**Question.** Which kinds of features does the model need? **Held fixed:** the blend (w = 0.7), model settings and
folds. **Varied:** which feature groups the model sees.

| Setting | Features | RMSE (shared folds) | MAE | Pearson | Under / Over | RMSE, mean ± std over 5 splits |
|---|---|---|---|---|---|---|
| Text only | 6 | 17.15 | 13.38 | 0.61 | 99 / 75 | 17.33 ± 0.24 |
| AST only | 11 | 16.37 | 12.88 | 0.65 | 99 / 75 | 16.67 ± 0.17 |
| Clause changes only | 27 | 18.62 | 14.65 | 0.52 | 104 / 70 | 18.86 ± 0.12 |
| Text + AST | 17 | 16.51 | 12.79 | 0.64 | 98 / 76 | 16.66 ± 0.16 |
| **All features (submitted)** | 44 | **16.26** | 12.64 | 0.66 | 101 / 73 | **16.56 ± 0.15** |

![Feature groups](rq3_feature_groups.png)

*Figure 2. Cross-validated RMSE for each feature set (lower is better). Dots are means over 5 random splits and
bars are one standard deviation.*

*Note on rounding: the CSV files store three decimals, so a few values sit on a rounding boundary. "AST only" and
"text + AST" are both 16.665 in the CSV and appear as 16.67 and 16.66 here because of tiny differences beyond the third
decimal; treat them as equal. In the same way the final blend is 16.565 in the CSV and is shown as 16.56, and the
AST-only standard deviation (0.175 in the CSV) is shown as 0.17.*

**Findings**

- **AST features are the most informative single group.** With only 11 features they reach 16.67, close to the
  full model. The AST diff describes how the query was repaired (what was inserted, removed or changed) in a more
  meaningful way than counting characters or tokens, which gave 17.33.
- **Clause-change counts alone are weak** (18.86, only about 2.6 points better than predicting the average grade).
  They say that a construct such as a JOIN was added or removed, but not how large or how serious the change was.
- **Using all features gives the lowest error (16.56), but the gain is small.** It improves on AST-only and
  text + AST by about 0.10 each (see Section 7).
- **Practical note.** Text features do not depend on the SQL parser. If a query cannot be parsed, the model
  still has them (the AST and clause features are set to zero and a `parse_fail` flag is raised), so it still
  produces a prediction.

---

## 7. Are the small differences real?

Some gaps above are smaller than the standard deviation between splits. To check them fairly, we compared pairs of
settings **on the same 5 splits**, so that easy or hard splits affect both settings equally. A negative difference
means the first setting has the lower RMSE.

| Comparison | Mean RMSE difference | Std of difference | First setting better in |
|---|---|---|---|
| 0.7 blend vs random forest only | -0.068 | 0.093 | 3 of 5 splits |
| 0.7 blend vs 0.5 blend | -0.167 | 0.067 | **5 of 5 splits** |
| All features vs AST only | -0.101 | 0.099 | 4 of 5 splits |
| All features vs text + AST | -0.100 | 0.107 | 3 of 5 splits |

**Interpretation**

- **0.7 versus 0.5:** the 0.7 blend wins on every split, so this small advantage (about 0.17) looks reliable.
- **0.7 versus forest alone:** the blend wins on 3 of 5 splits with a mean gain smaller than the spread (0.07 versus
  0.09). We treat these two as **equivalent in accuracy**.
- **All features versus AST only (or text + AST):** all features win in 3 or 4 of 5 splits, with a mean gain of
  about 0.10 and a spread of the same size. This is **weak evidence** that the extra features help slightly.
- Five splits is a small sample, so we describe these as consistent trends and not as proven effects.

---

## 8. Conclusion for RQ3

1. The best setting we found is the **0.7 random forest + 0.3 Ridge blend with all 44 features**
   (cross-validated RMSE 16.26 on the shared folds, 16.56 averaged over random splits).
2. The **large effects** are clear: Ridge alone is worse than the forest, text features alone are worse than AST
   features, and clause-change counts alone are the weakest. All learned settings beat the average-grade baseline of
   21.46 by between 2.6 and 4.9 points.
3. The **small effects** (blend versus forest alone, all features versus AST only) are about 0.1 RMSE, comparable to
   the noise on 174 examples. We kept the combined model because it was lowest on average and is no more complex to
   run, but we do not claim it is clearly better than the simpler alternatives.
4. Practically, this suggests that **the structure of the SQL edit (the AST) matters more than the text of the
   edit**, and that a non-linear model is needed to turn edit features into a grade.

---

## 9. Additional observation: an LLM-score feature (not used in the final submission)

We also tested adding a score from the LLM `gpt-oss:120b` (via Purdue GenAI Studio, temperature 0, one call per
query pair; the prompt is in `submission/open_llm.py`) as one extra feature of the blend.

| Evidence | Result |
|---|---|
| Cross-validated RMSE on the shared folds, without / with the LLM score | 16.26 / 15.94 |
| Average change over 10 repeated random splits | -0.35 (improved in 10 of 10 splits) |
| Held-out RMSE without the LLM score | 18.547 |
| Held-out RMSE with the LLM score (two runs, same files) | 18.544 and 18.714 |

The cross-validation gain was consistent but did not carry over to the held-out data, and two runs with identical
files differed by 0.17 RMSE, because LLM output varies from call to call even at temperature 0. Our
cross-validation used one fixed set of LLM scores, so it could not reflect this noise. Combined with the extra runtime
(about 4 minutes), the dependence on an external service, and the need to justify an LLM's robustness and
transparency, we left it out. The final model is deterministic and fully explainable.

---

## 10. Limitations

- **Small dataset:** 174 labeled examples, so differences below about 0.15 RMSE are hard to separate from noise.
- **Three different RMSE numbers.** The shared-fold RMSE (16.26) is lower than the average over random splits
  (16.56), so the shared folds happen to be slightly favorable and the average is the more cautious estimate.
  The held-out leaderboard RMSE (about 18.5) is higher still, which is expected because RMSE is dominated by a few
  large errors on a small test set.
- **One-at-a-time comparisons:** we varied one design choice at a time with other settings fixed, and did not search
  over all combinations (for example, forest size or depth).
- **Noisy labels:** near-identical query pairs received very different manual grades, which no feature based on
  the q-to-r edit can explain.

---

## 11. Short version for the report (about 250 words)

> **RQ3: design choices of the Open Approach.** We examined two design choices of Approach 6, our best approach
> in RQ1, holding everything else fixed and using the same 5-fold cross-validation as the other approaches. We also
> report the mean and standard deviation of RMSE over five additional random splits to show how much results vary
> with the split.
>
> *Blend weight.* The model averages a random forest and a Ridge regression. Ridge alone had the highest error
> (mean RMSE 17.70), and increasing the forest's weight lowered it, reaching 16.56 at a weight of 0.7. The blend
> beat the forest alone (16.63) by only 0.07, which is within split-to-split noise, so we consider the two
> equivalent; the 0.7 blend did beat a 0.5 blend on all five splits (by 0.17).
>
> *Feature groups.* AST features alone (RMSE 16.67) came close to the full 44-feature model (16.56) and were
> clearly better than text-edit features alone (17.33) or clause-change counts alone (18.86). Using all features
> improved on AST-only by about 0.10, a weak but fairly consistent gain (4 of 5 splits).
>
> Overall, the structure of the SQL edit captured by the AST matters more than its text, and a non-linear model
> is needed to map edit features to a grade. All settings beat the average-grade baseline (RMSE 21.46). The
> differences among the best settings are about 0.1 RMSE, comparable to the noise from only 174 labeled examples,
> so we avoid claiming a clear winner among them.

(Edit this in your own words, and add Figures 1 and 2 and the two tables.)

---

## 12. Reproduce

```bash
# grader-pinned environment; training_data_Part2.csv and folds.csv in this folder
python rq3_experiments.py
```

It writes the three CSV files and, if matplotlib is installed, the two figures
(`pip install "matplotlib==3.9.2" "numpy==1.26.4"` keeps numpy at the pinned version).
