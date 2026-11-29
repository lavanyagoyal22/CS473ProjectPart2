#!/usr/bin/env python3
"""Train and evaluate Approach 1 (options A, B, C). Never called by the grader.

    python train_approach1.py --csv training_data_Part2.csv

What it does
  1. Builds (or reuses) shared 5-fold assignments -> folds.csv. Folds are stratified by
     question and score level, so every question and score range appears in each training
     split. Reuse folds.csv for Approaches 2-6 so all methods use the same folds.
  2. Nested cross-validation: for each outer fold, hyper-parameters are chosen by an inner
     5-fold CV on the outer-training rows only, then the model (including IDF tables for B
     and deduction weights for C) is fit on the outer-training rows and scored on the
     held-out fold. No statistic from a held-out fold is ever used to fit or select.
  3. Reports RMSE, MAE, Pearson r and under/over-prediction counts, overall and per DB.
  4. Selects final hyper-parameters by 5-fold CV on all training data, fits on all data and
     writes weights/approach1_option{1,2,3}.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from approach1_models import fit_option, hyper_grid, predict_params  # noqa: E402
from sql_ast import analyze_pair  # noqa: E402

OPTIONS = {"A": "approach1_option1", "B": "approach1_option2", "C": "approach1_option3"}
NAMES = {"A": "A: SQLGlot diff, unit cost", "B": "B: IDF-weighted diff",
         "C": "C: learned clause deductions"}


def load_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["id"] = str(r["id"]).strip()
        r["question"] = f"{r['hw_num'].strip()}:{r['question_number'].strip()}"
        r["y"] = float(r["manual_grade"])
    return rows


def make_folds(rows, k=5, seed=473):
    """Stratify by question, then by score: within each question sort by grade and deal
    rows round-robin, starting each question at a rotating fold so fold sizes balance."""
    rng = random.Random(seed)
    by_q = {}
    for r in rows:
        by_q.setdefault(r["question"], []).append(r)
    folds, start = {}, 0
    qs = sorted(by_q)
    rng.shuffle(qs)
    for q in qs:
        items = sorted(by_q[q], key=lambda r: (r["y"], rng.random()))
        for j, r in enumerate(items):
            folds[r["id"]] = (start + j) % k
        start = (start + len(items)) % k
    return folds


def inner_folds(idx, rows, k=5, seed=7):
    sub = [rows[i] for i in idx]
    f = make_folds(sub, k, seed)
    return [f[rows[i]["id"]] for i in idx]


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    pear = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-9 else float("nan")
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))), "pearson": pear,
            "under": int(np.sum(err < 0)), "over": int(np.sum(err > 0)),
            "mean_signed_error": float(err.mean())}


def cv_rmse(option, hyper, idx, AN, y, Q, fold_of):
    A = AN[hyper["canon"]]
    preds = np.zeros(len(idx))
    for f in sorted(set(fold_of)):
        tr = [i for i, fo in zip(idx, fold_of) if fo != f]
        te = [j for j, fo in enumerate(fold_of) if fo == f]
        params = fit_option(option, hyper, [A[i] for i in tr], y[tr], [Q[i] for i in tr])
        preds[te] = predict_params(params, [A[idx[j]] for j in te])
    return float(np.sqrt(np.mean((preds - y[idx]) ** 2)))


def select_hyper(option, idx, AN, y, Q, rows):
    fold_of = inner_folds(idx, rows)
    scored = [(cv_rmse(option, h, idx, AN, y, Q, fold_of), h) for h in hyper_grid(option)]
    scored.sort(key=lambda t: t[0])
    return scored[0][1], scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--folds", default=str(HERE / "folds.csv"))
    ap.add_argument("--weights-dir", default=str(HERE / "weights"))
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    ap.add_argument("--options", default="ABC")
    args = ap.parse_args()

    rows = load_rows(args.csv)
    y = np.array([r["y"] for r in rows])
    Q = [r["question"] for r in rows]
    t0 = time.time()
    # analyses for both canonicalization settings (hyper["canon"] selects one)
    AN = {c: [analyze_pair(r["q"], r["r"], canon=c) for r in rows] for c in (False, True)}
    A = AN[False]
    print(f"Parsed {sum(a.parsed for a in A)}/{len(A)} pairs in {time.time() - t0:.1f}s; "
          f"fallback rows: {[r['id'] for r, a in zip(rows, A) if not a.parsed]}")

    fpath = Path(args.folds)
    if fpath.exists():
        with fpath.open() as f:
            folds = {d["id"]: int(d["fold"]) for d in csv.DictReader(f)}
        if set(folds) != {r["id"] for r in rows}:
            sys.exit("folds.csv does not match the CSV ids; delete it to regenerate.")
        print("Reusing", fpath)
    else:
        folds = make_folds(rows)
        with fpath.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "question", "fold"])
            for r in rows:
                w.writerow([r["id"], r["question"], folds[r["id"]]])
        print("Wrote", fpath)
    fold = np.array([folds[r["id"]] for r in rows])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.weights_dir).mkdir(parents=True, exist_ok=True)
    results = {"baseline_train_mean": None, "options": {}}

    # Constant baseline (training-fold mean) for reference
    base = np.zeros(len(rows))
    for f in range(5):
        base[fold == f] = y[fold != f].mean()
    results["baseline_train_mean"] = metrics(y, base)

    oof_all = {}
    for opt in args.options:
        t0 = time.time()
        oof = np.zeros(len(rows))
        chosen = []
        for f in range(5):
            tr = [i for i in range(len(rows)) if fold[i] != f]
            te = [i for i in range(len(rows)) if fold[i] == f]
            hyper, _ = select_hyper(opt, tr, AN, y, Q, rows)
            Ah = AN[hyper["canon"]]
            params = fit_option(opt, hyper, [Ah[i] for i in tr], y[tr], [Q[i] for i in tr])
            oof[te] = predict_params(params, [Ah[i] for i in te])
            chosen.append(hyper)
        oof_all[opt] = oof
        res = {"overall": metrics(y, oof), "per_fold_hyper": chosen, "per_db": {},
               "parsed_only": metrics(y[[a.parsed for a in A]], oof[[a.parsed for a in A]])}
        for db in sorted({r["db_instance_path"] for r in rows}):
            m = np.array([r["db_instance_path"] == db for r in rows])
            res["per_db"][db] = metrics(y[m], oof[m])
        for hw in sorted({r["hw_num"] for r in rows}):
            m = np.array([r["hw_num"] == hw for r in rows])
            res.setdefault("per_hw", {})["hw" + hw] = metrics(y[m], oof[m])

        # final model: choose hyper-parameters by CV on all rows, then fit on all rows
        all_idx = list(range(len(rows)))
        final_hyper, table = select_hyper(opt, all_idx, AN, y, Q, rows)
        params = fit_option(opt, final_hyper, AN[final_hyper["canon"]], y, Q)
        params["cv"] = {"outer_nested": res["overall"], "selection_cv_rmse": table[0][0]}
        wpath = Path(args.weights_dir) / f"{OPTIONS[opt]}.json"
        wpath.write_text(json.dumps(params, indent=1, sort_keys=True), encoding="utf-8")
        res["final_hyper"] = final_hyper
        res["hyper_table_top10"] = [{"cv_rmse": s, **h} for s, h in table[:10]]
        res["hyper_table_all"] = [{"cv_rmse": s, **h} for s, h in table]
        results["options"][opt] = res
        o = res["overall"]
        print(f"{NAMES[opt]:32s} RMSE {o['rmse']:6.2f}  MAE {o['mae']:6.2f}  r {o['pearson']:.3f}  "
              f"under {o['under']} over {o['over']}  ({time.time() - t0:.0f}s)  final={final_hyper}")

    b = results["baseline_train_mean"]
    print(f"{'Baseline: training-fold mean':32s} RMSE {b['rmse']:6.2f}  MAE {b['mae']:6.2f}")

    (out_dir / "approach1_cv_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    with (out_dir / "approach1_oof_predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "db", "fold", "manual_grade", "parsed"] +
                   [OPTIONS[o] for o in oof_all])
        for i, r in enumerate(rows):
            w.writerow([r["id"], r["question"], r["db_instance_path"], fold[i], r["y"],
                        int(A[i].parsed)] + [round(float(oof_all[o][i]), 3) for o in oof_all])
    print("Wrote", out_dir / "approach1_cv_results.json", "and approach1_oof_predictions.csv")


if __name__ == "__main__":
    main()
