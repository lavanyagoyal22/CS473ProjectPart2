"""Approach 1 models: AST edit distance -> partial-credit score.

Option A (approach1_option1): unit-cost SQLGlot edit script (library baseline).
Option B (approach1_option2): IDF-weighted edit script; IDF learned from training queries only.
Option C (approach1_option3): learned clause/edit-type deductions ("data-driven rubric").

Prediction uses only the JSON artifact in weights/ and pure Python (no NumPy needed).
Training helpers (fit_*) use NumPy/SciPy and are called only by train_approach1.py.

Fallback (documented): if q or r cannot be parsed by SQLGlot, every option predicts with a
token-level model: score = a + b * log1p(#token edits), where token edits come from a
difflib alignment of SQLGlot tokens (the tokenizer works on syntactically broken SQL).
That model is fit on all training rows. If even that fails, the training mean is used.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

from sql_ast import CLAUSES, KINDS, SQLGLOT_VERSION, analyze_pair

TRANSFORMS = ("log1p", "sqrt", "norm", "log1p_norm", "sqrt_norm")


def clip(score: float) -> float:
    return float(min(100.0, max(0.0, score)))


def transform(x: float, kind: str, size: float = 1.0) -> float:
    size = max(size, 1.0)
    if kind == "raw":
        return x
    if kind == "log1p":
        return math.log1p(x)
    if kind == "sqrt":
        return math.sqrt(x)
    if kind == "norm":           # share of the two trees that changed
        return x / size
    if kind == "log1p_norm":
        return math.log1p(100.0 * x / size)
    if kind == "sqrt_norm":
        return math.sqrt(100.0 * x / size)
    raise ValueError(kind)


# ============================================================ distances (pure Python)
def unit_distance(a) -> float:
    """Option A: every Insert/Remove/Update/Move in SQLGlot's edit script costs 1."""
    return float(len(a.edits))


def idf_distance(a, idf: dict, default_idf: float, granularity: str, move_factor: float) -> float:
    """Option B: each edit costs the IDF of the node label it touches."""
    lab = "type_label" if granularity == "type" else "name_label"
    tlab = "target_type_label" if granularity == "type" else "target_name_label"
    total = 0.0
    for e in a.edits:
        w = idf.get(getattr(e, lab), default_idf)
        if e.kind == "update":
            w = max(w, idf.get(getattr(e, tlab), default_idf))
        elif e.kind == "move":
            w *= move_factor
        total += w
    return total


def idf_mass(a, idf, default_idf, granularity) -> float:
    labels = a.q_labels.get(granularity, []) + a.r_labels.get(granularity, [])
    return sum(idf.get(l, default_idf) for l in labels)


def clause_counts(a, unit: str) -> dict:
    """Option C raw features: edit counts per clause and per edit kind.

    unit='node'          count every edited AST node (as SQLGlot reports them)
    unit='root'          count an inserted/removed subtree once (its root)
    unit='root_logsize'  count a subtree root with weight 1 + log(size)
    """
    feats = Counter()
    for e in a.edits:
        if unit != "node" and not e.is_root:
            continue
        w = 1.0 if unit != "root_logsize" else 1.0 + math.log(e.subtree_size)
        feats["clause:" + e.clause] += w
        feats["kind:" + e.kind] += w
    return feats


C_FEATURES = tuple("clause:" + c for c in CLAUSES) + tuple("kind:" + k for k in KINDS)


# ============================================================ fallback
def fallback_x(a) -> float:
    return math.log1p(sum(a.token_ops.values()))


# ============================================================ model
class Approach1Model:
    """Loads a fitted artifact and predicts scores; also produces explanations."""

    def __init__(self, params: dict):
        self.p = params
        self.option = params["option"]
        if params.get("sqlglot_version") != SQLGLOT_VERSION:
            print(f"[approach1] warning: weights fit with sqlglot {params.get('sqlglot_version')}, "
                  f"running {SQLGLOT_VERSION}", file=sys.stderr)
        self.canon = bool(params["hyper"].get("canon", False))
        self.diagnostics = {"fallback_rows": 0, "rows": 0}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- features
    def feature(self, a) -> float:
        hp = self.p["hyper"]
        if self.option == "A":
            return transform(unit_distance(a), hp["transform"], a.q_size + a.r_size)
        if self.option == "B":
            idf, d = self.p["idf"], self.p["default_idf"]
            dist = idf_distance(a, idf, d, hp["granularity"], hp["move_factor"])
            return transform(dist, hp["transform"], idf_mass(a, idf, d, hp["granularity"]))
        raise ValueError(self.option)

    def score_parsed(self, a) -> float:
        if self.option in ("A", "B"):
            m = self.p["mapping"]
            return m["intercept"] + m["slope"] * self.feature(a)
        # option C: intercept - sum_j w_j * f(count_j)
        hp, m = self.p["hyper"], self.p["mapping"]
        feats = clause_counts(a, hp["unit"])
        s = m["intercept"]
        size = a.q_size + a.r_size
        for name, w in m["weights"].items():
            s -= w * transform(feats.get(name, 0.0), hp["count_transform"], size)
        return s

    def score_analysis(self, a) -> float:
        if a.parsed:
            return clip(self.score_parsed(a))
        fb = self.p["fallback"]
        return clip(fb["intercept"] + fb["slope"] * fallback_x(a))

    # ---- grader interface
    def predict(self, test_rows, questions=None):
        out = []
        for row in test_rows:
            self.diagnostics["rows"] += 1
            try:
                a = analyze_pair(row.get("q", ""), row.get("r", ""), self.canon)
                if not a.parsed:
                    self.diagnostics["fallback_rows"] += 1
                score = self.score_analysis(a)
            except Exception:
                self.diagnostics["fallback_rows"] += 1
                score = clip(self.p["train_mean"])
            if not math.isfinite(score):
                score = clip(self.p["train_mean"])
            out.append({"id": row["id"], "score": float(score)})
        return out

    # ---- explanations (for report / demo)
    def explain(self, q, r) -> dict:
        a = analyze_pair(q, r, self.canon)
        info = {"option": self.option, "parsed": a.parsed, "score": self.score_analysis(a)}
        if not a.parsed:
            info["fallback"] = {"reason": a.error, "token_edits": a.token_ops}
            return info
        info["edits"] = [
            {"kind": e.kind, "clause": e.clause, "node": e.name_label, "sql": e.sql,
             "subtree_root": e.is_root}
            for e in a.edits if e.is_root]
        if self.option == "C":
            hp, m = self.p["hyper"], self.p["mapping"]
            feats = clause_counts(a, hp["unit"])
            info["start"] = m["intercept"]
            info["deductions"] = {
                n: round(w * transform(feats.get(n, 0.0), hp["count_transform"],
                                       a.q_size + a.r_size), 2)
                for n, w in m["weights"].items() if feats.get(n)}
        else:
            info["distance_feature"] = self.feature(a)
        return info


# ============================================================ training helpers
def _ols(x, y):
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) < 1e-12:
        return float(y.mean()), 0.0
    slope, intercept = np.polyfit(x, y, 1)
    return float(intercept), float(slope)


def fit_fallback(analyses, y):
    intercept, slope = _ols([fallback_x(a) for a in analyses], y)
    if slope > 0:  # more edits must never raise the score
        return {"intercept": float(sum(y) / len(y)), "slope": 0.0}
    return {"intercept": intercept, "slope": slope}


def fit_idf(analyses, questions, granularity, doc_unit):
    """IDF over training 'documents' (each query, or each question's pooled queries)."""
    docs = {}
    for i, (a, qid) in enumerate(zip(analyses, questions)):
        if not a.parsed:
            continue
        labs = set(a.q_labels[granularity]) | set(a.r_labels[granularity])
        if doc_unit == "query":
            docs[("q", i)] = set(a.q_labels[granularity])
            docs[("r", i)] = set(a.r_labels[granularity])
        else:
            docs.setdefault(qid, set()).update(labs)
    n = len(docs)
    df = Counter(l for labs in docs.values() for l in labs)
    idf = {l: math.log((n + 1) / (c + 1)) + 1.0 for l, c in df.items()}
    return idf, math.log(n + 1) + 1.0


def fit_option(option, hyper, analyses, y, questions):
    """Fit one option with fixed hyper-parameters; returns the artifact dict."""
    import numpy as np
    y = np.asarray(y, float)
    parsed = [i for i, a in enumerate(analyses) if a.parsed]
    params = {"option": option, "hyper": dict(hyper), "sqlglot_version": SQLGLOT_VERSION,
              "train_mean": float(y.mean()), "n_train": int(len(y)),
              "fallback": fit_fallback(analyses, y)}
    if option == "B":
        params["idf"], params["default_idf"] = fit_idf(analyses, questions,
                                                       hyper["granularity"], hyper["doc_unit"])
    if option in ("A", "B"):
        model = Approach1Model(params | {"mapping": {"intercept": 0, "slope": 0}})
        x = [model.feature(analyses[i]) for i in parsed]
        intercept, slope = _ols(x, y[parsed])
        params["mapping"] = {"intercept": intercept, "slope": slope}
        return params
    # ---- option C: non-negative deductions, ridge-regularised, free intercept
    from scipy.optimize import lsq_linear
    X = np.array([[transform(clause_counts(analyses[i], hyper["unit"]).get(f, 0.0),
                             hyper["count_transform"], analyses[i].q_size + analyses[i].r_size)
                   for f in C_FEATURES] for i in parsed])
    keep = [j for j in range(X.shape[1]) if X[:, j].any()]
    names = [C_FEATURES[j] for j in keep]
    X = X[:, keep]
    yp = y[parsed]
    # score = b - X w  ->  [1, -X] @ [b, w];  ridge penalty on w only
    A = np.hstack([np.ones((len(yp), 1)), -X])
    lam = math.sqrt(hyper["alpha"])
    A_aug = np.vstack([A, np.hstack([np.zeros((len(names), 1)), lam * np.eye(len(names))])])
    y_aug = np.concatenate([yp, np.zeros(len(names))])
    lo = np.r_[0.0, np.zeros(len(names))]
    hi = np.r_[100.0, np.full(len(names), np.inf)]
    sol = lsq_linear(A_aug, y_aug, bounds=(lo, hi), method="bvls")
    params["mapping"] = {"intercept": float(sol.x[0]),
                         "weights": {n: float(w) for n, w in zip(names, sol.x[1:]) if w > 1e-9}}
    return params


def predict_params(params, analyses):
    m = Approach1Model(params)
    return [m.score_analysis(a) for a in analyses]


def hyper_grid(option, canon_values=(False, True)):
    if option == "A":
        grid = [{"transform": t} for t in TRANSFORMS]
    elif option == "B":
        grid = [{"granularity": g, "doc_unit": d, "move_factor": mf, "transform": t}
                for g in ("type", "name") for d in ("query", "question")
                for mf in (0.0, 0.5, 1.0) for t in TRANSFORMS]
    elif option == "C":
        grid = [{"unit": u, "count_transform": ct, "alpha": al}
                for u in ("node", "root", "root_logsize")
                for ct in ("log1p", "sqrt", "log1p_norm", "sqrt_norm")
                for al in (1.0, 10.0, 100.0)]
    else:
        raise ValueError(option)
    return [dict(h, canon=c) for c in canon_values for h in grid]
    raise ValueError(option)
