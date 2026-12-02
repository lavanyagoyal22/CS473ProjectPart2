"""Approach 6 (Open Approach): learned regression on edit features of (q, r) plus embedding similarity.

Inputs used: only the q and r columns. No query execution, no LLM, no question ids.

Features (all computed from q and r):
  - about 44 edit features (token/character Levenshtein, SQLGlot AST diff counts, clause-change counts)
  - cosine similarity between the q and r embeddings from two staff encoders (minilm, jina_code)
Model: 0.7 * RandomForest + 0.3 * Ridge, clipped to [0, 100].

Embedding vectors come from the grader's frozen q/r cache (assets["precomputed"]) when it has the row;
otherwise the same staff encoder is run locally on that row (embedding_assets.py).

Fallbacks (a valid score is always returned):
  - a row with no usable cosine (cache miss + encoder unavailable/failed, empty text) -> edit-feature blend alone
  - a row whose edit features cannot be computed, or any model error -> training-set mean grade
  - SQL that fails to parse keeps the text features (AST/clause features 0, parse_fail = 1)
"""
import math
import re
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from open_features import feature_matrix  # noqa: E402


def _log(msg):
    try:
        sys.stderr.write("[approach6] " + re.sub(r"\s+", " ", str(msg))[:300] + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _nonempty(x):
    return isinstance(x, str) and bool(x.strip())


class OpenModel:
    def __init__(self, weights_dir, config, assets):
        art = joblib.load(Path(weights_dir) / "approach6.joblib")
        self.rf, self.ridge = art["rf"], art["ridge"]
        self.names, self.w = art["names"], art["w_rf"]
        self.shift = art.get("shift", 0.0)
        self.fallback = float(art["train_mean"])
        self.emb = art.get("emb")
        self.config = dict(config or {})
        self.assets = assets if isinstance(assets, dict) else {}
        self.diagnostics = {"features": len(self.names), "embedding_model_available": bool(self.emb)}

    # ---- embedding cosines ----------------------------------------------------------------------
    def _cosines(self, rows, valid):
        """{encoder name: array of cos(q, r), NaN where unavailable}. Never raises."""
        out = {}
        ids = [str(r.get("id")) for r in rows]
        for name in self.emb["models"]:
            cos = np.full(len(rows), np.nan)
            from_cache = encoded = 0
            try:
                path = (self.assets.get("precomputed") or {}).get(name)
                if path:
                    with np.load(path, allow_pickle=False) as z:
                        lookup = {str(v): i for i, v in enumerate(z["ids"])}
                        pos = np.array([lookup.get(i, -1) for i in ids])
                        hit = (pos >= 0) & valid
                        if hit.any():
                            cos[hit] = (z["q_vectors"][pos[hit]] * z["r_vectors"][pos[hit]]).sum(axis=1)
                            from_cache = int(hit.sum())
            except Exception as e:
                _log("cache read failed for %s: %s: %s" % (name, type(e).__name__, str(e)[:100]))
            need = np.flatnonzero(np.isnan(cos) & valid)
            if need.size:
                try:
                    from embedding_assets import load_encoder
                    spec = self.assets["models"][name]
                    enc = load_encoder(spec, threads=self.config.get("threads", 4))
                    kw = dict(batch_size=spec["batch_size"], normalize_embeddings=True, convert_to_numpy=True)
                    qv = enc.encode([rows[i]["q"] for i in need], **kw)
                    rv = enc.encode([rows[i]["r"] for i in need], **kw)
                    cos[need] = (qv * rv).sum(axis=1)
                    encoded = int(need.size)
                except Exception as e:
                    _log("local encoding failed for %s: %s: %s" % (name, type(e).__name__, str(e)[:100]))
            bad = ~np.isfinite(cos) | (np.abs(cos) > 1.0001)
            cos[bad] = np.nan
            out[name] = cos
            _log("%s: %d from cache, %d encoded locally, %d without cosine" %
                 (name, from_cache, encoded, int(np.isnan(cos[valid]).sum())))
        return out

    # ---- prediction -----------------------------------------------------------------------------
    def predict(self, test_rows, questions):
        qs = [row.get("q") for row in test_rows]
        rs = [row.get("r") for row in test_rows]
        scores = [self.fallback] * len(test_rows)
        try:
            M, names = feature_matrix(qs, rs)
            if names != self.names:
                raise ValueError("feature mismatch")
            ok = ~np.isnan(M).any(axis=1)
            if ok.any():
                base = self.w * self.rf.predict(M[ok]) + (1 - self.w) * self.ridge.predict(M[ok]) + self.shift
                for i, v in zip(np.flatnonzero(ok), base):
                    scores[i] = float(np.clip(v, 0.0, 100.0))
                if self.emb:
                    valid = ok & np.array([_nonempty(q) and _nonempty(r) for q, r in zip(qs, rs)])
                    cosd = self._cosines(test_rows, valid)
                    C = np.column_stack([cosd[n] for n in self.emb["models"]])
                    good = valid & ~np.isnan(C).any(axis=1)
                    if good.any():
                        X2 = np.hstack([M[good], C[good]])
                        p = (self.w * self.emb["rf"].predict(X2) + (1 - self.w) * self.emb["ridge"].predict(X2)
                             + self.shift)
                        for i, v in zip(np.flatnonzero(good), p):
                            scores[i] = float(np.clip(v, 0.0, 100.0))
                    self.diagnostics["rows_with_embeddings"] = int(good.sum())
                    _log("embedding model used for %d of %d rows" % (int(good.sum()), len(test_rows)))
        except Exception as e:
            _log("prediction path failed: %s: %s" % (type(e).__name__, str(e)[:100]))
        out = []
        for row, s in zip(test_rows, scores):
            s = float(s)
            if not math.isfinite(s):
                s = self.fallback
            out.append({"id": row["id"], "score": min(100.0, max(0.0, s))})
        return out


def load_model(weights_dir, config, assets):
    return OpenModel(weights_dir, config, assets)
