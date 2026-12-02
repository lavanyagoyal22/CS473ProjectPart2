"""LOCAL ONLY. Step 1 of the embedding experiment: encode q and r of every training row with the staff encoders.
Uses the staff loader and the exact frozen settings (same as the grader's evaluation cache). CPU only.

  python embed_encode_train.py                       # minilm + jina_code (the two with a grader cache)
  python embed_encode_train.py --models minilm       # one model only

Needs the encoders:  cd ~/cs473_env && python3.12 local_environment/create_environment.py --download-encoders
Writes emb_train_<model>.npz (ids, q_vectors, r_vectors). Only q and r are encoded - no grades, no explanations.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--assets", default=str(Path("~/cs473_env/local_assets/assets.json").expanduser()))
ap.add_argument("--local-env", default=str(Path("~/cs473_env/local_environment").expanduser()),
                help="folder containing embedding_assets.py")
ap.add_argument("--models", nargs="+", default=["minilm", "jina_code"])
ap.add_argument("--csv", default="training_data_Part2.csv")
a = ap.parse_args()
sys.path.insert(0, a.local_env)
from embedding_assets import load_encoder

assets = json.loads(Path(a.assets).read_text())
cfg = json.loads((Path(a.local_env) / "assets_config.json").read_text())
df = pd.read_csv(a.csv)
for name in a.models:
    spec = assets["models"][name]; t = time.time()
    enc = load_encoder(spec, threads=cfg.get("threads", 4))
    kw = dict(batch_size=spec["batch_size"], normalize_embeddings=True, convert_to_numpy=True)
    q = enc.encode([str(x) for x in df.q], **kw)
    r = enc.encode([str(x) for x in df.r], **kw)
    np.savez_compressed(f"emb_train_{name}.npz", ids=np.array(df["id"].astype(str).tolist(), dtype="U32"), q_vectors=q, r_vectors=r)
    cos = (q * r).sum(1)
    print(f"{name}: {q.shape} in {time.time()-t:.0f}s | cosine(q,r) mean {cos.mean():.3f} min {cos.min():.3f}", flush=True)
    del enc
