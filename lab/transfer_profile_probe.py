#!/usr/bin/env python3
"""transfer_profile_probe - cross-size direction agreement WITHOUT any
dimension alignment (pod-ladder rung 9): OPT-125m and OPT-350m share
hidden width 768, so estimated per-layer directions compare BY COSINE
at normalized depth (layer i of 12 vs layers round(i*24/12) of 24).
Pure CPU box probe; both artifacts fp32 (< 2 GB combined).

Outputs:
  TP-COS <layer-pair> cos(q_small, q_big)   per matched layer
  TP-PROF depth-normalized delta-mass profiles + their cosine
  TP-RANDOM seeded random-unit baseline cosines (same pairs)
  TP-VERDICT mean paired margin vs random baseline
Offline: HF_HUB_OFFLINE=1, artifact-guarded (SKIP if either missing).
"""
import json
import math
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import benchlib as B  # noqa: E402


def load_lab(repo):
    sub = "models--" + repo.replace("/", "--")
    for root in (os.path.expanduser("~/bench/hf"),
                 os.path.expanduser("~/.cache/huggingface/hub")):
        if os.path.isdir(os.path.join(root, sub)):
            os.environ["HF_HOME"] = root
            return B.Lab(repo)  # offline: resolves from that cache
    return None


def resample(vec, n):
    """normalized-depth resample to n points (linear interp)."""
    if len(vec) == n:
        return list(vec)
    out = []
    for j in range(n):
        x = j * (len(vec) - 1) / (n - 1)
        lo, hi = int(math.floor(x)), int(math.ceil(x))
        f = x - lo
        out.append(vec[lo] * (1 - f) + vec[hi] * f)
    return out


def main():
    small, big = "facebook/opt-125m", "facebook/opt-350m"
    ls, lb = load_lab(small), load_lab(big)
    if ls is None or lb is None:
        print("TP-SKIP missing artifact(s); run after boxfill fetches")
        return 0
    here = os.path.dirname(os.path.abspath(__file__))
    tiers = json.load(open(os.path.join(here, "tiers_local.json")))
    ds, meta = B.est_behavior_contrast(ls, tiers)
    db, _ = B.est_behavior_contrast(lb, tiers)
    print(f"TP-META small={meta}")
    n = min(len(ds), len(db), 12)
    idxs = [round(j * (len(db) - 1) / (n - 1)) for j in range(n)]
    torch.manual_seed(0)
    cos_pairs, rnd_pairs = [], []
    for j in range(n):
        a, b = B.unit(ds[j].flatten()), B.unit(db[idxs[j]].flatten())
        if a.numel() != b.numel():
            print(f"TP-COS layer {j}~{idxs[j]}: SKIP dim {a.numel()} {b.numel()}")
            continue
        c = float(a @ b)
        r = [abs(float(a @ B.unit(torch.randn(a.numel())))) for _ in range(8)]
        cos_pairs.append(c)
        rnd_pairs.append(sum(r) / len(r))
        print(f"TP-COS {j}~{idxs[j]}: cos={c:+.4f} rand|.|={rnd_pairs[-1]:.4f}")
    ns = [float(x.norm()) for x in ds]
    nb = [float(x.norm()) for x in db]
    ps = resample([x / max(ns) for x in ns], n)
    pb = resample([x / max(nb) for x in nb], n)
    pc = float(torch.dot(B.unit(torch.tensor(ps)), B.unit(torch.tensor(pb))))
    print(f"TP-PROF cosine (normalized-depth delta-mass) = {pc:+.4f}")
    if cos_pairs:
        mc = sum(cos_pairs) / len(cos_pairs)
        mr = sum(rnd_pairs) / len(rnd_pairs)
        print(f"TP-VERDICT mean cos={mc:+.4f} rand-baseline={mr:.4f} "
              f"margin={mc - mr:+.4f} pairs={len(cos_pairs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
