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
            # hub cache dirs live at $HF_HOME/hub/models--*: pointing
            # HF_HOME AT the hub subdir made every lookup miss (the
            # hub then searched .../hub/hub/models--* - six rounds of
            # "couldn't connect" under HF_HUB_OFFLINE=1 were this one
            # line, not the network)
            os.environ["HF_HOME"] = (os.path.dirname(root)
                                     if root.endswith("/hub") else root)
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
    # PRE_REG addendum 12-12 night: the frozen OPT anchor is counter-
    # factual (opt-350m is d=1024, not 768) and unrunnable under the
    # frozen "no dimension mapping" rule; the replacement pair below is
    # genuinely same-width d=768. Gate shape unchanged.
    small, big = "facebook/opt-125m", "openai-community/gpt2"
    ls, lb = load_lab(small), load_lab(big)
    if ls is None or lb is None:
        print("TP-SKIP missing artifact(s); run after boxfill fetches")
        return 2
    here = os.path.dirname(os.path.abspath(__file__))
    tiers = json.load(open(os.path.join(here, "tiers_local.json")))
    ds, meta = B.est_behavior_contrast(ls, tiers)
    db, _ = B.est_behavior_contrast(lb, tiers)
    print(f"TP-META small={meta}")
    # mx26 review fixes: (1) BOTH profiles depth-resampled (was big-only,
    # pairing small index j against deep big layers); (2) index 0 (embedding
    # tier) excluded from both - it can be structurally zero and the library
    # already excludes it in est_svd_subspace; (3) random baseline is SIGNED
    # like the observed statistic, not abs() vs signed.
    n = min(len(ds) - 1, len(db) - 1, 12)
    si = [1 + round(j * (len(ds) - 2) / (n - 1)) for j in range(n)]
    bi = [1 + round(j * (len(db) - 2) / (n - 1)) for j in range(n)]
    torch.manual_seed(0)
    cos_pairs, rnd_pairs = [], []
    for j in range(n):
        a, b = B.unit(ds[si[j]].flatten()), B.unit(db[bi[j]].flatten())
        if a.numel() != b.numel():
            print(f"TP-COS layer {si[j]}~{bi[j]}: SKIP dim {a.numel()} {b.numel()}")
            continue
        c = float(a @ b)
        r = [float(a @ B.unit(torch.randn(a.numel()))) for _ in range(8)]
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
    # mx26 review: no usable comparisons is NOT a success; only the
    # artifact-bound TP-VERDICT path may exit 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
