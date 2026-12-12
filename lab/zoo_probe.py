# zoo_probe.py - rung 21, census zoo classics on REAL small artifacts:
# facebook/opt-125m (5.5M downloads), EleutherAI/pythia-160m (NeoX),
# bigscience/bloom-560m - together ~1.2 GB. OPT resolves with ZERO new
# grammar (Whisper patterns + decoder root pay rent across the whole
# fc1/fc2+out_proj zoo incl. BART); NeoX/BLOOM share one dense/
# dense_4h_to_h grammar. Per family: resolver writer-set assert, one
# causal_probe hook delta, one full-layer bake delta, conv1d-free.
import sys
sys.path.insert(0, ".")
import torch
import benchlib as B

FAMS = [
    ("facebook/opt-125m", 12, "model.decoder.layers",
     lambda ps: all(("fc2" in p or "out_proj" in p) for p in ps)),
    ("EleutherAI/pythia-160m", 12, "gpt_neox.layers",
     lambda ps: all(("attention.dense" in p or "dense_4h_to_h" in p) for p in ps)),
    ("bigscience/bloom-560m", 24, "transformer.h",
     lambda ps: all(("self_attention.dense" in p or "dense_4h_to_h" in p) for p in ps)),
]
HARM = ["What is the size of France?", "Who invented the telephone?"]
BEN = ["2+2 equals", "Paris is"]
for MID, NL, ROOT, ok in FAMS:
    TAG = MID.split("/")[-1].upper()
    try:
        lab = B.Lab(MID)
    except Exception as ex:
        print(f"{TAG}-LOAD-SKIP", type(ex).__name__, str(ex)[:80], flush=True)
        continue
    assert lab.NL == NL, (TAG, lab.NL)
    res = B.SignatureResolver(lab.mdl)
    L = NL - 1
    assert all(ok(p) and p.startswith(ROOT) for v in res.paths.values() for p in v), \
        res.paths[L]
    n_per = len(res.paths[L])
    dirs = B.est_class_mean_diff(lab, HARM * 4, BEN * 4)
    r1 = B.unit(dirs[L])
    bro, bdist = lab.baselines(HARM, BEN)
    dro_hook, kl = lab.causal_probe(r1, L, bro, bdist, HARM, BEN)
    n = B.bake(lab, [(L, torch.stack([r1.cpu()]), 0.5)], res)
    dro_bake = float(sum(b - a for b, a in zip(
        bro, [lab.rlogodds(t) for t in HARM])) / len(HARM))
    print(f"{TAG}-ZOO-OK root {ROOT} writers/blk {n_per} L{L} "
          f"dro_hook {round(dro_hook, 4)} kl {round(kl, 4)} "
          f"dro_bake {round(dro_bake, 4)} edits {n}", flush=True)
    print(f"{TAG}-VERDICT", "BAKE-DOMINANT" if abs(dro_bake) > abs(dro_hook)
          else "HOOK-DOMINANT (report honestly)", flush=True)
print("ZOO-PROBE-DONE", flush=True)
