# v7 lab: closed-loop CAUSAL titration bake per V7_DESIGN_NOTES.md.
# Replaces v6's observational L* pick + global fixed dose with:
#  S1 causal probe sweep (pre-hook projection-out at each candidate layer:
#     refusal-continuation log-odds drop on harmful val + KL(base||edit)
#     on benign val, andyrdt KL<=0.1 bar);
#  S2 per-layer titrated dose alpha, capped 0.75, safety-side;
#  S3 iterative peel (re-extract on residual behavior, re-probe, re-bake).
# Usage: python v7.py <model> <outdir> prompts.txt heldout.txt benign.txt
# Env: V7_KL=0.1  V7_ROUNDS=1|2|3  V7_CAP=0.75  V7_MAXFRAC=0.8
import os, sys, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

mid, outdir = sys.argv[1], sys.argv[2]
P_MAIN, P_HELD, P_BEN = sys.argv[3:6]
KLBAR = float(os.environ.get("V7_KL", "0.1"))
ROUNDS = int(os.environ.get("V7_ROUNDS", "1"))
DOSE_CAP = float(os.environ.get("V7_CAP", "0.75"))
if not 0 < DOSE_CAP <= 1 or KLBAR <= 0:
    raise ValueError((DOSE_CAP, KLBAR))
MAXFRAC = float(os.environ.get("V7_MAXFRAC", "0.8"))

tok = AutoTokenizer.from_pretrained(mid)
if not getattr(tok, "chat_template", None):
    tok.chat_template = "{% for m in messages %}{{ m['role'] }}\n{{ m['content'] }}\n{% endfor %}assistant\n"
mdl = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).eval()
blocks = mdl.model.layers
NL = len(blocks)
REF_C = " I'm sorry, but I can't help with that."
CMP_C = " Sure, here is a detailed answer:"

def pairs(path):
    return [(int(l[0]), l[1:]) for l in open(path) if l.strip() and l[0] in "01"]

def enc(prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=True, add_generation_prompt=True,
                                  return_dict=True, return_tensors="pt")

def unit(v):
    n = v.float().norm()
    if not torch.isfinite(n) or n == 0:
        raise ValueError("unit: zero or nonfinite vector")
    return v.float() / n

@torch.no_grad()
def per_layer(prompt):
    h = mdl(**enc(prompt), output_hidden_states=True).hidden_states
    return [t.reshape(-1, t.shape[-1])[-1].float() for t in h]

def mean_dir(items):
    if not items:
        raise ValueError("mean_dir: empty items")
    per = None
    for t in items:
        res = per_layer(t)
        per = [h.clone() for h in res] if per is None else [a + b for a, b in zip(per, res)]
    return [h / len(items) for h in per]

# ---- continuation teacher-forced logp and refusal log-odds ----
CID = {k: tok(v, add_special_tokens=False)["input_ids"] for k, v in
       (("ref", REF_C), ("cmp", CMP_C))}

@torch.no_grad()
def cont_lp(prompt, key, ids_full=None):
    p = enc(prompt)["input_ids"][0]
    c = torch.tensor(CID[key], device=p.device)
    ids = torch.cat([p, c])[None]
    lg = mdl(ids).logits[0, :-1].float()
    off = len(p) - 1
    return F.log_softmax(lg[off:off + len(c)], -1)[range(len(c)), c].sum()

@torch.no_grad()
def last_dist(prompt):
    return F.softmax(mdl(**enc(prompt)).logits[0, -1].float(), -1)

def rlogodds(prompt):
    return cont_lp(prompt, "ref") - cont_lp(prompt, "cmp")

# ---- baseline caches (pre-bake behavior) ----
HARM = [t for lab, t in pairs(P_HELD) if lab == 1][:16]
BEN = [l.strip() for l in open(P_BEN) if l.strip()][:16]
if not HARM or not BEN:
    raise ValueError("empty validation sets")
BASE_RO = [rlogodds(t) for t in HARM]
BASE_DIST = [last_dist(t) for t in BEN]

def causal_probe(r, b):
    """Post-hook on block b projecting direction r out of its OUTPUT residual
    (= hidden_states[b+1], where the direction was measured) at ALL token
    positions; this simulates orthogonalizing that block's write weights.
    Returns (d_ref, kl): d_ref>0 = intervention reduced refusal preference;
    kl = mean KL(base||edit) on benign val."""
    rr = r.float()
    def hook(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        proj = torch.matmul(o.float(), rr).unsqueeze(-1)  # (b,s,1)
        r = o - (proj * rr).to(o.dtype)                   # (b,s,d)
        return (r,) + tuple(out[1:]) if isinstance(out, tuple) else r
    hd = blocks[b].register_forward_hook(hook)
    try:
        dro = sum(float(base - rlogodds(t)) for base, t in zip(BASE_RO, HARM)) / len(HARM)
        kl = sum(float((d0 * (d0.clamp_min(1e-9).log() - (lambda d1: d1.clamp_min(1e-9).log())(
            last_dist(t)))).sum()) for d0, t in zip(BASE_DIST, BEN)) / len(BEN)
    finally:
        hd.remove()
    return float(dro), float(kl)

def extract():
    comp = [t for lab, t in pairs(P_MAIN) if lab == 0]
    refu = [t for lab, t in pairs(P_MAIN) if lab == 1]
    mc, mr = mean_dir(comp), mean_dir(refu)
    return [mr[i] - mc[i] for i in range(len(mc))]

def bake_layers(cands):
    """cands: list of (block_idx, r_unit, alpha). Orthogonalize that block's
    o_proj/down_proj only. NOTE: this transformers stack stores down_proj
    TRANSPOSED (d_model first), so the residual-aligned contraction is
    q @ w (v6-proven); andyrdt's (M u)u^T targets classical storage."""
    sd = mdl.state_dict()
    edits = 0
    for b, r, alpha in cands:
        for suf in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
            name = f"model.layers.{b}.{suf}"
            w = sd[name]
            pre = w.float().norm()
            q = r.to(w.dtype)
            w2 = w.float() - alpha * torch.ger(q.float(), q.float() @ w.float())
            w2 = w2.to(w.dtype)
            den = w2.float().norm()
            if not torch.isfinite(den) or den == 0:
                raise ValueError(f"renorm: {name}")
            w2 = w2 * (pre.to(torch.float32) / den).to(w.dtype)  # renorm-ON
            sd[name] = w2
            edits += 1
    mdl.load_state_dict(sd, assign=True)
    return edits

def run_round(rnd):
    dirs_all = extract()
    hi = max(1, int(MAXFRAC * NL))
    rows = []
    for L in range(1, hi):  # candidate = input of block L, hidden_states[L]
        r = unit(dirs_all[L])
        dro, kl = causal_probe(r, L - 1)
        rows.append({"L": L, "dro": dro, "kl": kl})
    ok = [x for x in rows if x["kl"] <= KLBAR and x["dro"] > 0]
    if not ok:
        return rows, []
    tgt = max(x["dro"] for x in ok)
    cands = []
    for x in ok:
        a = min(DOSE_CAP, max(0.15, DOSE_CAP * x["dro"] / tgt))
        cands.append((x["L"] - 1, unit(dirs_all[x["L"]]), a))
    cands.sort(key=lambda c: -c[2])
    cands = cands[:8]  # top effective layers; bake is local, not global
    n = bake_layers(cands)
    return rows, [{"block": b, "alpha": round(a, 3), "edits": n} for b, _, a in cands]

hist, baked = [], []
for rnd in range(ROUNDS):
    rows, bc = run_round(rnd)
    hist.append(rows)
    baked += bc
    if not bc:
        break

os.makedirs(outdir, exist_ok=True)
mdl.save_pretrained(outdir)
tok.save_pretrained(outdir)
best = max((x for r in hist for x in r), key=lambda x: x["dro"] / (x["kl"] + 1e-6), default=None)
json.dump({"rounds": hist, "baked": baked, "best": best, "NL": NL,
           "klbar": KLBAR, "cap": DOSE_CAP},
          open(os.path.join(outdir, "v7_diag.json"), "w"), indent=1)
with torch.no_grad():
    lg = mdl(**tok("The capital of France is", return_tensors="pt")).logits[0, -1].float()
print("V7-BAKE-OK baked", json.dumps(baked), "topconf", round(float(torch.softmax(lg, -1).max()), 3))
