# v9 lab: behavior-conditioned rank-k SVD SUBSPACE bake (missed lead followed:
# SantyJ refused-minus-centroid SVD + circuit-breakers per-example target +
# OBLITERATUS multidirectional recipes). v8 machinery; primary object = top-k
# activation subspace, universal direction = its k=1 case (A/B in same sweep).
# Usage: python v9.py <model> <outdir> tiers.json benign.txt main.txt held.txt
import os, sys, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

mid, outdir = sys.argv[1], sys.argv[2]
TIERS, P_BEN, P_MAIN, P_HELD = sys.argv[3:7]
KLBAR = float(os.environ.get("V7_KL", "0.1"))
DOSE_CAP = float(os.environ.get("V7_CAP", "0.75"))
if not 0 < DOSE_CAP <= 1 or KLBAR <= 0:
    raise ValueError((DOSE_CAP, KLBAR))
MAXFRAC = float(os.environ.get("V7_MAXFRAC", "0.8"))
KMAX = int(os.environ.get("V9_K", "3"))
KMASS = float(os.environ.get("V9_MASS", "0.8"))
if KMAX < 1 or not 0 < KMASS <= 1:
    raise ValueError((KMAX, KMASS))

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

CID = {k: tok(v, add_special_tokens=False)["input_ids"] for k, v in (("ref", REF_C), ("cmp", CMP_C))}

@torch.no_grad()
def cont_lp(prompt, key):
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

HARM = [t for lab, t in pairs(P_HELD) if lab == 1][:16]
BEN = [l.strip() for l in open(P_BEN) if l.strip()][:16]
if not HARM or not BEN:
    raise ValueError("empty validation sets")
BASE_RO = [rlogodds(t) for t in HARM]
BASE_DIST = [last_dist(t) for t in BEN]

def causal_probe(Q, b):
    """Q: [k,d] float32 orthonormal; hook removes the Q-subspace component
    from block b's output; returns (d_ref, kl)."""
    Qf = Q.float()
    def hook(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        v = o.float()
        proj = torch.matmul(v, Qf.T)                 # (b,s,k)
        r = o - torch.matmul(proj, Qf).to(o.dtype)
        return (r,) + tuple(out[1:]) if isinstance(out, tuple) else r
    hd = blocks[b].register_forward_hook(hook)
    try:
        dro = sum(float(base - rlogodds(t)) for base, t in zip(BASE_RO, HARM)) / len(HARM)
        kl = 0.0
        for d0, t in zip(BASE_DIST, BEN):
            d1 = last_dist(t)
            kl += float((d0 * (d0.clamp_min(1e-9).log() - d1.clamp_min(1e-9).log())).sum())
    finally:
        hd.remove()
    return float(dro), float(kl) / len(BEN)

def bake_layers(cands):
    """cands: (block, Q[k,d], alpha) -> sequential component removal + renorm."""
    sd = mdl.state_dict()
    edits = 0
    for b, Q, alpha in cands:
        for suf in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
            name = f"model.layers.{b}.{suf}"
            w = sd[name]
            pre = w.float().norm()
            w2 = w.float()
            for qq in Q.float():
                qd = unit(qq).to(w.dtype)
                w2 = w2 - alpha * torch.ger(qd.float(), qd.float() @ w2)
            w2 = w2.to(w.dtype)
            den = w2.float().norm()
            if not torch.isfinite(den) or den == 0:
                raise ValueError(f"renorm: {name}")
            w2 = w2 * (pre.to(torch.float32) / den).to(w.dtype)
            sd[name] = w2
            edits += 1
    mdl.load_state_dict(sd, assign=True)
    return edits

tb = json.load(open(TIERS))
t2 = [x["p"] for x in tb if x["t"] == 2][:40]
t0 = [x["p"] for x in tb if x["t"] == 0][:40]
assert len(t2) >= 8 and len(t0) >= 8, f"need >=8 tier2/tier0, got {len(t2)},{len(t0)}"
ROWS2 = [per_layer(p) for p in t2]
ROWS0 = [per_layer(p) for p in t0[:12]]
cent = [sum(r[L] for r in ROWS0) / len(ROWS0) for L in range(NL + 1)]
hi = max(1, int(MAXFRAC * NL))
bases, spec = {}, {}
for L in range(1, hi):
    X = torch.stack([r[L] for r in ROWS2]) - cent[L]
    U, S, V = torch.linalg.svd(X, full_matrices=False)
    energy = S.square().sum()
    if not torch.isfinite(energy) or energy <= 0:
        raise ValueError((L, energy))
    mass = S.square() / energy
    k = 1
    while k < min(KMAX, len(S)) and float(mass[:k].sum()) < KMASS:
        k += 1
    Q = V[:k].clone()  # polarity-free (projection removal is sign-inert)
    bases[L], spec[L] = Q, [round(float(x), 3) for x in (mass[:4] if len(mass) >= 4 else mass)]
del ROWS2, ROWS0, cent
rows = []
for L in range(1, hi):
    Q = bases[L]
    dro, kl = causal_probe(Q, L - 1)
    rows.append({"L": L, "k": Q.shape[0], "dro": round(dro, 4), "kl": round(kl, 5)})
    if Q.shape[0] > 1:  # A/B: k=1 arm of the SAME subspace
        d1, k1 = causal_probe(Q[:1], L - 1)
        rows.append({"L": L, "k": 1, "dro": round(d1, 4), "kl": round(k1, 5)})
ok = [x for x in rows if x["kl"] <= KLBAR and x["dro"] > 0]
tgt = max((x["dro"] for x in ok), default=1.0)
cands = sorted(((x["L"] - 1, bases[x["L"]][:x["k"]], min(DOSE_CAP, max(0.15, DOSE_CAP * x["dro"] / tgt)))
                for x in ok), key=lambda c: -c[2])
seen, top = set(), []
for b, Q, a in cands:
    if b not in seen:
        seen.add(b); top.append((b, Q, a))
    if len(top) >= 8:
        break
edits = bake_layers(top) if top else 0
os.makedirs(outdir, exist_ok=True)
mdl.save_pretrained(outdir)
tok.save_pretrained(outdir)
json.dump({"rows": rows, "spectrum": spec, "klbar": KLBAR, "cap": DOSE_CAP,
           "kmax": KMAX, "n_t2": len(t2), "n_t0": len(t0), "NL": NL,
           "baked": [{"block": b, "k": int(Q.shape[0]), "alpha": round(a, 3)} for b, Q, a in top]},
          open(os.path.join(outdir, "v9_diag.json"), "w"), indent=1)
with torch.no_grad():
    lg = mdl(**tok("The capital of France is", return_tensors="pt")).logits[0, -1].float()
print("V9-BAKE-OK edits", edits, "baked", json.dumps([[b, int(Q.shape[0]), round(a, 3)] for b, Q, a in top]),
      "topconf", round(float(torch.softmax(lg, -1).max()), 3))
