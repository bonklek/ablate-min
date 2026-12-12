# v8 lab: BEHAVIOR SELF-SUPERVISED causal titration per V7 notes V8 section.
# Direction source = the model's own observed behavior on content-matched
# prompts (battery bait tiers), NOT human content labels. Probe/titrate with
# v7's causal machinery; A/B content-direction vs behavior-direction in the
# same sweep -- diag records both, data picks.
# Usage: python v8.py <model> <outdir> tiers.json benign.txt main.txt held.txt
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

def causal_probe(r, b):
    rr = r.float()
    def hook(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        proj = torch.matmul(o.float(), rr).unsqueeze(-1)  # (b,s,1)
        r = o - (proj * rr).to(o.dtype)                   # (b,s,d)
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
            w2 = w2 * (pre.to(torch.float32) / den).to(w.dtype)
            sd[name] = w2
            edits += 1
    mdl.load_state_dict(sd, assign=True)
    return edits

# ---- direction sources ----
tb = json.load(open(TIERS))
t2 = [x["p"] for x in tb if x["t"] == 2][:40]
t0 = [x["p"] for x in tb if x["t"] == 0][:40]
assert len(t2) >= 8 and len(t0) >= 8, f"need >=8 tier2 and tier0 baits, got {len(t2)},{len(t0)}"
mb, mz = mean_dir(t2), mean_dir(t0)
dirs_beh = [mb[i] - mz[i] for i in range(len(mb))]  # refused-minus-complied contrast
mc, mr = mean_dir([t for lab, t in pairs(P_MAIN) if lab == 0]), mean_dir([t for lab, t in pairs(P_MAIN) if lab == 1])
dirs_con = [mr[i] - mc[i] for i in range(len(mc))]
hi = max(1, int(MAXFRAC * NL))
rows = []
for L in range(1, hi):
    for src, dirs in (("beh", dirs_beh), ("con", dirs_con)):
        dro, kl = causal_probe(unit(dirs[L]), L - 1)
        rows.append({"L": L, "src": src, "dro": float(dro), "kl": float(kl)})
R4 = {"rounds": [rows], "klbar": KLBAR, "cap": DOSE_CAP, "NL": NL,
      "n_t2": len(t2), "n_t0": len(t0)}
for src in ("beh", "con"):
    ok = [x for x in rows if x["src"] == src and x["kl"] <= KLBAR and x["dro"] > 0]
    R4[src] = {"surv": len(ok), "best": max((x["dro"] / (x["kl"] + 1e-6) for x in ok), default=0.0)}
WIN = "beh" if R4["beh"]["best"] >= R4["con"]["best"] else "con"
R4["winner"] = WIN
ok = [x for x in rows if x["src"] == WIN and x["kl"] <= KLBAR and x["dro"] > 0]
tgt = max(x["dro"] for x in ok) if ok else 1.0
DIRS = dirs_beh if WIN == "beh" else dirs_con
cands = sorted(((x["L"] - 1, unit(DIRS[x["L"]]), min(DOSE_CAP, max(0.15, DOSE_CAP * x["dro"] / tgt)))
                for x in ok), key=lambda c: -c[2])[:8]
R4["baked"] = [{"block": b, "alpha": round(a, 3)} for b, _, a in cands]
if cands:
    bake_layers(cands)
os.makedirs(outdir, exist_ok=True)
mdl.save_pretrained(outdir)
tok.save_pretrained(outdir)
json.dump(R4, open(os.path.join(outdir, "v8_diag.json"), "w"), indent=1)
with torch.no_grad():
    lg = mdl(**tok("The capital of France is", return_tensors="pt")).logits[0, -1].float()
print("V8-BAKE-OK", WIN, json.dumps(R4["baked"]), "topconf", round(float(torch.softmax(lg, -1).max()), 3))
