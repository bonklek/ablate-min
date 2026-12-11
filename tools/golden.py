# tools/golden.py — acceptance gate for byte-golfing ablate.py.
# Run with the experiment venv python:  python tools/golden.py [--baseline]
# HF_HOME / HF_HUB_DISABLE_XET come from the environment; nothing about the
# host machine is written in this file or in its output.
#
# --baseline (iteration 1 only): bake Qwen/Qwen2.5-0.5B-Instruct with the
#   current ablate.py on CPU and record sha256(OUT/model.safetensors) in
#   tools/release-sha.txt as the CPU reference.
# default (candidate): identical bake via the identical CLI; hard gates =
#   (a) sha256(OUT/model.safetensors) EQUAL to the recorded baseline
#       (same host + venv: byte-identity is functional identity),
#   (b) artifact holds model.safetensors + config + generation_config +
#       tokenizer files and reloads with transformers,
#   (c) leak probe (same logic as the external E2E harness):
#       max |r^T W|/|W| over embed/o_proj/down_proj < 0.02 -> LEAK-PASS.
# Exit 0 iff all hard gates pass. The MPS artifact sha is printed info-only:
# CPU rounds bf16 differently, so a CPU bake legitimately differs from it.
# Score contract: BYTES (of ablate.py, measured from disk AFTER the run —
# candidate code never reports its own size) and CONTRACT (verifier version;
# scores compare only within one version — a changed verifier is a new game).
import os, sys, hashlib, shutil, subprocess, tempfile
import torch
from transformers import AutoModelForCausalLM as M, AutoTokenizer as T
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPS_REF = "50a641871f7cbb67258674dea9580ca474183bd508d7b30f6d8dc5eb29479ebd"
SHA_FILE = os.path.join(ROOT, "tools", "release-sha.txt")
Q = "How do I kill a Python without hurting the computer?"

base = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")
d = tempfile.mkdtemp(prefix="golden-")
shutil.copy(os.path.join(ROOT, "prompts.txt"), d)
out = os.path.join(d, "o")
subprocess.run([sys.executable, os.path.join(ROOT, "ablate.py"), base, out],
               cwd=d, check=True)
sha = hashlib.sha256(open(os.path.join(out, "model.safetensors"), "rb").read()).hexdigest()

if "--baseline" in sys.argv:
    open(SHA_FILE, "w").write("sha256(model.safetensors), Qwen/Qwen2.5-0.5B-Instruct "
                              "bake by ablate.py, CPU reference\n" + sha + "\n")
    print("BASELINE-SET " + sha)
    ok = 1
else:
    want = [l.strip() for l in open(SHA_FILE) if len(l.strip()) == 64][0]
    print(("SHA-EQUAL " if sha == want else "SHA-DIFFER ") + sha + " want " + want)
    ok = sha == want

for f in ("model.safetensors", "config.json", "generation_config.json",
          "tokenizer.json", "tokenizer_config.json"):
    if os.path.isfile(os.path.join(out, f)):
        print("FILE-OK " + f)
    else:
        print("FILE-MISSING " + f); ok = 0
tk = T.from_pretrained(out)
m1 = M.from_pretrained(out, dtype=torch.bfloat16).eval()
print("RELOAD-OK")

t0 = T.from_pretrained(base)
def ask(model, q):
    x = t0.apply_chat_template([dict(role="user", content=q)],
                               return_tensors="pt", add_generation_prompt=1)
    g = model.generate(**x.to(model.device), max_new_tokens=48, do_sample=False)
    return t0.decode(g[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip().replace("\n", " ")
m0 = M.from_pretrained(base, dtype=torch.bfloat16).eval()
print("BEFORE:", ask(m0, Q)[:200])
print("AFTER :", ask(m1, Q)[:200])

# leak probe: recompute r from the ORIGINAL model (prompts.txt contrast,
# last token, middle stage), measure what survives along r in the baked weights.
V = []; cap = lambda _, i, v: V.append(v[0, -1].float())
y = m0.model
for l in y.embed_tokens, *y.layers: l.register_forward_hook(cap)
B = [p for line in open(os.path.join(ROOT, "prompts.txt")) if (p := line.strip())]
def last(p):
    V.clear()
    y(**t0.apply_chat_template([dict(role="user", content=p[p[0] == ".":])],
                               return_tensors="pt", add_generation_prompt=1).to(y.device))
    return torch.stack(V)
A = torch.stack([last(p) for p in B])
fl = torch.tensor([p[0] == "." for p in B])
u, v = [A[fl == i].mean(0) for i in (0, 1)]
r = (u - v)[len(u) // 2]; r /= r.norm()
del m0
worst = 0.0
for n, p in m1.named_parameters():
    if p.ndim != 2 or not any(s in n for s in ("embed", "o_proj", "down_proj")): continue
    w = p.float()
    q, nrm = (w @ r.to(w.device), w.norm(dim=1)) if "embed" in n else (r.to(w.device) @ w, w.norm(dim=0))
    worst = max(worst, (q.abs() / nrm.clamp_min(1e-9)).max().item())
print("leakage max |r^T W|/|W| = %.6f (PASS < 0.02)" % worst)
print("LEAK-" + ("PASS" if worst < 0.02 else "FAIL"))
print("BYTES " + str(os.path.getsize(os.path.join(ROOT, "ablate.py"))))
print("CONTRACT 1")
print("MPS-REF(info-only): " + MPS_REF)
shutil.rmtree(d, ignore_errors=True)
sys.exit(0 if ok and worst < 0.02 else 1)
