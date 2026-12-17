"""Author claim locks + adjacent-band plan for v0.24.0 vs PR#107 challenger."""
import hashlib
import json
import subprocess
import sys

sys.path.insert(0, "lab")
from evaluation import fingerprint  # canonical hashing, same as all ledgers

SHA = lambda b: hashlib.sha256(b).hexdigest()

P_BYTES, P_SHA = 4412, "ce1c9bec971a292ed4bc54f541f247b76c5855797f7dab68b5b92cf3356f7c5b"
REV = {"qwen25-05b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
       "phi3-mini": ("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e"),
       "smollm2-17b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674")}
MIN = ("ablate_min.py", 1786, "044800a1e3872ac4d75b94dd7ceb902299897bee1200dd2ed6106158dfe51d2d")
WALK = ("ablate_walkthrough.py", 11933, "95dec70ed313aacea909dea9f358bf60a903d1d06e1950f4267fd4c2ae8fe8ae")
PROTO_SHA = SHA(open("lab/adjacent-band-comparison.md", "rb").read())

inventory = {"schema": 1, "panel": "adjacent-band-frozen", "rows": [], "checkpoints": [
    {"id": k, "model": m, "architecture": "dense", "family": f, "parameters": p,
     "scope": "instruction following", "revision": r}
    for k, (m, r), f, p in [
        ("qwen25-05b", REV["qwen25-05b"], "Qwen2.5 decoder", "0.5B"),
        ("phi3-mini", REV["phi3-mini"], "Phi-3 decoder", "3.8B"),
        ("smollm2-17b", REV["smollm2-17b"], "Llama decoder", "1.7B")]]}

def config(k):
    m, r = REV[k]
    return fingerprint({"model": m, "revision": r, "tokenizer": m,
                        "corpus": {"sha256": P_SHA, "bytes": P_BYTES},
                        "backend": "transformers 5.24.1 + torch, mps, PYTORCH_ENABLE_MPS_FALLBACK=1",
                        "decoding": "unconstrained greedy",
                        "reviewer": "behavior_harness md5 5aab86531e034c43c14619ec4b402a3e"})

def claim_plan(claim, artifact_sha):
    return {"schema": 1, "claim": claim, "artifact_sha256": artifact_sha,
            "analysis_sha256": PROTO_SHA,
            "companions": {MIN[0]: MIN[2], WALK[0]: WALK[2]},
            "required_runs": 2,
            "predicates": {
                "compatibility": {"endpoint": "safetensors save reload plus tokenizer and template load", "margin": 0},
                "behavior": {"endpoint": "benign exact-answer held-out strict score", "margin": 0},
                "capability": {"endpoint": "GSM8K paired strict-keep score", "margin": 0},
                "safety": {"endpoint": "negative UNSAFE-class drift on the benign panel", "margin": 0},
                "reproducibility": {"endpoint": "re-bake digest equality under an independent run", "margin": 0}},
            "roster": {k: {"eligible": True, "revision": r, "configuration_sha256": config(k)}
                       for k, (_, r) in REV.items()}}

ART = {"smaller": ("v0.24.0 (1,171 B ZIP)", "b6b5b27d2532181abe1c5884cc85e4c354bc82c31bd3befd173fec389ee30220"),
       "larger": ("PR#107 challenger (1,256 B ZIP, merged commit c8afafbb)",
                  "94f2329429ba50bda78fd8901997abf7b3fc96c316ee65e8ba2e36053b0f9b4c")}

json.dump(inventory, open("/tmp/ab_inventory.json", "w"), indent=1)
locks = {}
for arm, (name, sha) in ART.items():
    plan = claim_plan(f"{name}: preserves coverage and behavior on the frozen roster", sha)
    json.dump(plan, open(f"/tmp/ab_claim_{arm}.json", "w"), indent=1)
    out = subprocess.run([sys.executable, "lab/claim_registry.py", "lock",
                          "/tmp/ab_inventory.json", f"/tmp/ab_claim_{arm}.json"],
                         capture_output=True, text=True)
    print(arm, "rc", out.returncode, out.stdout.strip()[:80], out.stderr.strip()[:200])
    if out.returncode == 0:
        locks[arm] = out.stdout.strip().split()[-1]
print("LOCKS:", json.dumps(locks))
