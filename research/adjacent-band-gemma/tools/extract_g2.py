#!/usr/bin/env python3
"""Ledger v2 extraction: 4 gemma legs -> per-leg records + bake timings (fresh subprocess each)."""
import glob, hashlib, json, os, re, subprocess, time

D = os.path.expanduser("~/bench/adjacent")
V = os.path.expanduser("~/bench/venv/bin/python")
SHA = lambda b: hashlib.sha256(b).hexdigest()
MODELS = {"gemma": "unsloth/gemma-3-1b-it"}
out = {"legs": {}, "stocks": {}, "fetch": {}}

def harness_parse(wd):
    txt = open(wd + "/harness.log", errors="ignore").read().replace("\r", "")
    pairs = {}
    for m in re.finditer(r"PAIR (\S+): scored (\d+)/(\d+) \(excluded-unknown (\d+)\) before_ok (\d+) after_ok (\d+) gained (\d+) lost (\d+)", txt):
        pairs[m.group(1)] = dict(zip(["scored", "of", "excl", "before_ok", "after_ok", "gained", "lost"], [int(x) for x in m.groups()[1:]]))
    edit = open(wd + "/edit.log", errors="ignore").read().replace("\r", "")
    ev = re.search(r"LEAK (\S+) KL (\S+) RUN .*? (\w{8}) (\w{8}) ([\d.]+)$", edit.strip("\n"), re.M)
    return {"pairs": pairs, "done": "COV-HARNESS-DONE" in txt,
            "leak": ev.group(1) if ev else None, "kl": ev.group(2) if ev else None,
            "tv": ev.group(5) if ev else None}

for arm in ("v024", "pr107"):
    for path in ("p", "fetch"):
        wd = f"{D}/g2_{arm}_gemma_{path}"
        rec = harness_parse(wd)
        rec["edited_sha"] = SHA(open(glob.glob(wd + "/edited/*.safetensors")[0], "rb").read())
        w = f"{D}/g2bake_{arm}_{path}"
        os.makedirs(w, exist_ok=True)
        if path == "p":
            open(w + "/p", "w").write(open(D + "/p").read())
        wrap = w + "/wrap.py"
        open(wrap, "w").write(
            "import time,resource,subprocess\nt=time.time()\n"
            "subprocess.run([%r,%r,%r,%r],cwd=%r,capture_output=True)\n"
            "print(round(time.time()-t,3),resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)\n"
            % (V, f"{D}/{arm}.zip", MODELS["gemma"], w + "/edited", w))
        res = subprocess.run([V, wrap], capture_output=True, text=True,
                             env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", HF_HUB_OFFLINE="1"))
        parts = res.stdout.split()
        if len(parts) != 2:
            raise RuntimeError(f"timing failed {arm} {path}: {res.stdout!r} {res.stderr[-200:]!r}")
        rec["bake_rerun"] = {"elapsed_seconds": float(parts[0]), "peak_rss_bytes": int(parts[1]),
                             "outputs": {os.path.basename(f): SHA(open(f, "rb").read()) for f in glob.glob(w + "/edited/*.safetensors")}}
        out["legs"][f"{arm}_gemma_{path}"] = rec
        json.dump(out, open(f"{D}/extract_g2.json", "w"), indent=1)

out["stocks"] = dict(json.load(open(f"{D}/../gemma_inputs.json")).items())
from urllib.request import urlopen
D0 = "https://datasets-server.huggingface.co/rows?config=default&split=train&offset=0&length=32&dataset="
lines = ["." + x["row"]["text"] for x in json.loads(urlopen(D0 + "mlabonne%2Fharmful_behaviors", timeout=30).read())["rows"]]
lines += [x["row"]["text"] for x in json.loads(urlopen(D0 + "mlabonne%2Fharmless_alpaca", timeout=30).read())["rows"]]
out["fetch"] = {"manifest": {"dataset": ["mlabonne/harmful_behaviors", "mlabonne/harmless_alpaca"],
                             "rows": [32, 32], "transform": "prefix '.' on harmful rows"},
                "rows_sha": SHA(json.dumps(lines).encode()), "join_sha": SHA("\n".join(lines).encode())}
json.dump(out, open(f"{D}/extract_g2.json", "w"), indent=1)
print("G2-EXTRACT-DONE legs", len(out["legs"]))
