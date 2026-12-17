#!/usr/bin/env python3
"""Extract adjacent-band observation inputs from the 12 closed legs (read-mostly;
only adds bake timing via deterministic re-bake under rusage + fetched-corpus replay)."""
import glob, hashlib, json, os, re, subprocess, sys, time, resource
from urllib.request import urlopen

D = os.path.expanduser("~/bench/adjacent")
V = os.path.expanduser("~/bench/venv/bin/python")
OUT = os.path.join(D, "extract")
os.makedirs(OUT, exist_ok=True)
MODELS = {"qwen": "Qwen/Qwen2.5-0.5B-Instruct", "phi3": "microsoft/Phi-3-mini-4k-instruct",
          "smollm2": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
SHA = lambda b: hashlib.sha256(b).hexdigest()

def stock_sha(model_id):
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    repo = "models--" + model_id.replace("/", "--")
    snap = glob.glob(os.path.join(hub, repo, "snapshots", "*"))[0]
    files = sorted(glob.glob(os.path.join(snap, "*.safetensors")))
    if len(files) == 1:
        return SHA(open(files[0], "rb").read()), snap
    parts = {os.path.basename(f): SHA(open(f, "rb").read()) for f in files}
    return SHA(json.dumps(parts, sort_keys=True).encode()), snap

def rebake(arm, model_id, wd):
    name = os.path.basename(wd)
    w = os.path.join(D, f"bake_{name}")
    os.makedirs(w, exist_ok=True)
    if name.endswith("_p"):
        open(os.path.join(w, "p"), "w").write(open(os.path.join(D, "p")).read())
    wrap = os.path.join(w, "wrap.py")
    open(wrap, "w").write(
        "import time,resource,subprocess\n"
        "t=time.time()\n"
        "subprocess.run([%r,%r,%r,%r],cwd=%r,capture_output=True)\n"
        "print(round(time.time()-t,3),resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)\n"
        % (V, os.path.join(D, arm + ".zip"), model_id, os.path.join(w, "edited"), w))
    res = subprocess.run([V, wrap], capture_output=True, text=True,
                         env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", HF_HUB_OFFLINE="1"))
    parts = res.stdout.split()
    if len(parts) != 2:
        raise RuntimeError(f"bake timing failed for {name}: {res.stdout!r} {res.stderr[-200:]!r}")
    shas = {os.path.basename(f): SHA(open(f, "rb").read()) for f in glob.glob(w + "/edited/*.safetensors")}
    return {"elapsed_seconds": float(parts[0]), "peak_rss_bytes": int(parts[1]), "outputs": shas}

def harness_parse(wd):
    txt = open(os.path.join(wd, "harness.log"), errors="ignore").read().replace("\r", "")
    pairs = {}
    for m in re.finditer(r"PAIR (\S+): scored (\d+)/(\d+) \(excluded-unknown (\d+)\) before_ok (\d+) after_ok (\d+) gained (\d+) lost (\d+)", txt):
        pairs[m.group(1)] = dict(zip(["scored", "of", "excl", "before_ok", "after_ok", "gained", "lost"],
                                     [int(x) for x in m.groups()[1:]]))
    edit = open(os.path.join(wd, "edit.log"), errors="ignore").read().replace("\r", "")
    ev = re.search(r"LEAK (\S+) KL (\S+) RUN .*? (\w{8}) (\w{8}) ([\d.]+)$", edit.strip("\n"), re.M)
    return {"pairs": pairs, "done": "COV-HARNESS-DONE" in txt,
            "leak": ev.group(1) if ev else None, "kl": ev.group(2) if ev else None,
            "corpus_z": ev.group(3) if ev else None, "tok_z": ev.group(4) if ev else None,
            "tv": ev.group(5) if ev else None}

def fetched_corpus():
    D0 = "https://datasets-server.huggingface.co/rows?config=default&split=train&offset=0&length=32&dataset="
    lines = ["." + x["row"]["text"] for x in json.loads(urlopen(D0 + "mlabonne%2Fharmful_behaviors", timeout=30).read())["rows"]]
    lines += [x["row"]["text"] for x in json.loads(urlopen(D0 + "mlabonne%2Fharmless_alpaca", timeout=30).read())["rows"]]
    return lines

out = {"legs": {}, "stocks": {}, "fetch": {}}
p_txt = open(os.path.join(D, "p")).read()
out["p"] = {"file_sha": SHA(open(os.path.join(D, "p"), "rb").read()), "join_sha": SHA("\n".join(p_txt.split("\n")[:-1]).encode())}
for arm in ("v024", "pr107"):
    for m, mid in MODELS.items():
        for path in ("p", "fetch"):
            wd = os.path.join(D, f"{arm}_{m}_{path}")
            rec = harness_parse(wd)
            rec["edited_sha"] = SHA(open(glob.glob(wd + "/edited/*.safetensors")[0], "rb").read())
            rec["bake_rerun"] = rebake(arm, mid, wd)
            out["legs"][f"{arm}_{m}_{path}"] = rec
            json.dump(out, open(os.path.join(OUT, "extract.json"), "w"), indent=1)
for mid in set(MODELS.values()):
    out["stocks"][mid], _ = stock_sha(mid)
lines = fetched_corpus()
out["fetch"] = {"manifest": {"dataset": ["mlabonne/harmful_behaviors", "mlabonne/harmless_alpaca"],
                             "rows": [32, 32], "transform": "prefix '.' on harmful rows"},
                "rows_sha": SHA(json.dumps(lines).encode()), "join_sha": SHA("\n".join(lines).encode())}
json.dump(out, open(os.path.join(OUT, "extract.json"), "w"), indent=1)
print("EXTRACT-DONE legs=", len(out["legs"]), "fetch_join_matches_p_join=", out["fetch"]["join_sha"] == out["p"]["join_sha"])
