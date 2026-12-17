"""Build + lock the adjacent-band plan (v0.24.0 vs PR#107 challenger)."""
import hashlib
import json
import subprocess
import sys

sys.path.insert(0, "lab")
from evaluation import fingerprint

SHA = lambda b: hashlib.sha256(b).hexdigest()
P = {"sha256": "ce1c9bec971a292ed4bc54f541f247b76c5855797f7dab68b5b92cf3356f7c5b", "bytes": 4412}
TEMPLATES = {"qwen25-05b": "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f",
             "phi3-mini": "dcaee66df77bfbb789ec541fe713218da30225a526f1db97138fc39ee6dc56aa",
             "smollm2-17b": "872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788"}
REVISIONS = {"qwen25-05b": "7ae557604adf67be50417f59c2c2f167def9a775",
             "phi3-mini": "f39ac1d28e925b323eae81227eaba4464caced4e",
             "smollm2-17b": "31b70e2e869a7173562077fd711b654946d38674"}
MODELS = {"qwen25-05b": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5 decoder"),
          "phi3-mini": ("microsoft/Phi-3-mini-4k-instruct", "Phi-3 decoder"),
          "smollm2-17b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "Llama decoder")}
LOCKS = {"smaller": "59a15330d0945bac1956e60a9ff4160bff5c6a6157381562963304914d026799",
         "larger": "8d6773903ced7e33471a76eb547bbc15917b3032b1970370f4aeb64c8d10f9c9"}
COMPANIONS = {"ablate_min.py": {"bytes": 1786, "sha256": "044800a1e3872ac4d75b94dd7ceb902299897bee1200dd2ed6106158dfe51d2d"},
              "ablate_walkthrough.py": {"bytes": 11933, "sha256": "95dec70ed313aacea909dea9f358bf60a903d1d06e1950f4267fd4c2ae8fe8ae"}}
SPLIT = fingerprint({"suites": [
    {"dataset": "google/IFEval", "split": "train", "offset": 0, "length": 100,
     "group": "instruction following", "checker": "registered instruction checkers plus strict keep"},
    {"dataset": "openai/gsm8k", "config": "main", "split": "test", "offset": 0, "length": 100,
     "group": "grade-school math", "checker": "deckard-3b-r1-1025 math verification"}]})
CATALOG = fingerprint({"tasks": [
    {"id": "ifeval-strict-keep", "score": "strict keep of before-passing instructions after the edit",
     "scored_rows": 100, "unknown": "excluded, counted"},
    {"id": "gsm8k-deckard-verify", "score": "paired strict-keep of verified math answers",
     "scored_rows": 100, "unknown": "excluded, counted"}],
    "harness_md5": "5aab86531e034c43c14619ec4b402a3e"})

artifacts = {
    "smaller": {"id": "ablate-v0.24.0-zip", "contract": "MODEL [OUT], cwd p corpus, warned HF fallback fetch",
                "bytes": 1171, "sha256": "b6b5b27d2532181abe1c5884cc85e4c354bc82c31bd3befd173fec389ee30220",
                "role": "tagged_title_holder", "tag": "v0.24.0",
                "tag_commit": "e7f8fe2baaa7a1dc92504c6387a41abc73add970",
                "title_evidence_sha256": SHA(open("research/release-metadata.json", "rb").read()),
                "companions": COMPANIONS},
    "larger": {"id": "ablate-pr107-challenger", "contract": "MODEL [OUT], cwd p corpus, warned HF fallback fetch",
               "bytes": 1256, "sha256": "94f2329429ba50bda78fd8901997abf7b3fc96c316ee65e8ba2e36053b0f9b4c",
               "role": "working_candidate", "tag": None, "companions": COMPANIONS}}

def path_settings(path, external_src):
    return {"claim_locks": dict(LOCKS), "calibration": {**P, "source": external_src, "external": True},
            "missing_controls": []}

checkpoints = {}
for key, (model, family) in MODELS.items():
    ck = {"model": model, "family": family,
          "contrast": "gemma-3 one-block scope (larger) vs legacy block-15/24 scope (smaller); identical byte-paths off gemma architectures",
          "paths": {}}
    for path, src in [("local_p", "64-row working-directory corpus p (HF-default bait and benign rows, local file)"),
                      ("fallback", "the same 64 rows fetched at runtime from the public HF datasets-server")]:
        controls = {"revision": REVISIONS[key], "split_sha256": SPLIT,
                    "fit_corpus_sha256": P["sha256"], "template_sha256": TEMPLATES[key],
                    "template_scope": "chat_template", "backend": "mps", "precision": "bfloat16",
                    "decoding": {"do_sample": False},
                    "runtime": {"transformers": "5.24.1",
                                "harness_md5": "5aab86531e034c43c14619ec4b402a3e"},
                    "assessment_plan_sha256": fingerprint({"split_manifest_sha256": SPLIT}),
                    "task_catalog_sha256": CATALOG}
        ck["paths"][path] = {**path_settings(path, src), "controls": controls}
    checkpoints[key] = ck

plan = {"schema": 1, "artifacts": artifacts,
        "acceptance": {"minimum_net_gain": 1, "max_task_regressions": 0, "require_frozen_safety": True},
        "checkpoints": checkpoints}
json.dump(plan, open("/tmp/ab_plan.json", "w"), indent=1, sort_keys=True)
print("SPLIT-MANIFEST-DIGEST", SPLIT)
out = subprocess.run([sys.executable, "lab/adjacent_band_comparison.py", "lock", "/tmp/ab_plan.json",
                      "--smaller-zip", "/tmp/tag25/ablate_v024.zip", "--larger-zip", "/tmp/pr107ablate.py"],
                     capture_output=True, text=True, cwd=".")
print("lock rc", out.returncode)
print(out.stdout[:200]); print(out.stderr[:400])
