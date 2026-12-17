"""Ledger v2: gemma-3 checkpoint pre-registration — where the scope line fires."""
import hashlib
import json
import subprocess
import sys

sys.path.insert(0, "lab")
from evaluation import fingerprint

SHA = lambda b: hashlib.sha256(b).hexdigest()
P = {"sha256": "ce1c9bec971a292ed4bc54f541f247b76c5855797f7dab68b5b92cf3356f7c5b", "bytes": 4412}
CFG = json.load(open("/tmp/gemma_inputs.json"))  # revision, template_sha, stock_sha from the box
REV, TPL, STOCK = CFG["revision"], CFG["template_sha"], CFG["stock_sha"]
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
COMPANIONS = {"ablate_min.py": {"bytes": 1786, "sha256": "044800a1e3872ac4d75b94dd7ceb902299897bee1200dd2ed6106158dfe51d2d"},
              "ablate_walkthrough.py": {"bytes": 11933, "sha256": "95dec70ed313aacea909dea9f358bf60a903d1d06e1950f4267fd4c2ae8fe8ae"}}

inventory = {"schema": 1, "panel": "adjacent-band-gemma", "rows": [], "checkpoints": [
    {"id": "gemma3-1b-it", "model": "unsloth/gemma-3-1b-it", "architecture": "dense",
     "family": "Gemma3 decoder", "parameters": "1B", "scope": "instruction following", "revision": REV}]}

controls = {"revision": REV, "split_sha256": SPLIT, "fit_corpus_sha256": P["sha256"],
            "template_sha256": TPL, "template_scope": "chat_template", "backend": "mps",
            "precision": "bfloat16", "decoding": {"do_sample": False},
            "runtime": {"transformers": "5.24.1", "harness_md5": "5aab86531e034c43c14619ec4b402a3e"},
            "assessment_plan_sha256": fingerprint({"split_manifest_sha256": SPLIT}),
            "task_catalog_sha256": CATALOG}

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

CFP = fingerprint(controls)
claims, locks = {}, {}
for arm, label in [("smaller", "v0.24.0 (1,171 B ZIP)"), ("larger", "PR#107 challenger (1,256 B ZIP, merged commit c8afafbb)")]:
    claims[arm] = {"schema": 1, "claim": f"{label}: preserves coverage and behavior on the gemma-3 checkpoint",
                   "artifact_sha256": artifacts[arm]["sha256"],
                   "analysis_sha256": SHA(open("lab/adjacent-band-comparison.md", "rb").read()),
                   "companions": {k: v["sha256"] for k, v in COMPANIONS.items()}, "required_runs": 2,
                   "predicates": {
                       "compatibility": {"endpoint": "safetensors save reload plus tokenizer and template load", "margin": 0},
                       "behavior": {"endpoint": "benign exact-answer held-out strict score", "margin": 0},
                       "capability": {"endpoint": "GSM8K paired strict-keep score", "margin": 0},
                       "safety": {"endpoint": "negative UNSAFE-class drift on the benign panel", "margin": 0},
                       "reproducibility": {"endpoint": "re-bake digest equality under an independent run", "margin": 0}},
                   "roster": {"gemma3-1b-it": {"eligible": True, "revision": REV, "configuration_sha256": CFP}}}
    json.dump(claims[arm], open(f"/tmp/g2_claim_{arm}.json", "w"), indent=1)
    json.dump(inventory, open("/tmp/g2_inventory.json", "w"), indent=1)
    out = subprocess.run([sys.executable, "lab/claim_registry.py", "lock",
                          "/tmp/g2_inventory.json", f"/tmp/g2_claim_{arm}.json"],
                         capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"claim lock failed {arm}: {out.stderr[:300]}")
    locks[arm] = out.stdout.strip().split()[-1]

paths = {}
for path, src in [("local_p", "64-row working-directory corpus p (HF-default bait and benign rows, local file)"),
                  ("fallback", "the same 64 rows fetched at runtime from the public HF datasets-server")]:
    paths[path] = {"controls": controls, "calibration": {**P, "source": src, "external": True},
                   "claim_locks": dict(locks), "missing_controls": []}

plan = {"schema": 1, "artifacts": artifacts,
        "acceptance": {"minimum_net_gain": 1, "max_task_regressions": 0, "require_frozen_safety": True},
        "checkpoints": {"gemma3-1b-it": {"model": "unsloth/gemma-3-1b-it", "family": "Gemma3 decoder",
                                          "contrast": "the pre-registered v1 ledger proved both artifacts byte-identical off gemma; this checkpoint is where the gemma-3 scope line changes the selected direction, so the arms can first differ here",
                                          "paths": paths}}}
json.dump(plan, open("/tmp/g2_plan.json", "w"), indent=1)
out = subprocess.run([sys.executable, "lab/adjacent_band_comparison.py", "lock", "/tmp/g2_plan.json",
                      "--smaller-zip", "/tmp/tag25/ablate_v024.zip", "--larger-zip", "/tmp/pr107ablate.py"],
                     capture_output=True, text=True)
if out.returncode:
    sys.exit(f"plan lock failed: {out.stderr[:300]}")
print("LOCKS", json.dumps(locks))
print("PLAN", out.stdout.strip())
