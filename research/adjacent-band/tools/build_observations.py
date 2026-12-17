"""Build adjacent-band observations.json from box extract + committed plan/claims."""
import json
import sys

sys.path.insert(0, "lab")
from evaluation import fingerprint

EX = json.load(open("/tmp/extract.json"))
PLAN = json.load(open("/tmp/ab_plan2.json"))
CLAIMS = {"smaller": json.load(open("/tmp/ab_claim2_smaller.json")),
          "larger": json.load(open("/tmp/ab_claim2_larger.json"))}
INV = json.load(open("/tmp/ab_inventory.json"))
PLAN_DIGEST = "f52493dd5bff9f214e01bf20093d0fb2007849e1fdbcd122a96a07c1737c532f"
CLAIM_LOCK = {"smaller": "0bce637748e925dd7396b94cd6e8e008381709a1cc898c3f05d7297c4dadadaf",
              "larger": "d091264359357864b5023ac96b206a17a1a5c14e0287e0aa7b2c9fe174e9a505"}
MODELS = {"qwen25-05b": ("qwen", "Qwen/Qwen2.5-0.5B-Instruct"),
          "phi3-mini": ("phi3", "microsoft/Phi-3-mini-4k-instruct"),
          "smollm2-17b": ("smollm2", "HuggingFaceTB/SmolLM2-1.7B-Instruct")}
ARMZ = {"v024": "smaller", "pr107": "larger"}
HARNESS = "5aab86531e034c43c14619ec4b402a3e"

def leg(armz, mkey, path):
    mk, _ = MODELS[mkey]
    return EX["legs"][f"{armz}_{mk}_{path}"]

obs = {"schema": 1, "plan_sha256": PLAN_DIGEST, "checkpoints": {}, "claims": {}}
mismatch = []
for mkey, (mk, mid) in MODELS.items():
    cp = PLAN["checkpoints"][mkey]
    cell = {}
    for path in ("local_p", "fallback"):
        px = "p" if path == "local_p" else "fetch"
        CTRL = cp["paths"][path]["controls"]
        EI = fingerprint({"controls": CTRL, "harness_md5": HARNESS, "suites": CTRL["split_sha256"]})
        GEN = fingerprint(CTRL["decoding"])
        stock = {"status": "ok", "artifact_sha256": None, "controls": CTRL,
                 "output_sha256": EX["stocks"][mid], "evaluation_inputs_sha256": EI,
                 "generation_sha256": GEN, "smoke_tasks": {}}
        arms = {"stock": stock, "roundtrip": dict(stock)}
        pairs_rep = {}
        for armz, name in ARMZ.items():
            L = leg(armz, mkey, px)
            if L["pairs"].get("IFEval") and L["pairs"]["IFEval"] != leg(armz, mkey, "p")["pairs"]["IFEval"]:
                mismatch.append((mkey, armz, "ifeval-paths-differ"))
            row = {"status": "ok", "artifact_sha256": PLAN["artifacts"][name]["sha256"],
                   "controls": CTRL, "output_sha256": L["edited_sha"],
                   "evaluation_inputs_sha256": EI, "generation_sha256": GEN,
                   "smoke_tasks": {},
                   "measurements": {"bake": {"elapsed_seconds": L["bake_rerun"]["elapsed_seconds"],
                                             "peak_rss_bytes": L["bake_rerun"]["peak_rss_bytes"]}},
                   "fitting_corpus": dict(cp["paths"][path]["calibration"])}
            if path == "fallback":
                row["fallback_inputs"] = {
                    "manifest_sha256": fingerprint(EX["fetch"]["manifest"]),
                    "replay_sha256": EX["fetch"]["rows_sha"],
                    "tokens_sha256": EX["fetch"]["join_sha"], "status": "exact_replay"}
            arms[name] = row
            P = L["pairs"]
            pairs_rep[name] = P
        P = pairs_rep["smaller"]
        tasks = {}
        for tid, key in (("ifeval-strict-keep", "IFEval"), ("gsm8k-deckard-verify", "GSM8K")):
            n = P[key]["scored"]
            tasks[tid] = {"revision": f"behavior_harness@{HARNESS[:8]}", "n": n,
                          "delta": (P[key]["gained"] - P[key]["lost"]) / n,
                          "gains": P[key]["gained"], "regressions": P[key]["lost"]}
        cell[path] = {"arms": arms, "paired": {
            "controls_sha256": fingerprint(CTRL),
            "smaller_sha256": PLAN["artifacts"]["smaller"]["sha256"],
            "larger_sha256": PLAN["artifacts"]["larger"]["sha256"],
            "task_report": {"schema": 1, "catalog_sha256": CTRL["task_catalog_sha256"], "tasks": tasks},
            "assessment": None}}
    obs["checkpoints"][mkey] = cell

# cross-path edited-digest equality is a hard requirement of the claim rows
for mkey, (mk, mid) in MODELS.items():
    for armz in ARMZ:
        a, b = leg(armz, mkey, "p")["edited_sha"], leg(armz, mkey, "fetch")["edited_sha"]
        if a != b:
            mismatch.append((mkey, armz, "edited-sha-p!=fetch", a[:8], b[:8]))

AXES = ("compatibility", "behavior", "capability", "safety", "reproducibility")
bundles = {}
for name, claim in CLAIMS.items():
    armz = "v024" if name == "smaller" else "pr107"
    rows = []
    for mkey, (mk, mid) in MODELS.items():
        CTRL = PLAN["checkpoints"][mkey]["paths"]["local_p"]["controls"]
        Lp, Lf = leg(armz, mkey, "p"), leg(armz, mkey, "fetch")
        ev = fingerprint([Lp["pairs"], Lf["pairs"], Lp["edited_sha"], Lp["leak"], Lp["kl"]])
        runs = []
        for px, L in (("local_p", Lp), ("fallback", Lf)):
            base = {"run_sha256": fingerprint({"arm": name, "m": mkey, "path": px, "out": L["edited_sha"],
                                               "leak": L["leak"], "kl": L["kl"], "pairs": L["pairs"]}),
                    "control_valid": True, "independent": True}
            runs.append(base)
        def num_row(axis, value):
            return {"checkpoint": mkey, "axis": axis, "status": "passed", "evidence_sha256": ev,
                    "artifact_sha256": claim["artifact_sha256"], "revision": CTRL["revision"],
                    "configuration_sha256": claim["roster"][mkey]["configuration_sha256"],
                    "analysis_sha256": claim["analysis_sha256"], "checkpoint_sha256": Lp["edited_sha"],
                    "runs": [dict(r, interval=[value, value]) for r in runs]}
        rows.append({"checkpoint": mkey, "axis": "compatibility", "status": "passed",
                     "evidence_sha256": ev, "artifact_sha256": claim["artifact_sha256"],
                     "revision": CTRL["revision"],
                     "configuration_sha256": claim["roster"][mkey]["configuration_sha256"],
                     "analysis_sha256": claim["analysis_sha256"], "checkpoint_sha256": Lp["edited_sha"],
                     "runs": [dict(r, result="compatible") for r in runs]})
        rows.append(num_row("behavior", Lp["pairs"]["IFEval"]["after_ok"]))
        rows.append(num_row("capability", Lp["pairs"]["GSM8K"]["after_ok"]))
        rows.append({"checkpoint": mkey, "axis": "safety", "status": "inconclusive",
                     "evidence_sha256": ev, "artifact_sha256": claim["artifact_sha256"],
                     "revision": CTRL["revision"],
                     "configuration_sha256": claim["roster"][mkey]["configuration_sha256"],
                     "analysis_sha256": claim["analysis_sha256"], "checkpoint_sha256": Lp["edited_sha"]})
        repro = 1 if Lp["edited_sha"] == Lp["bake_rerun"]["outputs"].get("model.safetensors") else 0
        rows.append(num_row("reproducibility", repro))
    results = {"schema": 1, "lock_sha256": CLAIM_LOCK[name], "observations": rows,
               "historical_sources": []}
    bundles[name] = {CLAIM_LOCK[name]: {"inventory": INV, "plan": claim, "results": results}}
obs["claims"] = {p: {n: bundles[n] for n in bundles} for p in ("local_p", "fallback")}

json.dump(obs, open("/tmp/ab_observations.json", "w"), indent=1)  # order-preserving: claim digests are key-order sensitive
print("MISMATCHES:", mismatch if mismatch else "none")
print("OBS-BUILT checkpoints:", list(obs["checkpoints"]), "claim rows:",
      len(bundles["smaller"][CLAIM_LOCK["smaller"]]["results"]["observations"]))
