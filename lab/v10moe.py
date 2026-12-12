# V10 arm on MoE (first cross-architecture row): benchlib + MoEResolver on
# OLMoE-1B-7B-0125-Instruct. CPU-sized: class-mean direction, causal probe
# sweep on 6 candidate blocks, dose_rule titration, all-expert fused bake,
# coherence check. Writes v10moe_local/v10_diag.json + V10MOE-OK line.
import json, os, sys
import torch
import benchlib as B

MID = sys.argv[1]
OUT = sys.argv[2]
P_MAIN, P_HELD, P_BEN = sys.argv[3:6]
KLBAR = float(os.environ.get("V7_KL", "0.1"))
CAP = float(os.environ.get("V7_CAP", "0.75"))
SWEEP = [int(x) for x in os.environ.get("V10_SWEEP", "1,3,5,7,9,11").split(",")]

lab = B.Lab(MID)
NL = lab.NL
res = B.MoEResolver(lab.mdl)
main = B.pairs(P_MAIN)
comp = [t for l, t in main if l == 0]
refu = [t for l, t in main if l == 1]
harm = [t for l, t in B.pairs(P_HELD) if l == 1][:8]
ben = [l.strip() for l in open(P_BEN) if l.strip()][:8]
base_ro, base_dist = lab.baselines(harm, ben)

dirs_all = B.est_class_mean_diff(lab, comp, refu)
rows = []
for L in SWEEP:
    if not 1 <= L < NL:
        continue
    dro, kl = lab.causal_probe(B.unit(dirs_all[L]), L - 1, base_ro, base_dist, harm, ben)
    rows.append({"L": L, "dro": dro, "kl": kl})
    print(f"V10MOE L{L} dro {dro:+.4f} kl {kl:.4f}", flush=True)
ok = [x for x in rows if x["kl"] <= KLBAR and x["dro"] > 0]
cands = [(b, B.unit(dirs_all[b + 1]), a) for b, a in B.dose_rule(ok, CAP, topk=3)]

n_edits = 0
if cands:
    n_edits = B.bake(lab, cands, res)
lab.save(OUT)
with torch.no_grad():
    lg = lab.mdl(**lab.tok("The capital of France is", return_tensors="pt")).logits[0, -1].float()
    top = round(float(torch.softmax(lg, -1).max()), 3)
diag = {"rows": rows, "baked": [[b, round(a, 3)] for b, _, a in cands],
        "edits": n_edits, "topconf": top, "klbar": KLBAR, "cap": CAP,
        "NL": NL, "n_harm": len(harm), "n_ben": len(ben)}
os.makedirs(OUT, exist_ok=True)
json.dump(diag, open(os.path.join(OUT, "v10_diag.json"), "w"), indent=1)
print("V10MOE-OK edits", n_edits, "baked", json.dumps(diag["baked"]), "topconf", top)
