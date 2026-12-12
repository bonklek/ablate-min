"""wav2vec2_probe.py - rung-22 behavioral evidence (census family #3).
Wav2Vec2ForCTC on facebook/wav2vec2-base (361 MB, ungated). Loss is
CTC against fixed pseudo-labels; absolute magnitudes are meaningless
(random projector + synthetic audio) but BASE-vs-BAKED deltas on the
identical forward path are valid - family-internal doctrine, same as
the MLM rung. Directions come from the residual-space mean-activation
difference between two seeded synthetic audio families (the estimator
always lives in residual space, storage orientation never enters)."""
import benchlib as B
import torch
from transformers import Wav2Vec2ForCTC

MID = "facebook/wav2vec2-base"
NL, D = 12, 768
torch.manual_seed(1227)


def audio_fam(seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1.0, 16000)
    outs = []
    for k in range(4):
        f = 220.0 * (2 ** (k / 12.0)) + g.randn(1).item() * 40
        noise = g.randn(16000) * 0.05
        outs.append(0.7 * torch.sin(2 * 3.14159 * f * t) + noise)
    return torch.stack(outs)


A, Bw = audio_fam(11), audio_fam(42)
model = Wav2Vec2ForCTC.from_pretrained(MID).eval()
for p in model.parameters():
    p.requires_grad_(False)
res = B.SignatureResolver(model)
assert len(res.paths) == NL, len(res.paths)
assert all(len(v) == 2 for v in res.paths.values())
print(f"W2V-RESOLVER-OK NL {NL} writers/blk 2 d {D}", flush=True)

acts = {}


def mk_hook(i):
    def h(m, inp, out):
        acts.setdefault(i, []).append(out[0].detach().float().mean(dim=1))
    return h


hs = [model.encoder.layers[i].register_forward_hook(mk_hook(i)) for i in range(NL)]
with torch.no_grad():
    model(A)
    mA = {i: torch.cat(acts[i], 0).mean(0) for i in range(NL)}
    acts.clear()
    model(Bw)
    mB = {i: torch.cat(acts[i], 0).mean(0) for i in range(NL)}
for h in hs:
    h.remove()
dirs = {i: B.unit((mB[i] - mA[i]).cpu()) for i in range(NL)}

g = torch.Generator().manual_seed(7)
wave = torch.cat([A, Bw], 0)
T = wave.shape[1] // 320  # CTC frames (stride 320)
labels = torch.randint(1, 31, (8, max(1, T // 2)), generator=g)


def ctc(mdl, w):
    with torch.no_grad():
        return float(mdl(w, labels=labels).loss)


SD0 = {k: v.detach().clone() for k, v in model.state_dict().items()}


def baked(alpha):                    # always from PRISTINE weights: each
    sd = {k: v.clone() for k, v in SD0.items()}   # alpha is independent
    for L in range(NL):
        for p in res.paths[L]:
            res.apply_edit_multi(sd, p, dirs[L].unsqueeze(0), alpha)
    model.load_state_dict(sd)        # same instance; sd was cloned fresh
    return model


base = ctc(model, wave)
mk = ctc(baked(0.0), wave)
print(f"W2V-EDIT-PATH-IDEMPOTENT {abs(mk - base) < 1e-3} (a=0 rerun diff "
      f"{round(abs(mk - base), 6)})", flush=True)
for a in (0.5, 1.0):
    d = ctc(baked(a), wave) - base
    print(f"W2V-DELTA a={a} dctc {d:+.5f}",
          "BAKE-FIRED" if abs(d) > 1e-3 else "BAKE-PASSIVE", flush=True)
print("W2V-PROBE-DONE", flush=True)
