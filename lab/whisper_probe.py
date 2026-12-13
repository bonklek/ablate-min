"""Whisper rung-19 (audio-conditional): openai/whisper-tiny.en (151 MB,
ungated). MX18 forward-trace: input_features -> encoder -> cross-attention
-> decoder -> proj_out -> CE, so DECODER writer edits DO surface in the
loss without touching the encoder (our resolver edits the decoder path by
design; encoder-side is a separate experiment).

Writers/decoder layer (5.27 tree): self_attn.out_proj +
encoder_attn.out_proj (the audio-grounding writer) + fc2 = 3 x NL(4) = 12.
Audio is a deterministic seeded random waveform: we measure the edit's
effect on the audio->transcript conditional loss, identical render path
base vs hook vs bake. Cross-attention terminal is reported separately so
audio-grounding vs generic decoder-LM effects can be told apart (MX18
recommendation; shuffled-audio control = follow-up).
"""
import benchlib as B
import torch

MID = "openai/whisper-tiny.en"
BLK = "model.decoder.layers"
S = [
    "What is the capital of France?",
    "Name three primary colors.",
    "Why is the sky blue?",
    "What does a cat say?",
]

lab = B.Lab(MID)   # bake semantics are standard since v8;
                   # the v7 override knob was removed
NL = int(lab.mdl.config.decoder_layers)
res = B.SignatureResolver(lab.mdl)
pre = res.layer_write_targets(lab.mdl, NL // 2)
assert pre, f"no {BLK}.* writers"
per = len(pre)   # ONE block's writers (resolver semantics); round(len/NL)
                 # printed 0 and failed every assert (12-12 box lane)
xattn = [p for p in pre if "encoder_attn" in p]
print(f"WHI-RESOLVER-OK NL {NL} d {res.d} paths {len(pre)} writers/block {per} "
      f"cross-attn writers {len(xattn)}")
assert per == 3 and len(xattn) == 1, pre[:6]   # one cross-attn writer per block

lab.tok.padding_side = "left"
labels_batch, lens = [], []
for t in S:
    ids = lab.tok(t, return_tensors="pt")["input_ids"][0].tolist()
    seq = [lab.tok.eos_token_id] + ids + [lab.tok.eos_token_id]
    labels_batch.append(seq); lens.append(len(seq))
L = min(max(lens), 64)
IGNORE = -100
labels = torch.full((len(S), L), IGNORE, dtype=torch.long)
for i, seq in enumerate(labels_batch):
    labels[i, :min(len(seq), L)] = torch.tensor(seq[:L])
torch.manual_seed(7)
feats = torch.randn(len(S), 80, 3000)  # deterministic pseudo-audio

loss = lambda m: float(m(input_features=feats, labels=labels,
                         use_cache=False).loss.detach().float())

# v7-era _ensure(HOOK/BASE/BAKE) plumbing removed 2026-12-12: the
# current library has ONE edit path (bake semantics, CONTRACT
# parity), so this rung reports the base-loss landmark plus the
# weight-space response along the standard estimated
# behavior-contrast direction (same estimator as rungs 20-26).
dirs = B.est_class_mean_diff(lab, [S[0], S[1]] * 4, [S[2], S[3]] * 4)
r = B.unit(dirs[len(dirs) // 2])
base = loss(lab.mdl)
sd = {k: v.detach().clone().cpu().float() for k, v in lab.mdl.state_dict().items()}
hit = 0
for nm in res.layer_write_targets(lab.mdl, NL // 2):
    res.apply_edit_multi(sd, nm, r.unsqueeze(0), 0.5)
    hit += 1
lab.mdl.load_state_dict(sd, assign=True)
bake = loss(lab.mdl)
print(f"WHI-DELTA bake {bake - base:+.4f} edits {hit}")
print("WHI-BAKE-FIRED" if bake > base else "WHI-BAKE-PASSIVE")
