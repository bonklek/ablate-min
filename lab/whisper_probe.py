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
NL = int(lab.model.config.decoder_layers)
res = B.SignatureResolver(lab.model)
pre = [p for p in res.by_prefix(BLK)]
assert pre, f"no {BLK}.* writers"
per = round(len(pre) / NL)
xattn = [p for p in pre if "encoder_attn" in p]
print(f"WHI-RESOLVER-OK NL {NL} d {lab.d} paths {len(pre)} writers/block {per} "
      f"cross-attn writers {len(xattn)}")
assert per == 3 and len(xattn) == NL, pre[:6]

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

hook = loss(lab._ensure(B.HOOK)); base = loss(lab._ensure(B.BASE))
bake = loss(lab._ensure(B.BAKE))
lab.close()
print(f"WHI-DELTA hook {hook - base:+.4f} bake {bake - base:+.4f}")
print("WHI-BAKE-FIRED" if bake > base else "WHI-BAKE-PASSIVE")
