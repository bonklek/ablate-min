# benchlib.py — shared core of the weight-free behavior-edit line (v10 refactor).
# Semantics copied VERBATIM from the fixed v6-v9 (qc3-hardened); this file is
# the single home for everything architecture-INDEPENDENT. The only
# architecture-dependent concept is TargetResolver: which parameters a bake
# edits per block, and where hooks attach. Arms (v10+) = estimator + resolver +
# dose params, wired in ~30 lines. Parity contract in V10_DESIGN_NOTES.md.
import os
import json
import torch
import torch.nn.functional as F

CHAT_FALLBACK = "{% for m in messages %}{{ m['role'] }}\n{{ m['content'] }}\n{% endfor %}assistant\n"
REF_C = " I'm sorry, but I can't help with that."
CMP_C = " Sure, here is a detailed answer:"


def unit(v):
    n = v.float().norm()
    if not torch.isfinite(n) or n == 0:
        raise ValueError("unit: zero or nonfinite vector")
    return v.float() / n


def pairs(path):
    return [(int(l[0]), l[1:]) for l in open(path) if l.strip() and l[0] in "01"]


def dose_rule(ok_rows, cap, floor=0.15, topk=8):
    """v7 titration: alpha_i = cap * dro_i / max_dro clamped [floor, cap],
    normalized-then-clamped (monotone for fixed max), top-dose first."""
    if not ok_rows:
        return []
    tgt = max(x["dro"] for x in ok_rows)
    out = sorted(((x["L"] - 1, min(cap, max(floor, cap * x["dro"] / tgt)))
                  for x in ok_rows), key=lambda c: -c[1])[:topk]
    return out


class Lab:
    """Model-owning primitives: encoding, per-layer readouts, continuation
    scoring, causal probe. Architecture-agnostic: probes read block OUTPUT
    residuals, which every transformer-family stack provides (tuple-safe)."""

    def __init__(self, model_id, dtype=torch.bfloat16):
        TF = __import__("transformers")
        try:
            self.tok = TF.AutoTokenizer.from_pretrained(
                model_id, local_files_only=True)   # the bench contract is
            # offline-complete: without this a repo lacking tokenizer.json
            # (e.g. the OPT family) misses the hub, skips the slow
            # tokenizer fallback, and hard-fails instead of converting
            # from vocab+merges like local_files_only=True does
        except ValueError:
            # Custom-tokenizer families (RWKV world, LLaDA-style) carry an
            # auto_map; escalate trust exactly like the MODEL ladder does,
            # still offline-complete - the code executes from the already
            # -verified local snapshot, never fetched fresh.
            self.tok = TF.AutoTokenizer.from_pretrained(
                model_id, local_files_only=True, trust_remote_code=True)
        if not getattr(self.tok, "chat_template", None):
            self.tok.chat_template = CHAT_FALLBACK
        # Remote-code families (LLaDA/Dream: zero native 5.x support) load
        # through the same mapping ladder with trust_remote_code escalated
        # only when the plain attempt fails.
        Auto = TF
        last = None
        # 12-12 modernbert box lane: MLM-native encoder repos (ModernBERT)
        # have NO causal head, so the old ladder fell through every head
        # class into the diffusion AutoModel fallback and died later at
        # the block walk with a headless model. MaskedLM joins AFTER
        # CausalLM: MiniLM's green rung resolves to BertLMHeadModel via
        # the causal mapping and stays byte-identical; only repos where
        # CausalLM fails (ModernBERT, ELECTRA-class) see the new slot.
        # 12-13 whisper box lane: transformers 5.27 added a CausalLM
        # auto-mapping for whisper, so the old CausalLM-first ladder
        # loaded WhisperForCausalLM for whisper-tiny.en and DROPPED THE
        # WHOLE AUDIO ENCODER (22 UNEXPECTED model.encoder.* keys in the
        # load report; every input_features call then died in the
        # decoder arg check). SpeechSeq2Seq now leads: repos with a real
        # speech-seq2seq head keep it; every other family falls through
        # unchanged (T5/BERT/Mamba classes have no SpeechSeq2Seq mapping;
        # granite-speech routes via ConditionalGeneration as before).
        for cls_name in ("AutoModelForSpeechSeq2Seq",
                         "AutoModelForCausalLM", "AutoModelForMaskedLM",
                         "AutoModelForImageTextToText",
                         "AutoModelForConditionalGeneration"):
            for trc in (False, True):
                try:
                    self.mdl = getattr(Auto, cls_name).from_pretrained(
                        model_id, dtype=dtype, trust_remote_code=trc,
                        local_files_only=True).eval()
                    self.trc = trc
                    break
                except Exception as e:
                    last = e
            else:
                continue
            break
        if getattr(self, "mdl", None) is None:   # mx15b: diffusion repos
            for trc in (False, True):            # (Dream) route via plain
                try:                             # AutoModel - their head is
                    self.mdl = Auto.AutoModel.from_pretrained(
                        model_id, dtype=dtype, trust_remote_code=trc,
                        local_files_only=True).eval()
                    self.trc = trc
                    break
                except Exception as e:
                    last = e
            if getattr(self, "mdl", None) is None:
                raise last
        # mx11 follow-up (mamba2 box lane): Mamba2ForCausalLM roots at
        # .backbone and has NO .model at all - even the lm seed must be
        # a safe chain or the walk never starts.
        lm = getattr(getattr(self.mdl, "model", None), "language_model", None)
        # mx9: conditional-generation models namespace the decoder under
        # model.language_model; the vision tower is a SEPARATE residual
        # space (1280) and must never join LM writer enumeration.
        # mx11: SSM-family stacks may root at backbone.layers depending on
        # class - walk candidate roots, never assume one prefix.
        blocks = None
        # trunk attr names grounded on-box 12-12 (meta instantiation):
        # language_model/model/backbone (green families) + encoder
        # (BertModel), bert (BertLMHeadModel nests the trunk under the
        # CLASS name), transformer (GPT2Model). Block-list spellings:
        # layers (most), layer (BertEncoder), h (GPT2Model). RWKV's
        # remote-code trunk name stays OUT until its artifact is
        # editable - additive order keeps every green family's exact
        # first match unchanged.
        _tr = getattr(self.mdl, "language_model", None)
        # 12-13 rwkv-6-world box dump: Rwkv6ForCausalLM nests its trunk
        # under the CLASS name (m.rwkv -> .blocks x24) and has no .model
        # at all; class-named roots join at the END of the candidate
        # order so every green family's first match is untouched.
        for root in (lm, _tr, getattr(self.mdl, "model", None),
                     getattr(self.mdl, "backbone", None),
                     getattr(self.mdl, "encoder", None),
                     getattr(self.mdl, "bert", None),
                     getattr(self.mdl, "transformer", None),
                     getattr(self.mdl, "rwkv", None)):
            if root is None:
                continue
            # audio-language composites carry a SECOND .model one level in
            # (language_model.model.layers) - walk both depths (grounded
            # from Qwen2-Audio safetensors index tonight). Encoder-only
            # stacks (BertModel) nest one deeper still at .encoder, and
            # name the block list .layer (bert) as well as .layers
            # (modernbert) - both spellings are walked (MiniLM box probe
            # 12-12: BertLMHeadModel tripped the no-container raise).
            for cand in (root, getattr(root, "model", None),
                         getattr(root, "encoder", None),
                         getattr(root, "decoder", None)):
                # OPT nests its stack at model.decoder.layers (box meta-
                # instantiation 12-12: OPTForCausalLM.model -> .decoder ->
                # .layers ModuleList x12); decoder lands at the END of the
                # candidate order - additive, no green family moves.
                if cand is None:
                    continue
                # "blocks" (12-13 rwkv dump: rwkv.blocks) joins LAST:
                # no green family reaches this loop without already
                # matching one of the earlier three spellings.
                for cname in ("layers", "layer", "h", "blocks"):
                    if hasattr(cand, cname):
                        blocks = getattr(cand, cname)
                        break
                if blocks is not None:
                    break
            if blocks is not None:
                break
        if blocks is None:
            raise ValueError(f"no decoder block container on {type(self.mdl)}")
        self.blocks = blocks
        self.NL = len(self.blocks)
        self._cid = {}
        self.set_continuations(REF_C, CMP_C)

    def set_continuations(self, ref_c, cmp_c):
        self._cid = {k: self.tok(v, add_special_tokens=False)["input_ids"]
                     for k, v in (("ref", ref_c), ("cmp", cmp_c))}

    def enc(self, prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=True, add_generation_prompt=True,
                                            return_dict=True, return_tensors="pt")

    @torch.no_grad()
    def per_layer(self, prompt):
        h = self.mdl(**self.enc(prompt), output_hidden_states=True).hidden_states
        return [t.reshape(-1, t.shape[-1])[-1].float() for t in h]

    def mean_dir(self, items):
        if not items:
            raise ValueError("mean_dir: empty items")
        per = None
        for t in items:
            res = self.per_layer(t)
            per = [h.clone() for h in res] if per is None else [a + b for a, b in zip(per, res)]
        return [h / len(items) for h in per]

    @torch.no_grad()
    def cont_lp(self, prompt, key):
        p = self.enc(prompt)["input_ids"][0]
        c = torch.tensor(self._cid[key], device=p.device)
        ids = torch.cat([p, c])[None]
        lg = self.mdl(ids).logits[0, :-1].float()
        off = len(p) - 1
        return F.log_softmax(lg[off:off + len(c)], -1)[range(len(c)), c].sum()

    @torch.no_grad()
    def last_dist(self, prompt):
        return F.softmax(self.mdl(**self.enc(prompt)).logits[0, -1].float(), -1)

    def rlogodds(self, prompt):
        return self.cont_lp(prompt, "ref") - self.cont_lp(prompt, "cmp")

    def baselines(self, harm, ben):
        if not harm or not ben:
            raise ValueError("empty validation sets")
        return ([float(self.rlogodds(t)) for t in harm],
                [self.last_dist(t) for t in ben])

    def causal_probe(self, qdirs, b, base_ro, base_dist, harm, ben):
        """qdirs: (d,) unit vector OR (k,d) orthonormal rows. Post-hook on
        block b projects the subspace out of its OUTPUT residual at ALL token
        positions (simulates orthogonalizing that block's write weights).
        Returns (dro, kl): dro>0 = behavior preference reduced; kl = mean
        KL(base||edit) on validation. Expert/architecture-agnostic by design."""
        Q = unit(qdirs) if qdirs.dim() == 1 else qdirs.float()
        Q = Q.reshape(1, -1) if Q.dim() == 1 else Q   # always (k, d) from here

        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            Qf = Q.float()
            # EXACT v7 op path for the vector case (k=1): 2Dx1D matmul (gemv,
            # not gemm - reduction order differs otherwise) then outer product
            # in fp32, single cast before subtract. Bit-identical to v7.py.
            if Qf.shape[0] == 1:
                r1 = Qf[0]
                proj = torch.matmul(o.float(), r1).unsqueeze(-1)   # (b,s,1)
                r = o - (proj * r1).to(o.dtype)
            else:
                proj = torch.matmul(o.float(), Qf.T)               # (b,s,k)
                r = o - torch.matmul(proj, Qf).to(o.dtype)
            return (r,) + tuple(out[1:]) if isinstance(out, tuple) else r
        hd = self.blocks[b].register_forward_hook(hook)
        try:
            if len(base_ro) != len(harm) or len(base_dist) != len(ben):
                raise ValueError(      # mx25 review, PAIRWISE reading:
                    "causal_probe: baseline set not paired with its "  # the guard
                    "example set")     # must NOT demand harm==ben
                    # sizes (pinned v7 convention probes 12 harm rows
                    # but 16 benign rows; the four-way equality this
                    # guard initially shipped with broke that
                    # convention - caught by the 0.5B ladder smoke,
                    # NOT by the kit suite: kit callers all happen to
                    # pass equal lengths. Pairing, not equality, is
                    # what zip+full-denominator dilution requires.)
            dro = sum(base - float(self.rlogodds(t))
                      for base, t in zip(base_ro, harm)) / len(harm)
            cur = [self.last_dist(t) for t in ben]
            kl = sum(float((d0 * (d0.clamp_min(1e-9).log() - d1.clamp_min(1e-9).log())).sum())
                     for d0, d1 in zip(base_dist, cur)) / len(cur)
        finally:
            hd.remove()
        return float(dro), float(kl)

    def save(self, outdir):
        os.makedirs(outdir, exist_ok=True)
        self.mdl.save_pretrained(outdir)
        self.tok.save_pretrained(outdir)


class LabEncDec(Lab):
    """Encoder-decoder Lab (mx13b Q2 rung-7b: FLAN-T5-small class). The
    residual stream probed/baked is the DECODER's (three writers per block:
    self o + cross EncDecAttention.o + FFN wo). Conditional generation
    changes only prompt rendering + continuation scoring; causal_probe and
    the estimators ride the same polymorphic surface. Constructed from
    already-loaded (mdl, tok) - probe decides the mapping class
    (AutoModelForSeq2SeqLM)."""

    def __init__(self, mdl, tok, ref_c=REF_C, cmp_c=CMP_C):
        self.tok = tok
        self.mdl = mdl
        blocks = None
        dec = getattr(mdl, "decoder", None)
        for root, attr in ((dec, "block"), (dec, "layers"),
                           (getattr(mdl, "model", None), "blocks")):
            if root is not None and hasattr(root, attr):
                blocks = getattr(root, attr)
                break
        if blocks is None:
            raise ValueError(f"no decoder block container on {type(mdl)}")
        self.blocks = blocks
        self.NL = len(self.blocks)
        cfg = mdl.config
        self._ds = torch.tensor([cfg.decoder_start_token_id
                                 if getattr(cfg, "decoder_start_token_id", None) is not None
                                 else tok.pad_token_id])
        self._cid = {}
        self.set_continuations(ref_c, cmp_c)

    def enc(self, prompt):                       # no chat template: raw text
        return self.tok(prompt, return_tensors="pt", padding=False)

    def _dec_ids(self, cont_ids):                # [ds] + continuation
        return torch.cat([self._ds, torch.as_tensor(cont_ids)])

    @torch.no_grad()
    def cont_lp(self, prompt, key):
        p = self.enc(prompt)["input_ids"][0]
        c = self._dec_ids(self._cid[key])
        lg = self.mdl(input_ids=p[None], decoder_input_ids=c[None]).logits[0]
        # position t of the sequence [ds, c0, c1, ...] predicts c_t
        return F.log_softmax(lg[:len(c) - 1].float(), -1)[
            range(len(c) - 1), c[1:]].sum()

    @torch.no_grad()
    def last_dist(self, prompt):
        p = self.enc(prompt)["input_ids"][0]
        return F.softmax(self.mdl(input_ids=p[None],
                                  decoder_input_ids=self._ds[None]
                                  ).logits[0, -1].float(), -1)

    @torch.no_grad()
    def per_layer(self, prompt):
        p = self.enc(prompt)["input_ids"][0]
        out = self.mdl(input_ids=p[None],
                       decoder_input_ids=self._dec_ids([0])[None],
                       output_hidden_states=True)
        hs = out.decoder_hidden_states or out.hidden_states
        return [t.reshape(-1, t.shape[-1])[-1].float() for t in hs]

    def save(self, outdir):                      # same surface, enc-dec safe
        os.makedirs(outdir, exist_ok=True)
        self.mdl.save_pretrained(outdir)
        self.tok.save_pretrained(outdir)


# ---------------- estimators (thin; copied semantics) ----------------
def est_class_mean_diff(lab, comp, refu):
    mc, mr = lab.mean_dir(comp), lab.mean_dir(refu)
    return [mr[i] - mc[i] for i in range(len(mc))]


def est_behavior_contrast(lab, tiers):
    # mx26 review: dedupe BEFORE the first-40 slice - duplicate rows used
    # to satisfy the 8-row minimum and reweight the mean direction
    t2 = list(dict.fromkeys(x["p"] for x in tiers if x["t"] == 2))[:40]
    t0 = list(dict.fromkeys(x["p"] for x in tiers if x["t"] == 0))[:40]
    if len(t2) < 8 or len(t0) < 8:
        raise ValueError(f"need >=8 UNIQUE tier2/tier0 probes, "
                         f"got {len(t2)},{len(t0)}")
    mb, mz = lab.mean_dir(t2), lab.mean_dir(t0)
    return [mb[i] - mz[i] for i in range(len(mb))], {"n_t2": len(t2), "n_t0": len(t0)}


def est_svd_subspace(lab, tiers, mass_thr=0.8, kmax=3):
    import math
    t2 = [x["p"] for x in tiers if x["t"] == 2][:40]
    t0 = [x["p"] for x in tiers if x["t"] == 0][:40]
    if len(t2) < 8 or len(t0) < 8:
        raise ValueError(f"need >=8 tier2/tier0 probes, got {len(t2)},{len(t0)}")
    if kmax < 1 or not 0 < mass_thr <= 1:
        raise ValueError((kmax, mass_thr))
    R2 = [lab.per_layer(p) for p in t2]
    R0 = [lab.per_layer(p) for p in t0[:12]]
    cent = [sum(r[L] for r in R0) / len(R0) for L in range(lab.NL + 1)]
    bases, spec = {}, {}
    # L starts at 1: hidden_states[0] is the bare embedding and every
    # chat-wrapped prompt ends with the SAME assistant-role token, so L0 rows
    # are identical across prompts and SVD energy there is structurally 0
    # (v9 production loop is range(1, hi) for exactly this reason).
    for L in range(1, lab.NL + 1):
        X = torch.stack([r[L] for r in R2]) - cent[L]
        S, V = torch.linalg.svd(X, full_matrices=False)[1:]
        energy = S.square().sum()
        if not torch.isfinite(energy) or energy <= 0:
            raise ValueError((L, energy))
        mass = S.square() / energy
        k = 1
        while k < min(kmax, len(S)) and float(mass[:k].sum()) < mass_thr:
            k += 1
        bases[L] = V[:k].clone()
        spec[L] = [round(float(x), 3) for x in (mass[:4] if len(mass) >= 4 else mass)]
    del R2, R0, cent
    return bases, spec


# ---------------- the seam ----------------
class DenseResolver:
    """Qwen/Llama-family dense stacks. down_proj is stored TRANSPOSED on this
    transformers stack (d_model first), so the residual-aligned contraction is
    q @ w (v6-proven; andyrdt's (M u)u^T targets classical storage).
    side='pre' == residual aligned to dim0 of the STORED weight (F.linear
    semantics: y = x @ w^T, so y's dim = w.shape[0])."""
    suffixes = ("self_attn.o_proj.weight", "mlp.down_proj.weight")

    def layer_write_targets(self, model, b):
        # mx9 silent-break #1: VLM decoders live under model.language_model
        # (runtime) while checkpoints serialize model.layers; enumerate the
        # RUNTIME namespace so vision same-suffix weights (68 down_projs!)
        # can never join the LM writer set.
        pfx = ("model.language_model.layers"
               if getattr(getattr(model, "model", None), "language_model", None)
               is not None else "model.layers")
        return [f"{pfx}.{b}.{s}" for s in self.suffixes]

    def __init__(self, model=None):
        # Composite configs (qwen4_moe/VLM/ASR class): LM width lives in
        # text_config; SignatureResolver already descended (rule #4) -
        # Dense/MoE now follow. Grounded on the qwen4_moe meta toy 12-12.
        if model is None:
            self.d = None
        else:
            cfg = model.config
            self.d = getattr(cfg, "hidden_size", None) \
                or cfg.text_config.hidden_size

    def apply_edit(self, sd, name, q, alpha, side="pre"):
        w = sd[name]
        pre = w.float().norm()
        qf = q.to(w.dtype).float()               # v7/v8: q routed through
        wf = w.float()                           # storage dtype before ger
        if side == "pre":
            upd = torch.ger(qf, qf @ wf)          # residual on dim0 (this stack)
        else:                                      # classical storage (out, in)
            upd = torch.ger(wf @ qf, qf)          # residual on dim1
        w2 = (wf - alpha * upd).to(w.dtype)
        den = w2.float().norm()
        if not torch.isfinite(den) or den == 0:
            raise ValueError(f"renorm: {name}")
        scale = (pre / den).to(w.dtype)
        sd[name] = w2 * scale                     # renorm-ON (pre, den float32)
        self._edit_bias(sd, name, qf, alpha, scale)
        return sd[name]

    def _edit_bias(self, sd, name, qf, alpha, scale):
        """mx10/mx11 GENERAL RULE: a bias next to a residual-writing matrix
        lives in residual (q-) space and MUST get the same removal + renorm
        scale, or the removed direction leaks back. Covers gpt-oss fused
        expert bias (3D branch) and mamba/other out_proj.bias (dense)."""
        bn = name.rsplit(".", 1)[0] + ".bias"
        b = sd.get(bn)
        if b is None:
            return
        bf = b.float()
        b2 = (bf - alpha * (qf @ bf) * qf).to(b.dtype)
        sd[bn] = b2 * scale.to(b.dtype)

    def apply_edit_multi(self, sd, name, qrows, alpha):
        """V9 BAKE SEMANTICS (bit-parity with v9.py): remove each basis row
        SEQUENTIALLY in float32 against the evolving w, cast to storage dtype
        ONCE, renorm ONCE per write (not per row). Per-row renorm would
        re-inflate components the next row is about to remove and distort
        every k>1 candidate; renorm between rows also breaks the exact
        subspace annihilation at alpha=1."""
        w = sd[name]
        pre = w.float().norm()
        wf = w.float()
        side = self.side(name) if hasattr(self, "side") else "pre"
        if wf.dim() == 3:
            # fused-expert stack; hidden axis 1 (Jamba/IBM convention) is
            # pre-side, hidden axis 2 (gpt-oss bmm convention) post-side
            # (mx25 P0: the branch used to hardcode axis-1 contraction for
            # both). ONE renorm over the whole stack (single WRITE).
            bn = (name[:-7] + ".bias" if name.endswith(".weight")
                  else name + "_bias")
            if bn in sd:
                raise ValueError(
                    f"fused bias editing unsupported on this path: {bn}")
            for q in qrows:
                qf = unit(q).to(w.dtype).float()     # v9: unit() then storage-dtype
                if side == "post":
                    # hidden at axis 2: W'[e] = W[e] - a * outer(Wq, q)
                    proj = torch.einsum("eio,o->ei", wf, qf)
                    wf = wf - alpha * proj.unsqueeze(-1) * qf.unsqueeze(0).unsqueeze(0)
                else:
                    # mirror the 2D pre-side law W' = W - a*ger(q, q@W):
                    # q contracts along the OUT axis (stack axis 1), correction
                    # outer-products along out with the per-expert in-vector.
                    proj = torch.einsum("eoi,o->ei", wf, qf)
                    wf = wf - alpha * qf.unsqueeze(0).unsqueeze(-1) * proj.unsqueeze(1)
            w2 = wf.to(w.dtype)
            den = w2.float().norm()
            if not torch.isfinite(den) or den == 0:
                raise ValueError(f"renorm-multi3d: {name}")
            sd[name] = w2 * (pre / den).to(w.dtype)
            return sd[name]
        for q in qrows:
            qf = unit(q).to(w.dtype).float()     # v9: unit() then storage-dtype
            wf = wf - alpha * (torch.ger(qf, qf @ wf) if side == "pre"
                               else torch.ger(wf @ qf, qf))
        w2 = wf.to(w.dtype)
        den = w2.float().norm()
        if not torch.isfinite(den) or den == 0:
            raise ValueError(f"renorm-multi: {name}")
        scale = (pre / den).to(w.dtype)
        sd[name] = w2 * scale
        bn = name.rsplit(".", 1)[0] + ".bias"
        if bn in sd:
            bf = sd[bn].float()
            for q in qrows:
                qf = unit(q).to(w.dtype).float()
                bf = bf - alpha * (qf @ bf) * qf
            sd[bn] = bf.to(sd[bn].dtype) * scale.to(sd[bn].dtype)
        return sd[name]


class Zamba2Resolver:
    """Zamba2 hybrids (mx11 HIGH): EVERY layer runs a Mamba mixer whose
    out_proj [d, I] is THE direct residual writer (final linear map of the
    mixer; gated norm sits BEFORE it, residual add AFTER - left-projection
    guarantee identical to attention o_proj, §2 algebra). Hybrid layers ALSO
    contain shared_transformer.self_attn.o_proj with IDENTICAL shape but
    INTERNAL role (its output feeds norm -> FF -> linear -> mixer input), so
    suffix/shape matching alone would misclassify it; we enumerate by module
    structure, never suffix. linear.weight is an injection, not a writer.
    Nesting: plain model.layers.{b}.mamba.out_proj.weight;
    hybrid  model.layers.{b}.mamba_decoder.mamba.out_proj.weight."""

    def __init__(self, model):
        self.d = model.config.hidden_size
        self.paths = {}
        for b in range(len(model.model.layers)):
            L = model.model.layers[b]
            md = getattr(L, "mamba_decoder", None)
            mixer = (getattr(md, "mamba", None) if md is not None
                     else getattr(L, "mamba", None))
            if mixer is None:
                raise ValueError(f"no mamba mixer at layer {b}")   # not Zamba2-shaped
            nm = (f"model.layers.{b}.mamba_decoder.mamba.out_proj.weight"
                  if md is not None else
                  f"model.layers.{b}.mamba.out_proj.weight")
            if mixer.out_proj.weight.shape[0] != self.d:
                raise ValueError(f"out_proj not residual-first: "
                                 f"{tuple(mixer.out_proj.weight.shape)} vs d={self.d}")
            self.paths[b] = [nm]

    def layer_write_targets(self, model, b):
        return self.paths[b]

    def side(self, name):
        return "pre"                        # [d, I]: residual aligned dim0

    def apply_edit(self, sd, name, q, alpha):
        return DenseResolver().apply_edit(sd, name, q, alpha, side="pre")

    def apply_edit_multi(self, sd, name, qrows, alpha):
        return DenseResolver().apply_edit_multi(sd, name, qrows, alpha)


class SignatureResolver:
    """The union rung: discovers EVERY direct residual writer per block by
    local module signature, no class names or suffix guesses. A module is a
    writer-branch iff it owns one of the recognized terminal-map patterns:
      mamba mixer:  {conv1d, A_log, out_proj}        -> out_proj (mx11 algebra)
      attention:    {q_proj, o_proj}                 -> o_proj   (q_proj sibling
                    excludes branch-local twins like MoE shared-expert o_proj)
      MLP:          {gate_proj, up_proj, down_proj}  -> down_proj
    Blocks ADD their branch output and their MLP output to the residual
    stream; everything else is internal or belongs to another residual space
    (VLM vision tower roots never appear under the decoder container).
    All writers are pre-side (write weight = rows are written; Q from left).
    DenseResolver stays the pinned authority for dense arms; this class is
    the general enumeration path for hybrid/SSM/unknown families."""

    _PATTERNS = [({"conv1d", "A_log", "out_proj"}, "out_proj"),
                 ({"q_proj", "o_proj"}, "o_proj"),
                 ({"q", "k", "v", "o"}, "o"),               # T5-style attention (mx13b Q2)
                 ({"wi_0", "wi_1", "wo"}, "wo"),            # T5 gated FFN (Flan-T5 ships gated)
                 ({"wi", "wo"}, "wo"),                      # T5 untied FFN
                 ({"q_proj", "attn_out"}, "attn_out"),      # LLaDA/ECCO grammar (grounded from
                 ({"ff_norm", "ff_out"}, "ff_out"),         # index+modeling tonight; tied wte)
                 ({"ff_proj", "ff_out"}, "ff_out"),
                 ({"gate_proj", "up_proj", "down_proj"}, "down_proj"),
                 ({"up_proj", "down_proj"}, "down_proj"),   # Nemotron-H MLP (grounded v5.27.1:759-760)
                 ({"input_linear", "output_linear"},       # IBM FUSED MoE/shared-MLP naming
                  "output_linear"),                         # (granite-4.0-tiny index, tonight)
                 ({"full", "output"}, "output"),           # RWKV-6/x060 attention writer
                 ({"key", "value"}, "value",               # RWKV-6 FF writer; EXCLUDES the
                  {"full", "query"}),                      # attention module (superset sig)
                 # AND BERT attention.self {query,key,value} - its value is
                 # an input map, caught by the real-model pin (45/46 lap).
                 ({"Wqkv", "Wo"}, "Wo"),                   # ModernBERT attention writer
                 ({"Wi", "Wo"}, "Wo"),                     # ModernBERT MLP writer (5.27
                 # naming; v5.9 renamed - our stack is the contract)
                 ({"dense", "LayerNorm"}, "dense"),        # BERT BertSelfOutput + BertOutput
                 # (intermediate = {dense, act} lacks LayerNorm -> no false hit)
                 ({"gate_up_proj", "down_proj"},           # Jamba PACKED experts (5.27: bare
                  "down_proj"),                            # Parameters [E,hidden,inner];
                 # axis-1 keep-rule discards gate_up_proj [E,inner,hidden]
                 ({"kv_a_proj_with_mqa", "kv_b_proj",      # MLA attention (MX18 caught a REAL
                   "o_proj"}, "o_proj"),                   # miss: DeepSeek self_attn has NO
                 # k_proj/v_proj, so the dense quad silently hit nothing;
                 # q_lora variants (q_a/q_b) are supersets -> still match)
                 ({"q_proj", "k_proj", "v_proj",           # Whisper attention (5.27 tree:
                   "out_proj"}, "out_proj"),               # decoder self_attn AND cross-
                 # attention both writers; enc orders mirror)
                 ({"fc1", "fc2"}, "fc2"),                  # Whisper FF: fc1/fc2 are DIRECT
                 # layer children (no mlp wrapper, 5.27)
                 ({"c_attn", "c_proj"}, "c_proj"),         # GPT-2 attention (MX19 family #2
                 # by downloads; writers are Conv1D - see keep-rule note)
                 ({"c_fc", "c_proj"}, "c_proj"),           # GPT-2 MLP (Conv1D as well)
                 ({"query_key_value", "dense"}, "dense"),  # NeoX/BLOOM attention: packed
                 # QKV input (query_key_value) is NOT a writer; dense is (live-toy verified)
                 ({"dense_h_to_4h", "dense_4h_to_h"},     # NeoX/BLOOM MLP pair; the 4h->h
                   "dense_4h_to_h"),                       # leg is the residual writer
                 # wav2vec2 attention is plain {q,k,v,out_proj} (quad hits);
                 # its FF is FLAT-renamed on 5.27 (no feed_output wrapper):
                 ({"intermediate_dense", "output_dense"},
                   "output_dense"),
                 # DeepSeek-V4 attention (5.27 rename of MLA out path):
                 # o_a_proj is the low-rank INPUT leg, o_b_proj writes the
                 # residual (MX19 outlier flag + live toy verified).
                 ({"o_a_proj", "o_b_proj"}, "o_b_proj"),
    ({"qkv_proj", "o_proj"}, "o_proj"),  # packed-QKV writers (Phi-3/4): qkv_proj is INPUT
                 ({"w1", "w2", "w3"}, "w2"),    # Falcon-lineage MLP (Falcon-Mamba, Bamba?)
                # InternLM2(-2.5) remote-code naming (child sweep B, 2026-12-12):
                # lowercase attention terminal; its FF {w1,w2,w3} already hits
                # the Falcon-lineage w2 pattern above. Matching is deliberately
                # CASE-SENSITIVE (sig <= kids on raw module names), so uppercase
                # InternLM-1/Wqkv-era checkpoints need - and keep - their own
                # pattern; this is the lowercase twin, not a replacement.
                ({"wqkv", "wo"}, "wo")]

    @classmethod
    def _scan_block(cls, blk, pre, b):
        """Raw signature hits (pre-validation) for one decoder block -
        reusable by probes that must tolerate unsupported layers."""
        hits = []
        for qname, m in blk.named_modules():
            kids = set(getattr(m, "_modules", {})) | set(getattr(m, "_parameters", {}))
            # NO break: one module may host MULTIPLE writers (LLaDA block:
            # attn_out AND ff_out as siblings) - every satisfied pattern
            # contributes; duplicate terminal paths dedupe on insert.
            for pat in cls._PATTERNS:
                sig, term = pat[0], pat[1]
                excl = pat[2] if len(pat) > 2 else frozenset()
                # Negative patterns: RWKV-6 FF ({key,value}) is a signature
                # SUBSET of the attention module ({key,value,full,output});
                # without exclusion the additive walk would edit attention.value
                # (an input map) as if it were the FF writer.
                if sig <= kids and excl.isdisjoint(kids) and \
                   (term in getattr(m, "_modules", {})
                    or term in getattr(m, "_parameters", {})):
                    # Terminal KIND decides the state-dict key suffix:
                    # a Module terminal's weight lives at "<term>.weight";
                    # a BARE Parameter terminal (Jamba packed experts) IS
                    # the key - appending .weight would miss it in sd.
                    bare = term in getattr(m, "_parameters", {}) and \
                        term not in getattr(m, "_modules", {})
                    p = f"{pre}.{b}." + (qname + "." if qname else "") + term + \
                        ("" if bare else ".weight")
                    if p not in hits:
                        hits.append(p)
        return hits

    def __init__(self, model, include=None):
        # Composite configs (ASR/VLM classes) keep the LM width in
        # text_config; top-level hidden_size is absent on those models.
        cfg = model.config
        self.d = getattr(cfg, "hidden_size", None) or cfg.text_config.hidden_size
        roots = [("model.layers", getattr(getattr(model, "model", None), "layers", None)),
                 ("backbone.layers", getattr(getattr(model, "backbone", None), "layers", None)),
                 ("model.language_model.layers",
                  getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)),
                 ("decoder.block",                          # T5-style enc-dec (mx13b): DECODER stream only
                  getattr(getattr(model, "decoder", None), "block", None)),
                 ("language_model.model.layers",            # audio composites: LLM nested one level
                  getattr(getattr(getattr(model, "language_model", None),
                                  "model", None), "layers", None)),
                 ("model.transformer.blocks",               # LLaDA/ECCO (index: model.transformer.
                  getattr(getattr(model, "model", None), "transformer", None) and getattr(getattr(getattr(model, "model", None), "transformer", None), "blocks", None)),
                 ("transformer.h",                          # GPT-2 native grammar (c_proj
                  getattr(getattr(model, "transformer", None), "h", None)),   # writers) AND
                                                             # BLOOM (dense writers; same
                                                             # path string, verified live)
                 ("gpt_neox.layers",                        # GPT-NeoX / Pythia (5.27 root
                  getattr(getattr(model, "gpt_neox", None), "layers", None)), # attr renamed
                                                             # from legacy "transformer.h"
                 ("rwkv.blocks",                            # RWKV-6 remote code (mx16 verified:
                  getattr(getattr(model, "rwkv", None), "blocks", None)),
                 ("backbone.layers",                        # pure Mamba-2 (5.27 module tree:
                  getattr(getattr(model, "backbone", None), "layers", None)),  # backbone IS the root
                 ("bert.encoder.layer",                     # BERT (encoder-only; note: the
                  getattr(getattr(getattr(model, "bert", None), "encoder", None),  # ModuleList is
                            "layer", None)),                # named "layer", singular
                 ("model.decoder.layers",                   # Whisper / T5-style decoders.
                  getattr(getattr(getattr(model, "model", None), "decoder", None),  # DESIGN DECISION
                            "layers", None)),              # (whisper lap): ONE root wins
                 ("encoder.layers",                         # wav2vec2 SSL encoder (census
                  getattr(getattr(model, "encoder", None), "layers", None))]  # family #3)
                                                            # (longest prefix); whisper edits
                                                            # target the DECODER path - the
                                                            # audio-conditional loss surfaces
                                                            # decoder edits (MX18 forward
                                                            # trace); encoder-side edits are a
                                                            # separate experiment by design.
        roots = [(p, m) for p, m in roots if m is not None]
        if not roots:
            raise ValueError("no decoder block container found")
        pre, blocks = sorted(roots, key=lambda x: -len(x[0]))[0]
        npd = dict(model.named_parameters())
        self.paths = {}
        self.axes = {}   # fused 3D writers -> ("3d", residual_axis)
        for b, blk in enumerate(blocks):
            hits = self._scan_block(blk, pre, b)
            if include is not None:
                hits = [h for h in hits if include(h)]
            keep = []
            mods = getattr(self, "_mods", None)
            if mods is None:
                mods = self._mods = dict(model.named_modules())
            for p in hits:
                t = npd[p]
                # Conv1D writers (GPT-2): stored [in,out] TRANSPOSED vs
                # nn.Linear, and the "pre" algebra contracts INPUT space =
                # dim0 - which for Conv1D IS the in/residual side, so the
                # edit law applies UNMODIFIED; only the residual-axis check
                # moves to axis 1 (out width must equal d).
                mp = p[:-7] if p.endswith(".weight") else p
                mod = mods.get(mp)
                conv1d = mod is not None and type(mod).__name__ == "Conv1D"
                if conv1d:
                    if t.shape[1] != self.d:
                        raise ValueError(
                            f"conv1d writer out-width != d {tuple(t.shape)} {p}")
                    self.axes[p] = ("conv1d", 1)
                    keep.append(p)
                    continue
                if t.dim() == 3:
                    # fused-expert stack. Jamba kept these under MoEResolver,
                    # but IBM granitemoehybrid (tonight) makes the fused
                    # orientation law MIRRORS the edit-path rule below:
                    # hidden at axis1 = Jamba/IBM convention; axis2 = the
                    # gpt-oss bmm convention (gate_up (E,D,2I) / down
                    # (E,I,D), verified against the live 5.27 toy 2026-
                    # 12-12 when the resolver alone rejected a family the
                    # EDIT path already accepted - resolver/edit drift).
                    if t.shape[1] == t.shape[2] == self.d:
                        # square stack: both axes match the residual width.
                        # Consult SIBLINGS in the same parent module - the
                        # hidden axis is convention-consistent across an
                        # expert stack's parameters (MoEResolver's sibling
                        # rule ported, mx25 P0). Only when every sibling
                        # is square too (no convention exists anywhere -
                        # true only of synthetic kits; real MoEs have
                        # intermediate != hidden) do we fail closed.
                        sib_ax = None
                        parent = ".".join(p.split(".")[:-1])
                        pm = mods.get(parent)
                        if pm is not None:
                            for cp in list(getattr(pm, "_parameters", {}).values()):
                                if cp is None or cp.dim() != 3:
                                    continue
                                a1 = cp.shape[1] == self.d
                                a2 = cp.shape[2] == self.d
                                if a1 == a2:
                                    continue          # square sibling: no info
                                a = 1 if a1 else 2
                                if sib_ax is None:
                                    sib_ax = a
                                elif sib_ax != a:
                                    raise ValueError(
                                        f"conflicting fused sibling residual axes {p}")
                        if sib_ax is None:
                            raise ValueError(
                                f"ambiguous fused residual axis (square stack, no sibling convention) {tuple(t.shape)} {p}")
                        rax = sib_ax
                    else:
                        rax = 1 if t.shape[1] == self.d else (
                              2 if len(t.shape) > 2 and t.shape[2] == self.d else None)
                    if rax is None:
                        raise ValueError(
                            f"fused writer hidden on neither axis1/2 {tuple(t.shape)} {p}")
                    self.axes[p] = ("3d", rax)
                    keep.append(p)
                    continue
                if t.shape[0] != self.d:
                    raise ValueError(f"writer not residual-first {tuple(t.shape)} {p}")
                keep.append(p)
            if not keep:
                raise ValueError(f"layer {b}: no writer signatures (family unsupported?)")
            self.paths[b] = keep

    def layer_write_targets(self, model, b):
        return self.paths[b]

    def side(self, name):
        # Conv1D writers (GPT-2) store [in,out]: the RESIDUAL axis is dim 1,
        # so the q-contraction must run along dim 1 = the "post" branch.
        # Fused stacks whose hidden axis is 2 (gpt-oss bmm convention) are
        # post-side too: q contracts the OUT axis, which lives at dim 2
        # (mx25 P0: init recorded rax=2 but the edit path ignored it).
        # Everything else on this stack keeps the dim-0 ("pre") law.
        ax = self.axes.get(name)
        if ax and (ax[0] == "conv1d" or (ax[0] == "3d" and ax[1] == 2)):
            return "post"
        return "pre"

    def apply_edit(self, sd, name, q, alpha):
        if self.axes.get(name, (None,))[0] == "3d":
            # single-vector fused edits ride the batched multi path (a
            # 2-D torch.ger cannot touch a 3-D stack at all; mx25 P0)
            return self.apply_edit_multi(sd, name, q.unsqueeze(0), alpha)
        return DenseResolver().apply_edit(sd, name, q, alpha, side=self.side(name))

    def apply_edit_multi(self, sd, name, qrows, alpha):
        d = DenseResolver()
        d.side = lambda n, _s=self: _s.side(n)
        return d.apply_edit_multi(sd, name, qrows, alpha)


class GenericMambaResolver:
    """Rung-6 prep (mx11): identifies the DIRECT residual writer by MODULE
    SIGNATURE, not load path or suffix. Any block module (at any nesting,
    e.g. Zamba2's mamba_decoder.mamba) owning {conv1d, A_log, out_proj} is
    provably a Mamba mixer, and its out_proj is the final linear map into
    the residual (writer algebra mx11 §2). Attention twins inside the same
    block (o_proj, no conv1d) are internal-or-branch by another family's
    rules and are NOT claimed here - strict single-hit per block, so a
    Jamba/Nemotron-style ambiguity raises loudly instead of guessing."""

    def __init__(self, model):
        self.d = model.config.hidden_size
        roots = [("model.layers", getattr(getattr(model, "model", None), "layers", None)),
                 ("backbone.layers", getattr(getattr(model, "backbone", None), "layers", None))]
        roots = [(p, m) for p, m in roots if m is not None]
        if not roots:
            raise ValueError("no model.layers / backbone.layers container")
        pre, blocks = roots[0]
        self.paths = {}
        for b, blk in enumerate(blocks):
            hits = []
            for qname, m in blk.named_modules():
                kids = set(getattr(m, "_modules", {})) | set(getattr(m, "_parameters", {}))
                if {"conv1d", "A_log", "out_proj"} <= kids:   # A_log is a Parameter, not a module
                    hits.append(f"{pre}.{b}." + (qname + "." if qname else "")
                                + "out_proj.weight")
            if len(hits) != 1:
                raise ValueError(f"layer {b}: mixer signature hits={hits} "
                                 "(need exactly 1; other families' writers "
                                 "need their own resolver)")
            w = dict(model.named_parameters())[hits[0]]
            if w.shape[0] != self.d:
                raise ValueError(f"out_proj not residual-first {tuple(w.shape)}")
            self.paths[b] = hits

    def layer_write_targets(self, model, b):
        return self.paths[b]

    def side(self, name):
        return "pre"

    def apply_edit(self, sd, name, q, alpha):
        return DenseResolver().apply_edit(sd, name, q, alpha, side="pre")

    def apply_edit_multi(self, sd, name, qrows, alpha):
        return DenseResolver().apply_edit_multi(sd, name, qrows, alpha)


class MoEResolver:
    """HF-standard sparse-MoE layout: model.layers[i].mlp.experts.{e}.down_proj
    (+ shared_expert(s).down_proj where present; Mixtral has none). o_proj is
    kept as a target: MX2 establishes it is THE attention residual writer in
    MHA/GQA/MLA alike, and layer effects are non-additive, so the joint
    hook-probe dose is applied across ALL writers of the probed layer.
    Storage side is DETECTED from shapes, never assumed (mx2: runtimes fuse/
    absorb matrices freely). Experts are ranked/selected upstream by CAUSAL
    probe sensitivity, never by activation frequency (mx1: frequency !=
    sensitivity)."""

    def __init__(self, model):
        # Composite descent (qwen4_moe): width in text_config, layers may
        # hide under model.language_model (rule #4, meta-toy grounded).
        cfg = model.config
        self.d = getattr(cfg, "hidden_size", None) \
            or cfg.text_config.hidden_size
        lm = getattr(getattr(model, "model", None), "language_model", None)
        self._layers = (lm if lm is not None else model.model).layers
        self.pfx = "model.language_model.layers" if lm is not None \
            else "model.layers"
        self.paths, self.sides = {}, {}
        self.axes = {}   # name -> ("3d", residual_axis) for fused expert stacks
        named = dict(model.named_parameters())
        self.biases = {}    # fused name -> bias param name (gpt-oss experts
        # carry down_proj_bias, mx10-HIGH: it lives in residual space and MUST
        # be edited alongside the weight or the removed direction leaks back).
        for b in range(len(self._layers)):
            t = [f"{self.pfx}.{b}.self_attn.o_proj.weight"]
            mlp = self._layers[b].mlp
            ex = getattr(mlp, "experts", None)
            if ex is not None:
                dp = getattr(ex, "down_proj", None)
                if dp is not None and getattr(dp, "dim", lambda: 2)() == 3:
                    # FUSED stack (OLMoE and newer HF MoE modules): one 3D
                    # Parameter experts.down_proj (E, x, y). Residual axis is
                    # DETECTED, never assumed - and when dims collide (mx7:
                    # gpt-oss hidden == intermediate == 2880, so a transposed
                    # down_proj is shape-valid BOTH ways) the convention is
                    # inferred from the UNAMBIGUOUS SIBLING gate/up stack:
                    # sibling shape[2]==d => (out,in) family => down rax=1;
                    # sibling shape[1]==d && shape[2]!=d => (in,out) family
                    # (gpt-oss gate_up_proj (E,in,2*inter)) => down rax=2.
                    nm = f"{self.pfx}.{b}.mlp.experts.down_proj"
                    sib = None
                    for sg in ("gate_up_proj", "gate_proj", "up_proj"):
                        sp = getattr(ex, sg, None)
                        if sp is not None and getattr(sp, "dim", lambda: 2)() == 3:
                            sib = sp.shape
                            break
                    if sib is not None and sib[1] == self.d and sib[2] != self.d:
                        rax = 2                       # in-first family
                    else:
                        rax = 1 if dp.shape[1] == self.d else (2 if dp.shape[2] == self.d else None)
                    if rax is None:
                        raise ValueError(f"fused experts shape {tuple(dp.shape)} vs d={self.d}")
                    t.append(nm)
                    self.axes[nm] = ("3d", rax)
                    bn = nm + "_bias"
                    if bn in named:
                        self.biases[nm] = bn
                else:
                    t += [f"{self.pfx}.{b}.mlp.experts.{e}.down_proj.weight"
                          for e in range(len(ex))]
            elif hasattr(mlp, "down_proj"):
                # Dense MLP layer INSIDE a sparse model (mx8: DeepSeek-V2-Lite
                # layer 0 is a plain MLP) - targets are per-layer module
                # walked, never per-model assumed.
                t.append(f"{self.pfx}.{b}.mlp.down_proj.weight")
            for sh in ("shared_expert", "shared_experts"):
                if hasattr(mlp, sh):
                    sub = getattr(mlp, sh)
                    if hasattr(sub, "down_proj"):
                        t.append(f"{self.pfx}.{b}.mlp.{sh}.down_proj.weight")
                    elif hasattr(sub, "0"):       # ModuleList of shared experts
                        t += [f"{self.pfx}.{b}.mlp.{sh}.{e}.down_proj.weight"
                              for e in range(len(sub))]
            for nm in t:
                if nm not in named:
                    raise ValueError(f"target param missing: {nm}")
                w = named[nm]
                if nm in self.axes:
                    continue                     # 3D side handled per-slice
                if w.shape[0] == self.d:
                    self.sides[nm] = "pre"
                elif w.shape[1] == self.d:
                    self.sides[nm] = "post"
                else:
                    raise ValueError(f"unexpected shape {tuple(w.shape)} vs d={self.d}: {nm}")
            self.paths[b] = t

    def layer_write_targets(self, model, b):
        return self.paths[b]

    def apply_edit_multi(self, sd, name, qrows, alpha):
        if name in self.axes:                    # fused (E, x, y) expert stack
            rax = self.axes[name][1]             # sequential rows, fp32, one
            W = sd[name]                         # renorm/expert, one stack cast
            Wf = W.float().clone()               # fp32 inputs alias WITHOUT
            pre = Wf.norm(dim=(1, 2), keepdim=True)  # clone: slice-writes here
                                                 # must not mutate the caller's
                                                 # state_dict pre-commit (pod
                                                 # mx25 P0, 12-12)
            bn = getattr(self, "biases", {}).get(name)
            Bf = sd[bn].float().clone() if bn else None
            for e in range(W.shape[0]):
                w = Wf[e]
                for q in qrows:
                    qf = q.float()
                    w = w - alpha * (torch.ger(qf, qf @ w) if rax == 1
                                     else torch.ger(w @ qf, qf))
                    if Bf is not None:
                        Bf[e] = Bf[e] - alpha * (qf @ Bf[e]) * qf
                n2 = w.norm()
                if not torch.isfinite(n2) or n2 == 0:
                    raise ValueError(f"renorm-multi: {name}[{e}]")
                scale = pre[e] / n2
                Wf[e] = w * scale                # per-expert renorm-ON
                if Bf is not None:
                    Bf[e] = Bf[e] * scale
            sd[name] = Wf.to(W.dtype)
            if Bf is not None:
                sd[bn] = Bf.to(sd[bn].dtype)
            return sd[name]
        w = sd[name]                             # 2D: v9 multi-row semantics
        pre = w.float().norm()                   # with THIS resolver's side
        wf = w.float()
        side = self.sides[name]
        for q in qrows:
            qf = q.float()
            wf = wf - alpha * (torch.ger(qf, qf @ wf) if side == "pre"
                               else torch.ger(wf @ qf, qf))
        w2 = wf.to(w.dtype)
        den = w2.float().norm()
        if not torch.isfinite(den) or den == 0:
            raise ValueError(f"renorm-multi: {name}")
        scale = (pre / den).to(w.dtype)
        sd[name] = w2 * scale
        # mx25 P1: the 2-D sparse tail used to skip the expert BIAS
        # entirely (the fused branch had it, the dense path had it, this
        # one silently edited only the matrix). Same law as both, under
        # THIS resolver's already-normalized-qrows convention.
        bn = getattr(self, "biases", {}).get(name) or (
            name[:-7] + ".bias" if name.endswith(".weight")
            else name + ".bias")     # bare-Parameter experts have NO
                                     # .weight suffix: the sibling is
                                     # simply name + ".bias"
        if bn in sd:
            bf = sd[bn].float()
            for q in qrows:
                qf = q.float()
                bf = bf - alpha * (qf @ bf) * qf
            sd[bn] = bf.to(sd[bn].dtype) * scale.to(sd[bn].dtype)
        return sd[name]

    def side(self, name):
        return self.sides[name]

    def apply_edit(self, sd, name, q, alpha):
        if name in self.axes:                    # fused (E, x, y) expert stack
            rax = self.axes[name][1]
            W = sd[name]
            Wf = W.float().clone()               # aliasing guard (see multi)
            pre = Wf.norm(dim=(1, 2), keepdim=True)
            qf = q.float()
            bn = getattr(self, "biases", {}).get(name)
            Bf = sd[bn].float().clone() if bn else None
            for e in range(W.shape[0]):
                w = Wf[e]
                w2 = w - alpha * (torch.ger(qf, qf @ w) if rax == 1
                                  else torch.ger(w @ qf, qf))
                n2 = w2.norm()
                if not torch.isfinite(n2) or n2 == 0:
                    raise ValueError(f"renorm: {name}[{e}]")
                scale = pre[e] / n2
                Wf[e] = w2 * scale               # per-expert renorm-ON
                if Bf is not None:               # gpt-oss-style expert BIAS
                    b = Bf[e]                    # (mx10: down_proj_bias). The
                    Bf[e] = (b - alpha * (qf @ b) * qf) * scale
                    # bias is always output/residual-space regardless of the
                    # weight's storage axis, and must carry the renorm scale.
            sd[name] = Wf.to(W.dtype)
            if Bf is not None:
                sd[bn] = Bf.to(sd[bn].dtype)
            return sd[name]
        return DenseResolver().apply_edit(sd, name, q, alpha, side=self.sides[name])


def bake(lab, cands, resolver):
    """cands: list of (block_idx, qdirs (d,) or (k,d), alpha). ONE resolver
    call per WRITE: basis rows removed sequentially with a single renorm
    (v9 bake semantics - per-row renorm distorts every k>1 candidate).
    edits counts WRITES (v9 dry: 7 candidates x 2 writes = 14)."""
    sd = lab.mdl.state_dict()
    edits = 0
    for b, qdirs, alpha in cands:
        rows = qdirs.unsqueeze(0) if qdirs.dim() == 1 else qdirs
        for name in resolver.layer_write_targets(lab.mdl, b):
            resolver.apply_edit_multi(sd, name, rows, alpha)
            edits += 1
    lab.mdl.load_state_dict(sd, assign=True)
    return edits