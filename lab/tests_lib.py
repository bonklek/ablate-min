# tests_lib.py — benchlib lane: resolvers + guards + probe-hook algebra on
# synthetic modules (seconds, no model weights). Ported discipline from the
# pod-authored tests_kit suite; vector-probe regression (matmul shape bug that
# killed the first dense smoke) is pinned here permanently.
import types
import pytest
import torch
import torch.nn as nn
import sys
sys.path.insert(0, ".")
import benchlib as B
from benchlib import SignatureResolver

D, I, E = 32, 64, 5


def _q():
    return B.unit(torch.randn(D))


# ---------------- primitives ----------------
def test_unit_zero_raises():
    with pytest.raises(ValueError):
        B.unit(torch.zeros(D))


def test_unit_nonfinite_raises():
    v = torch.ones(D)
    v[0] = float("inf")
    with pytest.raises(ValueError):
        B.unit(v)


def test_dose_rule_clamp_floor_cap_order():
    rows = [{"L": 3, "dro": 1.0}, {"L": 5, "dro": 0.4}, {"L": 9, "dro": 0.01},
            {"L": 2, "dro": -0.5}]
    out = B.dose_rule(rows, cap=0.75)
    assert out[0] == (2, 0.75)                     # block = L-1; sorted by dose
    doses = [a for _, a in out]
    assert all(0.15 <= a <= 0.75 for a in doses)
    assert doses == sorted(doses, reverse=True)
    assert B.dose_rule([], 0.75) == []


def test_dose_rule_topk():
    rows = [{"L": i, "dro": 1.0} for i in range(1, 15)]
    assert len(B.dose_rule(rows, 0.75)) == 8


# ---------------- dense resolver ----------------
def _parallel(u, v):
    return float((u @ v) / (u.norm() * v.norm() + 1e-12))


# Correct semantics with renorm-ON (production): the update removes the q-
# component, then the WHOLE matrix is rescaled so ||w|| is preserved. The
# rescale factor (pre/den) is internal and not externally observable (any
# renorm check ||wa||/||wb||==1 is tautological). The falsifiable invariant:
# renorm multiplies q-part and complement by the SAME factor, so the
# contraction shrink ratio must EQUAL the complement norm ratio; plus
# direction parallelism, net shrink, and total-norm preservation.
def _check_edit(w_after, w_before, q, alpha, side="pre"):
    lhs, rhs = (q @ w_after, q @ w_before) if side == "pre" else (w_after @ q, w_before @ q)
    assert _parallel(lhs, rhs) > 0.9999          # no new direction appeared
    r_dir = float(lhs.norm() / rhs.norm())
    perp_a = w_after - (torch.ger(q, lhs) if side == "pre" else torch.ger(lhs, q))
    perp_b = w_before - (torch.ger(q, rhs) if side == "pre" else torch.ger(rhs, q))
    r_perp = float(perp_a.norm() / perp_b.norm())
    # the falsifiable invariant: complement untouched by the update, then
    # BOTH parts rescaled by the same factor  =>  r_dir / r_perp == 1-alpha
    assert abs(r_dir / r_perp - (1.0 - alpha)) < 1e-4
    assert r_dir < 1.0 + 1e-3                    # never inflated beyond renorm
    assert abs(float(w_after.norm()) - float(w_before.norm())) / float(w_before.norm()) < 1e-3


def test_dense_pre_identity_and_renorm():
    w = torch.randn(D, I)          # this stack: residual on dim0
    sd = {"x": w.clone()}
    q, a = _q(), 0.5
    B.DenseResolver().apply_edit(sd, "x", q, a, side="pre")
    _check_edit(sd["x"].float(), w, q, a)


def test_dense_post_identity():
    w = torch.randn(I, D)          # classical storage: residual on dim1
    sd = {"x": w.clone()}
    q, a = _q(), 0.5
    B.DenseResolver().apply_edit(sd, "x", q, a, side="post")
    _check_edit(sd["x"].float() , w, q, a, side="post")


def test_dense_renorm_nonfinite_guard():
    w = torch.randn(D, I)
    w[0, 0] = float("nan")
    sd = {"x": w}
    with pytest.raises(ValueError):
        B.DenseResolver().apply_edit(sd, "x", _q(), 0.5)


def test_rank1_full_alpha_degenerate_and_rank1_half_exact():
    # DOCUMENTED degenerate path: rank-1 w at alpha=1 makes w2 pure fp noise
    # (q@q != 1 exactly), which renorm then inflates back to ||w|| - the
    # contraction survives at O(1). Harmless in production (real weights are
    # nowhere near rank-1 along q; alpha <= 0.75) but a resolver user must
    # know the den==0 raise almost NEVER fires - noise wins.
    q = _q()
    w = torch.ger(q, torch.randn(I))
    sd = {"x": w.clone()}
    B.DenseResolver().apply_edit(sd, "x", q, 1.0)
    assert abs(float(sd["x"].norm()) - float(w.norm())) / float(w.norm()) < 1e-3
    # alpha=0.5 on rank-1: renorm fully compensates the shrink (den = ||w||/2):
    sd = {"x": w.clone()}
    B.DenseResolver().apply_edit(sd, "x", q, 0.5)
    r_dir = float((q @ sd["x"].float()).norm() / (q @ w).norm())
    assert abs(r_dir - 1.0) < 1e-3


# ---------------- MoE resolver: synthetic stacks ----------------
class FakeCfg:
    hidden_size = D


def _expert_linear():
    m = nn.Module()
    m.down_proj = nn.Linear(I, D, bias=False)   # weight (D, I): PRE-side native
    return m


def _mlp_list():
    mlp = nn.Module()
    mlp.experts = nn.ModuleList([_expert_linear() for _ in range(E)])
    return mlp


def _mlp_fused():
    mlp = nn.Module()
    mlp.experts = nn.Module()
    mlp.experts.down_proj = nn.Parameter(torch.randn(E, I, D))  # residual axis 2
    return mlp


def _fake_model(mlp_maker, fused=False, nl=2):
    holder = nn.Module()
    holder.config = FakeCfg()
    holder.model = nn.Module()
    layers = []
    for _ in range(nl):
        blk = nn.Module()
        blk.self_attn = nn.Module()
        blk.self_attn.o_proj = nn.Linear(D, D, bias=False)
        blk.mlp = mlp_maker()
        layers.append(blk)
    holder.model.layers = nn.ModuleList(layers)
    return holder


def test_moe_resolver_modulelist_sides():
    m = _fake_model(_mlp_list)
    r = B.MoEResolver(m)
    t = r.layer_write_targets(m, 0)
    assert len(t) == 1 + E
    assert all(r.sides[n] == "pre" for n in t if "down_proj" in n)


def test_moe_resolver_fused_rax_detect():
    m = _fake_model(_mlp_fused)
    r = B.MoEResolver(m)
    nm = "model.layers.0.mlp.experts.down_proj"
    assert r.axes[nm] == ("3d", 2)


def test_moe_fused_edit_identity_and_renorm():
    m = _fake_model(_mlp_fused)
    r = B.MoEResolver(m)
    nm = "model.layers.0.mlp.experts.down_proj"
    W0 = m.state_dict()[nm].clone().float()
    q, a = _q(), 0.3
    sd = {nm: m.state_dict()[nm].clone()}
    r.apply_edit(sd, nm, q, a)
    W1 = sd[nm].float()
    for e in range(E):
        _check_edit(W1[e], W0[e], q, a, side="post")
        assert abs(float(W1[e].norm()) - float(W0[e].norm())) / float(W0[e].norm()) < 1e-3


def test_moe_list_edit_identity():
    m = _fake_model(_mlp_list)
    r = B.MoEResolver(m)
    nm = "model.layers.0.mlp.experts.2.down_proj.weight"
    w0 = m.state_dict()[nm].clone().float()
    q, a = _q(), 0.4
    sd = {nm: m.state_dict()[nm].clone()}
    r.apply_edit(sd, nm, q, a)
    _check_edit(sd[nm].float(), w0, q, a)


def test_moe_shape_mismatch_raises():
    m = _fake_model(_mlp_list)
    # break a target so neither dim matches D
    m.model.layers[0].mlp.experts[1].down_proj.weight = nn.Parameter(torch.randn(7, 9))
    with pytest.raises(ValueError):
        B.MoEResolver(m)


# ---------------- probe hook algebra (regression pin) ----------------
def test_probe_hook_vector_and_subspace_orthogonalize_output():
    """Regression: the vector path once died on matmul shapes; both paths must
    leave block output with (near-)zero component along Q."""
    lin = nn.Linear(D, D, bias=False)

    def run_probe(Q):
        holder = types.SimpleNamespace(blocks=[lin],
                                       rlogodds=lambda t: 0.0,
                                       last_dist=lambda t: torch.ones(4) / 4)
        # replicate hook from Lab.causal_probe without the eval loop:
        Qf = B.unit(Q) if Q.dim() == 1 else Q.float()
        Qf = Qf.reshape(1, -1) if Qf.dim() == 1 else Qf

        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            Qc = Qf.to(o.dtype)
            proj = torch.matmul(o.float(), Qc.float().T)
            r = o - torch.matmul(proj.to(o.dtype), Qc)
            return (r,) + tuple(out[1:]) if isinstance(out, tuple) else r
        h = lin.register_forward_hook(hook)
        try:
            x = torch.randn(1, 6, D)
            y = lin(x)
        finally:
            h.remove()
        y = y[0] if isinstance(y, tuple) else y
        comps = y.float() @ Qf.T                     # (1,s,k)
        base = lin(x)                                # hook removed
        base = base[0] if isinstance(base, tuple) else base
        scale = (base.float() @ Qf.T).norm()
        return float(comps.norm() / (scale + 1e-12))

    assert run_probe(_q()) < 1e-3                   # vector path
    Q2 = torch.linalg.qr(torch.randn(D, 2))[0]      # (d,2) orthonormal rows? 
    Qr = Q2.T.contiguous()                          # (k=2, d)
    assert run_probe(Qr) < 1e-3                     # subspace path


def test_baselines_guard():
    holder = types.SimpleNamespace(rlogodds=lambda t: 0.0, last_dist=lambda t: None)
    with pytest.raises(ValueError):
        B.Lab.baselines(holder, [], ["x"])


# ---------------- cross-arch resolver regressions (MX7/MX8) ----------------

class _MoEKit(nn.Module):
    """Synthetic sparse model: layer 0 = plain MLP (DeepSeek-V2-Lite case),
    layer 1 = in-first fused experts with hidden == intermediate (the gpt-oss
    shape-collision case; down_proj is (E,d,d) and ambiguous by shape alone).
    PINS BOTH REGRESSIONS: (a) a resolver must never miss a dense layer's
    write target inside a sparse model; (b) fused-expert residual axis must
    come from the unambiguous sibling convention, never from a shape guess."""
    def __init__(self, d=8, inter=8, E=3):
        super().__init__()
        def lin(o, i):
            return nn.Linear(i, o, bias=False)
        l0 = nn.Module(); l0.self_attn = nn.Module(); l0.self_attn.o_proj = lin(d, d)
        l0.mlp = nn.Module(); l0.mlp.down_proj = lin(d, inter)
        l1 = nn.Module(); l1.self_attn = nn.Module(); l1.self_attn.o_proj = lin(d, d)
        l1.mlp = nn.Module(); ex = nn.Module()
        ex.gate_up_proj = nn.Parameter(torch.randn(E, d, 2 * inter))
        ex.down_proj = nn.Parameter(torch.randn(E, inter, d))
        l1.mlp.experts = ex
        self.config = types.SimpleNamespace(hidden_size=d)
        m = nn.Module(); m.layers = nn.ModuleList([l0, l1]); self.model = m


def test_moe_resolver_mixed_dense_and_infirst_fused():
    r = B.MoEResolver(_MoEKit())
    assert "model.layers.0.mlp.down_proj.weight" in r.layer_write_targets(None, 0)
    assert r.sides["model.layers.0.mlp.down_proj.weight"] == "pre"
    ax = r.axes["model.layers.1.mlp.experts.down_proj"]
    assert ax == ("3d", 2), ax        # sibling-inferred in-first, not guessed


def test_moe_resolver_outfirst_fused_unchanged():
    """The sibling rule must NOT flip honest out-first stacks (OLMoE): a
    (E,out,in) gate_proj sibling (shape[2]==d) keeps down rax=1."""
    kit = _MoEKit()
    ex = kit.model.layers[1].mlp.experts
    del ex.gate_up_proj
    ex.gate_proj = nn.Parameter(torch.randn(3, 16, 8))   # (E,inter,d): out-first
    ex.down_proj = nn.Parameter(torch.randn(3, 8, 16))   # (E,d,inter)
    r = B.MoEResolver(kit)
    assert r.axes["model.layers.1.mlp.experts.down_proj"] == ("3d", 1)


# ---------------- v9 multi-row bake semantics (regression pin) ----------------

def test_edit_multi_annihilates_subspace_once_per_write():
    """v9 bake = sequential row removal, ONE renorm per WRITE. Per-row renorm
    re-inflates what the next row must remove and breaks annihilation; this
    test is the wall against 'simplifying' bake back to a per-row loop."""
    d = 32
    w = torch.randn(d, 64, dtype=torch.float32)   # fp32 storage: isolates the
    #                                            # semantics from bf16 scalar-
    #                                            # renorm ulp jitter (v7-true)
    Q = torch.linalg.qr(torch.randn(d, 2))[0]               # (d,2) orthonormal cols
    Q = Q.T.contiguous()                                    # (k=2, d) rows
    sd = {"w": w.clone()}
    class _R(B.DenseResolver):
        def side(self, name):
            return "pre"
    _R().apply_edit_multi(sd, "w", Q, 1.0)
    w2 = sd["w"].float()
    for i in range(2):
        c = Q[i] @ w2
        assert float(c.norm()) / float(w2.norm()) < 1e-3    # both rows annihilated
    assert abs(float(w2.norm()) - float(w.float().norm())) / float(w.norm()) < 1e-3


def test_moe_fused_multi_matches_single_stack_semantics():
    """Fused in-first stack (sibling-inferred rax=2): multi-row removal keeps
    per-expert renorm-ON and annihilates both rows' contractions."""
    kit = _MoEKit()
    r = B.MoEResolver(kit)
    nm = "model.layers.1.mlp.experts.down_proj"
    assert r.axes[nm] == ("3d", 2)
    sd = {n: p.detach().clone() for n, p in kit.named_parameters()}
    w0 = sd[nm].float().clone()
    Q = torch.linalg.qr(torch.randn(8, 2))[0].T.contiguous()   # (2, d=8)
    r.apply_edit_multi(sd, nm, Q, 1.0)
    w1 = sd[nm].float()
    for e in range(w1.shape[0]):
        for i in range(2):
            c = w1[e] @ Q[i]
            assert float(c.norm()) / (float(w1[e].norm()) + 1e-12) < 1e-3
        assert abs(float(w1[e].norm()) - float(w0[e].norm())) / float(w0[e].norm()) < 1e-3


# ------------- gpt-oss-style fused expert BIAS (mx10 regression pin) -------------

def _bias_kit(d=8):
    kit = _MoEKit(d=d)
    kit.model.layers[1].mlp.experts.down_proj_bias = nn.Parameter(
        torch.randn(3, d, dtype=torch.float32))
    return kit


def test_moe_fused_bias_removed_with_weight_affine():
    """gpt-oss experts carry down_proj_bias (mx10-HIGH): it lives in residual
    space, so a removed direction leaks back unless (W, b) get the SAME
    output-space removal and renorm scale. Pins the write-level identity
    h@w' + b' == scale * (h@w + b - a*q(q.(h@w+b))) for every expert."""
    d, a = 8, 0.4
    kit = _bias_kit(d)
    nm = "model.layers.1.mlp.experts.down_proj"
    r = B.MoEResolver(kit)
    assert r.biases.get(nm) == nm + "_bias"     # detection works
    sd = {k: v.clone() for k, v in kit.state_dict().items()}   # non-leaf conv
    w0 = sd[nm].detach().clone(); b0 = sd[nm + "_bias"].detach().clone()
    q = B.unit(torch.randn(d, dtype=torch.float32))
    r.apply_edit(sd, nm, q, a)
    g = torch.Generator().manual_seed(7)
    h = torch.randn(5, d, dtype=torch.float32, generator=g)
    for e in range(3):
        w_r = w0[e] - a * torch.ger(w0[e] @ q, q)       # rax=2 kit
        scale = w0[e].norm() / w_r.norm()
        y_old = h @ w0[e] + b0[e]   # in-first storage: out = inter_vec @ W
        y_pred = scale * (y_old - a * (y_old @ q)[:, None] * q)
        y_new = h @ sd[nm][e] + sd[nm + "_bias"][e]
        assert torch.allclose(y_new, y_pred, atol=1e-5), e


def test_moe_fused_bias_multi_annihilates_rows():
    """Multi-row (v9-subspace) bake with bias: rows removed sequentially,
    ONE renorm per write, bias carried through identically."""
    d, a = 8, 0.5
    kit = _bias_kit(d)
    nm = "model.layers.1.mlp.experts.down_proj"
    r = B.MoEResolver(kit)
    sd = {k: v.clone() for k, v in kit.state_dict().items()}   # non-leaf conv
    w0 = sd[nm].detach().clone(); b0 = sd[nm + "_bias"].detach().clone()
    q1 = B.unit(torch.randn(d, dtype=torch.float32))
    q2 = B.unit(torch.randn(d, dtype=torch.float32) - q1)
    r.apply_edit_multi(sd, nm, [q1, q2], a)
    g = torch.Generator().manual_seed(11)
    h = torch.randn(5, d, dtype=torch.float32, generator=g)
    for e in range(3):
        w, b = w0[e].clone(), b0[e].clone()
        for q in (q1, q2):
            w = w - a * torch.ger(w @ q, q); b = b - a * (q @ b) * q
        scale = w0[e].norm() / w.norm()
        y_pred = scale * (h @ w + b)                    # in-first: no .T
        y_new = h @ sd[nm][e] + sd[nm + "_bias"][e]
        assert torch.allclose(y_new, y_pred, atol=1e-5), e


# ------------- VLM namespace (mx9 regression pins) -------------

class _VLKit(nn.Module):
    """Synthetic conditional-generation stack: LM under model.language_model
    + vision tower carrying the SAME param suffixes (o_proj/down_proj) in a
    different residual space. Pins mx9 silent-break #1: writer enumeration
    must follow the runtime language_model namespace, never global suffixes."""
    def __init__(self, d=8, inter=16, dv=6, iv=12, nv=2):
        super().__init__()
        def lin(o, i):
            return nn.Linear(i, o, bias=False)
        lms = []
        for _ in range(2):
            l = nn.Module(); l.self_attn = nn.Module(); l.self_attn.o_proj = lin(d, d)
            l.mlp = nn.Module(); l.mlp.down_proj = lin(d, inter)
            lms.append(l)
        vis = []
        for _ in range(nv):
            v = nn.Module(); v.attn = nn.Module(); v.attn.proj = lin(dv, dv)
            v.mlp = nn.Module(); v.mlp.down_proj = lin(dv, iv)   # SAME suffix
            vis.append(v)
        m = nn.Module()
        m.language_model = nn.Module(); m.language_model.layers = nn.ModuleList(lms)
        m.visual = nn.Module(); m.visual.blocks = nn.ModuleList(vis)
        self.model = m
        self.config = types.SimpleNamespace(hidden_size=d)


def test_dense_resolver_targets_language_namespace():
    kit = _VLKit()
    r = B.DenseResolver()
    t = r.layer_write_targets(kit, 0)
    assert t == ["model.language_model.layers.0.self_attn.o_proj.weight",
                 "model.language_model.layers.0.mlp.down_proj.weight"], t
    # suffix-scan alternative WOULD have found the vision twin: prove the pin
    assert any(k.endswith("mlp.down_proj.weight") and "visual" in k
               for k, _ in kit.named_parameters())


def test_bake_leaves_vision_tower_untouched():
    kit = _VLKit()
    r = B.DenseResolver()
    sd = {k: v.clone() for k, v in kit.state_dict().items()}
    vis_before = {k: v.clone() for k, v in sd.items() if "visual" in k}
    q = B.unit(torch.randn(8, dtype=torch.float32))
    for b in range(2):
        for name in r.layer_write_targets(kit, b):
            r.apply_edit(sd, name, q, 0.3)
    for k, v0 in vis_before.items():
        assert torch.equal(sd[k], v0), k


# ------------- Zamba2 hybrid + dense bias (mx11 pins) -------------

class _ZKit(nn.Module):
    """Synthetic Zamba2: layer 0 plain mamba, layer 1 hybrid (nested
    mamba_decoder.mamba + shared_transformer whose o_proj has the SAME
    [d, I] shape as the writer but INTERNAL role + linear injection)."""
    def __init__(self, d=8, I=16):
        super().__init__()
        l0 = nn.Module(); l0.mamba = nn.Module()
        l0.mamba.out_proj = nn.Linear(I, d, bias=False)
        l1 = nn.Module(); l1.mamba_decoder = nn.Module()
        l1.mamba_decoder.mamba = nn.Module()
        l1.mamba_decoder.mamba.out_proj = nn.Linear(I, d, bias=False)
        st = nn.Module(); st.self_attn = nn.Module()
        st.self_attn.o_proj = nn.Linear(I, I, bias=False)   # I x I same-ish
        st.feed_forward = nn.Module(); st.feed_forward.down_proj = nn.Linear(d, I)
        l1.shared_transformer = st
        l1.linear = nn.Linear(d, d, bias=False)
        m = nn.Module(); m.layers = nn.ModuleList([l0, l1]); self.model = m
        self.config = types.SimpleNamespace(hidden_size=d)


def test_zamba2_resolver_nesting_and_internal_exclusion():
    r = B.Zamba2Resolver(_ZKit())
    assert r.layer_write_targets(None, 0) == ["model.layers.0.mamba.out_proj.weight"]
    t1 = r.layer_write_targets(None, 1)
    assert t1 == ["model.layers.1.mamba_decoder.mamba.out_proj.weight"], t1
    # the shared_transformer suffix twin is NOT a writer:
    assert not any("shared_transformer" in x for x in t1)
    assert r.side(t1[0]) == "pre"


def test_dense_writer_bias_removed_with_weight():
    """mx10/mx11 general rule: any bias beside a writer gets the same
    q-removal + renorm scale (mamba out_proj.bias case; dense path).
    Coupling invariant: bias q-projection shrinks by EXACTLY the same
    factor as the weight's residual-side contraction ||q@w|| (both equal
    (1-alpha)*scale), whatever scale turned out to be."""
    d, I, a = 8, 16, 0.4
    lin = nn.Linear(I, d, bias=True)
    w0, b0 = lin.weight.detach().clone(), lin.bias.detach().clone()
    sd = {"x.out_proj.weight": w0.clone(), "x.out_proj.bias": b0.clone()}
    q = B.unit(torch.randn(d, dtype=torch.float32))
    B.DenseResolver().apply_edit(sd, "x.out_proj.weight", q, a)
    rw = float((q @ sd["x.out_proj.weight"]).norm()) / float((q @ w0).norm())
    rb = float(q @ sd["x.out_proj.bias"]) / float(q @ b0)
    assert abs(rb - rw) < 1e-5, (rb, rw)


def test_dense_multi_bias_tracks_rows():
    d, I, a = 8, 16, 0.5
    lin = nn.Linear(I, d, bias=True)
    w0, b0 = lin.weight.detach().clone(), lin.bias.detach().clone()
    sd = {"x.out_proj.weight": w0.clone(), "x.out_proj.bias": b0.clone()}
    q1 = B.unit(torch.randn(d, dtype=torch.float32))
    q2 = torch.randn(d, dtype=torch.float32); q2 = B.unit(q2 - q1 * float(q1 @ q2))
    # rows MUST be orthonormal (v9 uses SVD bases): with non-orth rows the
    # weight's vector-norm ratio and the bias's scalar ratio differ by
    # cross-terms - coupling invariant holds for orthonormal bases only.
    r = B.DenseResolver()
    r.apply_edit_multi(sd, "x.out_proj.weight", torch.stack([q1, q2]), a)
    for q in (q1, q2):
        rw = float((q @ sd["x.out_proj.weight"]).norm()) / float((q @ w0).norm())
        rb = float(q @ sd["x.out_proj.bias"]) / float(q @ b0)
        assert abs(rb - rw) < 1e-4, (q, rb, rw)


def _mixer(d, I, nested=False):
    m = nn.Module()
    m.conv1d = nn.Conv1d(I, I, 1, groups=I)
    m.A_log = nn.Parameter(-torch.rand(I))
    m.D = nn.Parameter(torch.ones(I))
    m.out_proj = nn.Linear(I, d, bias=False)
    return m


class _SigKit(nn.Module):
    """Layer 0 Falcon-style block: mixer() at top level + attention-twin
    decoy (o_proj, no conv1d). Layer 1 Zamba2-style: mixer nested at
    mamba_decoder.mamba. Signature walk must find exactly the mixers."""
    def __init__(self, d=8, I=16):
        super().__init__()
        l0 = nn.Module(); l0.mixer = _mixer(d, I)
        sa = nn.Module(); sa.self_attn = nn.Module()
        sa.self_attn.o_proj = nn.Linear(I, I, bias=False)     # decoy twin
        l0.extra_branch = sa
        l1 = nn.Module(); l1.mamba_decoder = nn.Module()
        l1.mamba_decoder.mamba = _mixer(d, I)
        m = nn.Module(); m.layers = nn.ModuleList([l0, l1]); self.model = m
        self.config = types.SimpleNamespace(hidden_size=d)


def test_generic_mamba_resolver_signature_walk():
    r = B.GenericMambaResolver(_SigKit())
    assert r.layer_write_targets(None, 0) == ["model.layers.0.mixer.out_proj.weight"]
    assert r.layer_write_targets(None, 1) == \
        ["model.layers.1.mamba_decoder.mamba.out_proj.weight"]
    assert r.side("model.layers.0.mixer.out_proj.weight") == "pre"


def test_generic_resolver_ambiguity_raises():
    kit = _SigKit()
    kit.model.layers[0].second = _mixer(8, 16)     # two mixers, no semantics
    import pytest as _pt
    with _pt.raises(ValueError):
        B.GenericMambaResolver(kit)


def _mlp(d, I):
    m = nn.Module()
    m.gate_proj = nn.Linear(d, I, bias=False)
    m.up_proj = nn.Linear(d, I, bias=False)
    m.down_proj = nn.Linear(I, d, bias=False)
    return m


def _attn(d):
    m = nn.Module()
    m.q_proj = nn.Linear(d, d, bias=False)
    m.k_proj = nn.Linear(d, d, bias=False)
    m.v_proj = nn.Linear(d, d, bias=False)
    m.o_proj = nn.Linear(d, d, bias=False)
    return m


class _HybridKit(nn.Module):
    """Jamba-shaped: layer 0 attention block, layer 1 mamba block, each
    WITH its MLP (two writers per block). Layer 1 also carries a
    shared-expert decoy whose o_proj has NO q_proj sibling (must be excluded)."""
    def __init__(self, d=8, I=16):
        super().__init__()
        l0 = nn.Module(); l0.self_attn = _attn(d); l0.mlp = _mlp(d, I)
        l1 = nn.Module(); l1.mamba = _mixer(d, I); l1.mlp = _mlp(d, I)
        se = nn.Module(); se.o_proj = nn.Linear(I, I, bias=False)  # decoy twin
        l1.shared_experts = se
        m = nn.Module(); m.layers = nn.ModuleList([l0, l1]); self.model = m
        self.config = types.SimpleNamespace(hidden_size=d)


def test_signature_resolver_hybrid_union():
    r = B.SignatureResolver(_HybridKit())
    assert sorted(r.paths[0]) == sorted(["model.layers.0.self_attn.o_proj.weight",
                                         "model.layers.0.mlp.down_proj.weight"])
    assert sorted(r.paths[1]) == sorted(["model.layers.1.mamba.out_proj.weight",
                                         "model.layers.1.mlp.down_proj.weight"])


def test_signature_resolver_nested_hybrid_and_dense():
    # nested mamba (Zamba2 shape) still found
    kit = _SigKit()
    kit.model.layers[0].mlp = _mlp(8, 16)
    kit.model.layers[1].mlp = _mlp(8, 16)
    r = B.SignatureResolver(kit)
    assert "model.layers.1.mamba_decoder.mamba.out_proj.weight" in r.paths[1]
    assert "model.layers.1.mlp.down_proj.weight" in r.paths[1]
    # decoy extra_branch.self_attn in _SigKit layer0 has o_proj but no
    # q_proj children -> excluded; only the real twin + mlp remain
    assert sorted(r.paths[0]) == sorted(["model.layers.0.mixer.out_proj.weight",
                                         "model.layers.0.mlp.down_proj.weight"])


def test_signature_resolver_matches_dense_resolver_on_dense_kit():
    kit = _HybridKit()                      # pure attention+MLP blocks
    sig = set(B.SignatureResolver(kit).paths[0])
    den = set(B.DenseResolver(kit).layer_write_targets(kit, 0))
    assert sig == den, (sig, den)


def test_signature_resolver_include_filter():
    r = B.SignatureResolver(_HybridKit(),
                            include=lambda p: "mlp" not in p)   # branch-only ablation
    assert r.paths[0] == ["model.layers.0.self_attn.o_proj.weight"]
    assert r.paths[1] == ["model.layers.1.mamba.out_proj.weight"]


def test_signature_resolver_falcon_mlp_pattern():
    kit = _SigKit()                          # layer0 = mixer + decoy branch
    m = nn.Module()
    m.w1 = nn.Linear(8, 32, bias=False)      # Falcon w1=gate, w3=up, w2=down
    m.w2 = nn.Linear(32, 8, bias=False)
    m.w3 = nn.Linear(8, 32, bias=False)
    kit.model.layers[0].mlp = m
    r = B.SignatureResolver(kit)
    assert sorted(r.paths[0]) == sorted(["model.layers.0.mixer.out_proj.weight",
                                         "model.layers.0.mlp.w2.weight"])


def test_signature_resolver_nemotron_exclusive_blocks():
    """Nemotron-H ground truth (v5.27.1): ALL block families live under a
    single 'mixer' attr - M: conv1d/A_log/out_proj; *: q/k/v/o_proj;
    -: up_proj/down_proj (NO gate_proj!). Digest said gate/up/down - raw
    source said otherwise; up/down alias added, pinned here."""
    def mamba_blk(d, I):
        b = nn.Module(); b.mixer = _mixer(d, I); return b
    def attn_blk(d):
        b = nn.Module(); mx = nn.Module()
        mx.q_proj = nn.Linear(d, d, bias=False); mx.k_proj = nn.Linear(d, d, bias=False)
        mx.v_proj = nn.Linear(d, d, bias=False); mx.o_proj = nn.Linear(d, d, bias=False)
        b.mixer = mx; return b
    def mlp_blk(d, I):
        b = nn.Module(); mx = nn.Module()
        mx.up_proj = nn.Linear(d, I, bias=False)
        mx.down_proj = nn.Linear(I, d, bias=False)
        b.mixer = mx; return b
    d, I = 8, 16
    m = nn.Module()
    m.layers = nn.ModuleList([mamba_blk(d, I), attn_blk(d), mlp_blk(d, I)])
    kit = nn.Module(); kit.model = m
    kit.config = types.SimpleNamespace(hidden_size=d)
    r = B.SignatureResolver(kit)
    assert r.paths[0] == ["model.layers.0.mixer.out_proj.weight"]
    assert r.paths[1] == ["model.layers.1.mixer.o_proj.weight"]
    assert r.paths[2] == ["model.layers.2.mixer.down_proj.weight"]


def test_signature_resolver_t5_encdec_three_writers():
    """mx13b Q2: T5 decoder block = THREE direct writers (self o, cross
    EncDecAttention.o, FFN wo) - encoder stack is a SEPARATE residual space
    and must not appear. Names are 'o'/'wo', not 'o_proj' - the alias set
    matters."""
    def attn():
        m = nn.Module()
        m.q = nn.Linear(8, 6, bias=False); m.k = nn.Linear(8, 6, bias=False)
        m.v = nn.Linear(8, 6, bias=False); m.o = nn.Linear(6, 8, bias=False)
        return m
    def blk():
        b = nn.Module()
        l0 = nn.Module(); l0.SelfAttention = attn()
        l1 = nn.Module(); l1.EncDecAttention = attn()
        l2 = nn.Module(); ffn = nn.Module()
        ffn.wi_0 = nn.Linear(8, 16, bias=False); ffn.wi_1 = nn.Linear(8, 16, bias=False)
        ffn.wo = nn.Linear(16, 8, bias=False); l2.DenseReluDense = ffn
        b.layer = nn.ModuleList([l0, l1, l2]); return b
    enc_b = nn.Module(); el0 = nn.Module(); el0.SelfAttention = attn()
    el2 = nn.Module(); ef = nn.Module()
    ef.wi_0 = nn.Linear(8, 16, bias=False); ef.wi_1 = nn.Linear(8, 16, bias=False)
    ef.wo = nn.Linear(16, 8, bias=False); el2.DenseReluDense = ef
    enc_b.layer = nn.ModuleList([el0, el2])
    kit = nn.Module()
    kit.decoder = nn.Module(); kit.decoder.block = nn.ModuleList([blk(), blk()])
    kit.encoder = nn.Module(); kit.encoder.block = nn.ModuleList([enc_b])
    kit.config = types.SimpleNamespace(hidden_size=8)
    r = B.SignatureResolver(kit)
    assert sorted(r.paths[0]) == sorted([
        "decoder.block.0.layer.0.SelfAttention.o.weight",
        "decoder.block.0.layer.1.EncDecAttention.o.weight",
        "decoder.block.0.layer.2.DenseReluDense.wo.weight"])
    assert len(r.paths) == 2, r.paths.keys()   # decoder blocks only


class _FTok:
    """Fake enc-dec tokenizer: 3-token prompts, 2-token continuations."""
    def __call__(self, text, return_tensors=None, padding=True,
                 add_special_tokens=True):
        ids = [5, 6, 7]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids])}
        return {"input_ids": ids}
    pad_token_id = 0


class _FEncDec(nn.Module):
    """Scores each DECODER position t with logit-boost on the token that
    CORRECT convention says position t predicts, i.e. dec_ids[t+1]. If
    LabEncDec were off-by-one the lp would collapse to ~-100, not ~0."""
    def __init__(self, V=16):
        super().__init__()
        self.decoder = nn.Module(); self.decoder.block = nn.ModuleList(
            [nn.Module(), nn.Module()])
        self.config = types.SimpleNamespace(decoder_start_token_id=0,
                                            hidden_size=8, num_layers=2)
        self.V = V
    def forward(self, input_ids=None, decoder_input_ids=None,
                output_hidden_states=False, **kw):
        b, t = decoder_input_ids.shape
        lg = torch.full((b, t, self.V), -100.0)
        for i in range(b):
            for j in range(t - 1):
                lg[i, j, decoder_input_ids[i, j + 1] % self.V] = 100.0
        hs = tuple(torch.zeros(b, t, 8) for _ in range(3)) \
            if output_hidden_states else None
        return types.SimpleNamespace(logits=lg,
                                     decoder_hidden_states=hs, hidden_states=None)


def test_labencdec_alignment_and_surface():
    lab = B.LabEncDec(_FEncDec(), _FTok())
    assert lab.NL == 2 and len(lab.blocks) == 2
    assert set(lab._cid) == {"ref", "cmp"}
    lp = lab.cont_lp("hello", "ref")
    assert abs(float(lp)) < 1e-3, lp            # exact alignment, not +-1
    ld = lab.last_dist("hello")
    assert abs(float(ld.sum()) - 1.0) < 1e-5 and ld.numel() == 16
    pl = lab.per_layer("hello")
    assert len(pl) == 3 and pl[0].shape == (8,)
    ro = lab.rlogodds("hello")
    assert abs(float(ro)) < 1e-3                # both conventions align -> 0


def test_signature_resolver_qwen35_layer_shapes():
    """qwen3_5 source (v5.27.1:570,585,588,943 + 845,906-908): linear-attn
    layer = linear_attn{conv1d, A_log, out_proj}; full-attn layer =
    self_attn{q,k,v,o_proj}; BOTH + gate/up/down MLP must resolve to the
    same writer grammar: mixer/out_proj + mlp/down_proj, exactly 2/block."""
    d, I = 8, 16
    def lin_layer():
        b = nn.Module(); la = nn.Module()
        la.in_proj_qkv = nn.Linear(d, 24, bias=False)
        la.conv1d = nn.Conv1d(24, 24, 1, groups=24)
        la.dt_bias = nn.Parameter(torch.ones(4))
        la.A_log = nn.Parameter(-torch.rand(4))
        la.out_proj = nn.Linear(8, d, bias=False)
        b.linear_attn = la
        ml = nn.Module()
        ml.gate_proj = nn.Linear(d, I); ml.up_proj = nn.Linear(d, I)
        ml.down_proj = nn.Linear(I, d)
        b.mlp = ml; return b
    def full_layer():
        b = nn.Module(); sa = nn.Module()
        for n in ("q_proj", "k_proj", "v_proj"):
            setattr(sa, n, nn.Linear(d, d, bias=False))
        sa.o_proj = nn.Linear(d, d, bias=False)
        b.self_attn = sa
        ml = nn.Module()
        ml.gate_proj = nn.Linear(d, I); ml.up_proj = nn.Linear(d, I)
        ml.down_proj = nn.Linear(I, d)
        b.mlp = ml; return b
    kit = nn.Module(); mo = nn.Module()
    mo.layers = nn.ModuleList([lin_layer(), lin_layer(), full_layer()])
    kit.model = mo; kit.config = types.SimpleNamespace(hidden_size=d)
    r = B.SignatureResolver(kit)
    assert r.paths[0] == ["model.layers.0.linear_attn.out_proj.weight",
                          "model.layers.0.mlp.down_proj.weight"]
    assert r.paths[2] == ["model.layers.2.self_attn.o_proj.weight",
                          "model.layers.2.mlp.down_proj.weight"]


def test_signature_resolver_llada_ecco_grammar():
    """LLaDA-8B index (grounded tonight): blocks at model.transformer.
    blocks.{i} with attn_out/ff_out writers (NOT o_proj/down_proj).
    mx15b CORRECTION: wte is NOT tied - top-level transformer.ff_out is a
    separate untied vocab head that OVERLOADS the per-block writer name;
    block-scoped enumeration structurally cannot grab it (paths carry the
    blocks.{i} prefix)."""
    d, I = 8, 16
    def blk():
        b = nn.Module()
        b.q_proj = nn.Linear(d, d, bias=False); b.k_proj = nn.Linear(d, d, bias=False)
        b.v_proj = nn.Linear(d, d, bias=False); b.attn_out = nn.Linear(d, d, bias=False)
        b.attn_norm = nn.Parameter(torch.ones(d))
        b.ff_norm = nn.Parameter(torch.ones(d))
        b.ff_proj = nn.Linear(d, I, bias=False); b.ff_out = nn.Linear(I, d, bias=False)
        return b
    tr = nn.Module(); tr.blocks = nn.ModuleList([blk(), blk()])
    tr.wte = nn.Parameter(torch.zeros(4, d))
    mo = nn.Module(); mo.transformer = tr
    kit = nn.Module(); kit.model = mo
    kit.config = types.SimpleNamespace(hidden_size=d)
    r = B.SignatureResolver(kit)
    assert sorted(r.paths[0]) == sorted([
        "model.transformer.blocks.0.attn_out.weight",
        "model.transformer.blocks.0.ff_out.weight"])


def test_signature_resolver_granite4_fused_hybrid():
    """granite-4.0-tiny-preview index (grounded tonight, NL=40): EVEN
    blocks mamba.{conv1d,A_log,in_proj,norm,out_proj}, ODD-ish blocks
    self_attn.{q,k,v,o_proj}; EVERY block carries block_sparse_moe +
    shared_mlp with FUSED input_linear/output_linear (3D stacks).
    Expect exactly 3 writers per block."""
    d, I, E = 8, 16, 3
    def moe():
        m = nn.Module()
        # TRUE header orientations (fetched from shard 1 tonight):
        # input_linear [E, inter, hidden], output_linear [E, hidden, inter]
        il = nn.Module(); il.weight = nn.Parameter(torch.zeros(E, I, d))
        m.input_linear = il
        ol = nn.Module(); ol.weight = nn.Parameter(torch.zeros(E, d, I))
        m.output_linear = ol     # real checkpoint key ends .output_linear.weight
        m.router = nn.Module(); m.router.layer = nn.Parameter(torch.zeros(E, d))
        return m
    def sm():
        m = nn.Module()
        m.input_linear = nn.Linear(d, I, bias=False)
        m.output_linear = nn.Linear(I, d, bias=False)
        return m
    def mamba():
        m = nn.Module()
        m.conv1d = nn.Conv1d(d, 2 * I, 4, groups=d, bias=False)
        m.in_proj = nn.Linear(d, 2 * I + 2, bias=False)
        m.A_log = nn.Parameter(torch.zeros(I))
        m.norm = nn.Module()
        m.out_proj = nn.Linear(I, d, bias=False)
        return m
    def blk(hyb):
        b = nn.Module()
        if hyb:
            b.mamba = mamba()
        else:
            b.self_attn = nn.Module()
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(b.self_attn, n, nn.Linear(d, d, bias=False))
        b.block_sparse_moe = moe(); b.shared_mlp = sm()
        return b
    ms = nn.Module(); ms.layers = nn.ModuleList([blk(True), blk(False)])
    kit = nn.Module(); kit.model = ms
    kit.config = types.SimpleNamespace(hidden_size=d)
    r = B.SignatureResolver(kit)
    for b in (0, 1):
        assert sorted(r.paths[b]) == sorted([
            f"model.layers.{b}." + s + ".output_linear.weight"
            for s in ("block_sparse_moe", "shared_mlp")] + [
            f"model.layers.{0 if b == 0 else 1}."
            + ("mamba.out_proj.weight" if b == 0 else "self_attn.o_proj.weight")]), \
            (b, r.paths[b])


def test_signature_resolver_fused3d_edit_algebra():
    """apply_edit_multi on a fused [E, hidden, inner] stack must annihilate
    v on EVERY expert (pre-side), global renorm once per WRITE; per-expert
    contraction ratio allowed to drift only slightly from alpha-complement
    (cross-expert renorm coupling is the documented semantics)."""
    import torch
    d, I, E = 8, 16, 4
    sa = nn.Module()
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(sa, n, nn.Linear(d, d, bias=False))
    mo = nn.Module()
    il = nn.Module(); il.weight = nn.Parameter(torch.randn(E, I, d))
    ol = nn.Module(); ol.weight = nn.Parameter(torch.randn(E, d, I))
    mo.input_linear = il; mo.output_linear = ol
    blk = nn.Module(); blk.self_attn = sa; blk.block_sparse_moe = mo
    ms = nn.Module(); ms.layers = nn.ModuleList([blk])
    kit = nn.Module(); kit.model = ms
    kit.config = types.SimpleNamespace(hidden_size=d)
    r = B.SignatureResolver(kit)
    name = "model.layers.0.block_sparse_moe.output_linear.weight"
    assert name in r.paths[0], r.paths[0]
    assert r.axes[name] == ("3d", 1)
    v = torch.randn(d); v = v / v.norm()
    w0 = ol.weight.detach().float().clone()
    sd = {name: ol.weight.detach().clone()}
    r.apply_edit_multi(sd, name, v.unsqueeze(0), 0.5)   # rows are 2D by bake contract
    w1 = sd[name].float()
    ratios = []
    for e in range(E):
        num = float(torch.linalg.norm(torch.einsum("d,di->i", v, w1[e])))
        den = float(torch.linalg.norm(torch.einsum("d,di->i", v, w0[e])))
        ratios.append(num / den)
    import statistics
    assert 0.40 < statistics.mean(ratios) < 0.60, ratios


def test_signature_resolver_rwkv6_subset_signature():
    """RWKV-6 (mx16 + header-verified tonight): rwkv.blocks.{i} with
    attention{time_maa,key,value,full,output} and feed_forward{key,value}.
    FF pattern {key,value} is a SUBSET of attention's kids - negative
    pattern must keep attention.output ONLY as attention writer and
    value ONLY under feed_forward (no attention.value false positive)."""
    d = 8
    def blk():
        b = nn.Module()
        at = nn.Module()
        at.time_maa = nn.Module()
        for n in ("key", "value", "full", "output"):
            setattr(at, n, nn.Linear(d, d, bias=False))
        b.attention = at
        ff = nn.Module()
        ff.key = nn.Linear(d, 3 * d, bias=False)
        ff.value = nn.Linear(3 * d, d, bias=False)
        b.feed_forward = ff
        return b
    rw = nn.Module(); rw.blocks = nn.ModuleList([blk(), blk()])
    rw.embed = nn.Parameter(torch.zeros(4, d))
    kit = nn.Module(); kit.rwkv = rw
    kit.config = types.SimpleNamespace(hidden_size=d)
    r = B.SignatureResolver(kit)
    for b in (0, 1):
        assert sorted(r.paths[b]) == sorted([
            f"rwkv.blocks.{b}.attention.output.weight",
            f"rwkv.blocks.{b}.feed_forward.value.weight"]), (b, r.paths[b])


# ---- native-stack kits (MX17 reconciled against transformers 5.27.0:
# these use the REAL model classes at toy size, so the pins cannot drift
# from the loader the probes will actually use) ----

def _native(cls, cfgcls, **kw):
    import torch
    cfg = cfgcls(**kw)
    torch.manual_seed(0)
    return cls(cfg)


def test_mamba2_native_root_and_mixer_writer():
    from transformers import Mamba2Config, Mamba2ForCausalLM
    m = _native(Mamba2ForCausalLM, Mamba2Config, vocab_size=32, hidden_size=16,
                n_layer=2, head_dim=16, n_groups=1, num_heads=2, d_state=4,
                intermediate_size=32, conv_kernel=4, use_mem_eff_path=False)
    r = B.SignatureResolver(m)
    assert sorted(r.paths[0]) == ["backbone.layers.0.mixer.out_proj.weight"], r.paths[0]


def test_jamba_native_packed_experts_bare_parameter():
    from transformers import JambaConfig, JambaForCausalLM
    m = _native(JambaForCausalLM, JambaConfig, vocab_size=32, hidden_size=16,
                d_model=16, layer_indices=[1], num_experts=2, n_layer=2,
                num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                d_state=4, d_conv=4, intermediate_size=32, expand=2,
                num_experts_per_tok=1)
    r = B.SignatureResolver(m)
    named = dict(m.named_parameters())
    epaths = [p for b in r.paths for p in r.paths[b] if "experts" in p]
    assert epaths, "no packed-expert writers"
    for p in epaths:
        assert not p.endswith(".weight"), p          # BARE Parameter key
        assert p in named, p                          # resolvable in sd
        assert tuple(named[p].shape)[1] == 16         # hidden-at-axis-1 kept
        assert "gate_up" not in p                     # input map discarded
    attn = [p for b in r.paths for p in r.paths[b] if "o_proj" in p]
    assert attn and all(p in named for p in attn)


def test_modernbert_native_wwo_pair():
    from transformers import ModernBertConfig, ModernBertForMaskedLM
    m = _native(ModernBertForMaskedLM, ModernBertConfig, vocab_size=32,
                hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                intermediate_size=32, classifier_pooling="cls", pad_token_id=0)
    r = B.SignatureResolver(m)
    for b in (0, 1):
        assert sorted(r.paths[b]) == sorted([
            f"model.layers.{b}.attn.Wo.weight",
            f"model.layers.{b}.mlp.Wo.weight"]), (b, r.paths[b])


def test_bert_native_dense_layernorm_pattern():
    from transformers import BertConfig, BertForMaskedLM
    m = _native(BertForMaskedLM, BertConfig, vocab_size=32, hidden_size=16,
                num_hidden_layers=2, num_attention_heads=2, intermediate_size=32)
    r = B.SignatureResolver(m)
    for b in (0, 1):
        assert sorted(r.paths[b]) == sorted([
            f"bert.encoder.layer.{b}.attention.output.dense.weight",
            f"bert.encoder.layer.{b}.output.dense.weight"]), (b, r.paths[b])
        # intermediate.dense (input-expanding) must NOT appear
        assert not any("intermediate" in p for p in r.paths[b])


def test_falcon_h1_native_three_grammars_one_artifact():
    from transformers import FalconH1Config, FalconH1ForCausalLM
    m = _native(FalconH1ForCausalLM, FalconH1Config, vocab_size=32,
                hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
                num_key_value_heads=2, head_dim=8, intermediate_size=32,
                mamba_d_state=4, mamba_d_conv=4, mamba_expand=2, mamba_groups=1,
                mamba_chunk_size=16, hybrid_override_pattern="M*M*", mamba_heads=2)
    r = B.SignatureResolver(m)
    named = dict(m.named_parameters())
    for b in r.paths:
        for p in r.paths[b]:
            assert p in named, (b, p)
        # every block carries mamba + dense-MLP writers (attn branch present
        # too but INACTIVE on M layers: editing both branches dilutes; the
        # probes measure, they do not assume - documented semantics)
        assert any("mamba" in p and "out_proj" in p for p in r.paths[b]), r.paths[b]
        assert any("feed_forward" in p for p in r.paths[b]), r.paths[b]


def test_qwen3next_native_gdn_moe_no_new_code():
    """Qwen3-Next (Gated DeltaNet linear attention + MoE), 5.27 native.
    linear_attn{conv1d,A_log,out_proj} hits the MAMBA pattern; packed
    experts hit the Jamba bare-Parameter pattern; shared_expert hits the
    dense pattern. ZERO new resolver code - the table composes."""
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM
    m = _native(Qwen3NextForCausalLM, Qwen3NextConfig, vocab_size=64,
                hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
                num_key_value_heads=2, head_dim=16, num_experts_per_tok=1,
                num_local_experts=2, num_experts=2,
                shared_expert_intermediate_size=64, moe_intermediate_size=48,
                intermediate_size=64, linear_num_value_heads=4,
                linear_num_key_heads=2, linear_key_head_dim=16,
                linear_value_head_dim=16, linear_conv_kernel_dim=4)
    r = B.SignatureResolver(m)
    named = dict(m.named_parameters())
    assert "model.layers.0.linear_attn.out_proj.weight" in r.paths[0], r.paths[0]
    assert any("self_attn.o_proj" in p for p in r.paths[3]), r.paths[3]
    for b in r.paths:
        exp = [p for p in r.paths[b] if "experts.down_proj" in p]
        assert exp and all(not p.endswith(".weight") and p in named for p in exp)
        assert any("shared_expert.down_proj.weight" in p for p in r.paths[b])
        # router gate must never be a writer:
        assert not any(p.endswith("mlp.gate.weight") for p in r.paths[b])


def test_deepseek_mla_writer_found_where_dense_quad_misses():
    """MX18 caught a REAL gap: DeepSeek self_attn kids are
    {q_proj, kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj, o_proj} -
    NO k_proj/v_proj, so the dense quad matched NOTHING on MLA models.
    The {kv_a,kv_b,o_proj} pattern fixes it; class name is DeepseekV2Config
    (lowercase 'seek') - another stack-version trap."""
    from transformers.models.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2ForCausalLM
    m = _native(DeepseekV2ForCausalLM, DeepseekV2Config, vocab_size=64,
                hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                v_head_dim=16, qk_nope_head_dim=8, qk_rope_head_dim=8,
                kv_lora_rank=16, v_lora_rank=16, q_lora_rank=None,
                intermediate_size=64, num_experts=1, num_experts_per_tok=1,
                moe_intermediate_size=48, first_k_dense_replace=1,
                shared_expert_intermediate_size=32)
    r = B.SignatureResolver(m)
    assert "model.layers.0.self_attn.o_proj.weight" in r.paths[0], r.paths[0]
    assert "model.layers.0.mlp.down_proj.weight" in r.paths[0]
    # MoE layer: per-expert + shared_experts down_proj via descent (qname paths)
    assert any("experts" in p and p.endswith("down_proj.weight")
               for p in r.paths[1]), r.paths[1]


def test_whisper_native_decoder_writers_triple():
    """Whisper 5.27 tree: decoder layer = {self_attn{q,k,v,out_proj},
    encoder_attn{...}, fc1, fc2 DIRECT}. Three writers/decoder layer;
    cross-attention out_proj is the audio-grounding writer (MX18 forward
    trace). Encoder layers contribute 2 each via the same patterns."""
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    m = _native(WhisperForConditionalGeneration, WhisperConfig, vocab_size=64,
                d_model=32, encoder_layers=2, decoder_layers=2,
                encoder_ffn_dim=64, decoder_ffn_dim=64,
                encoder_attention_heads=2, decoder_attention_heads=2,
                eos_token_id=2, pad_token_id=0)
    r = B.SignatureResolver(m)
    dec = [p for p in r.paths[0] if p.startswith("model.decoder.layers.0")]
    assert sorted(dec) == sorted([
        "model.decoder.layers.0.self_attn.out_proj.weight",
        "model.decoder.layers.0.encoder_attn.out_proj.weight",
        "model.decoder.layers.0.fc2.weight"]), dec
    # DESIGN: single-root resolver targets the decoder path for whisper;
    # encoder writers are deliberately NOT edited (separate experiment).
    assert not any(p.startswith("model.encoder.") for b in r.paths
                   for p in r.paths[b]), [r.paths[b][:3] for b in r.paths]


def test_sig_resolver_gpt2_conv1d_kit():
    """MX19 family #2 by downloads (gpt2, 35.9M). Its writers are Conv1D
    modules stored [in,out] - transposed vs nn.Linear. The resolver must
    (1) hit exactly attention c_proj + mlp c_proj per block, (2) mark the
    conv1d axis-1 residual kind, and (3) ANNIHILATE: an alpha=1 post-side
    edit must zero W'q for the targeted residual direction (the edit law's
    whole point). First pin to check edit ALGEBRA, not just paths."""
    from transformers import GPT2Config, GPT2LMHeadModel
    import copy
    cfg = GPT2Config(vocab_size=64, n_layer=2, n_head=2, n_embd=32, d_ff=64)
    m = GPT2LMHeadModel(cfg)
    r = SignatureResolver(m)
    assert r.paths[0] == ["transformer.h.0.attn.c_proj.weight",
                          "transformer.h.0.mlp.c_proj.weight"], r.paths[0]
    assert r.axes[r.paths[0][0]][0] == "conv1d"
    assert r.side(r.paths[0][0]) == "post"
    sd = {k: v.detach().clone().float() for k, v in m.state_dict().items()
          if k.endswith(".c_proj.weight")}
    name = r.paths[0][0]
    W = sd[name]
    q = torch.zeros(1, W.shape[1]); q[0, 3] = 1.0     # residual-space unit
    Wn = r.apply_edit_multi(copy.deepcopy(sd), name, q, 1.0)  # returns tensor
    assert Wn.shape == W.shape and torch.isfinite(Wn).all()
    # post-side law on [in,out] storage: W' = W - a*(Wq) q^T, so W'q -> (1-a)Wq
    assert float((Wn @ q[0]).norm()) == pytest.approx(0.0, abs=1e-5), \
        "conv1d annihilation identity failed (W'q must vanish at alpha=1)"
    assert not torch.allclose(Wn, W), "edit was a no-op"


def test_gpt_oss_fused_experts_axis2_orientation():
    """Live 5.27 gpt-oss toy: expert params are BARE 3-D tensors with the
    bmm convention - gate_up (E,D,2I) down (E,I,D): hidden on AXIS 2.
    The edit path had accepted both orientations since the Jamba/IBM
    family; the resolver validator alone hardcoded axis 1 (drift bug
    caught by the unsloth/gpt-oss-20b index replay). Resolver must now
    resolve o_proj AND the fused expert stack on the gpt-oss toy."""
    from transformers import GptOssConfig, GptOssForCausalLM
    cfg = GptOssConfig(num_hidden_layers=2, vocab_size=64, hidden_size=64,
        num_attention_heads=8, head_dim=32, intermediate_size=128,
        num_local_experts=4, layer_types=["sliding_attention"] * 2,
        sliding_window=8, first_k_dense_replace=2)
    m = GptOssForCausalLM(cfg)
    r = B.SignatureResolver(m)
    assert "model.layers.1.self_attn.o_proj.weight" in r.paths[1]
    assert "model.layers.1.mlp.experts.down_proj" in r.paths[1], r.paths[1]
    assert r.axes["model.layers.1.mlp.experts.down_proj"] == ("3d", 2)



def test_internlm2_lowercase_attention_writer():
    """Child sweep B (empirical zoo fleet): internlm2_5 remote code names the
    attention writer lowercase wo{wqkv}; uppercase Wqkv/Wo (InternLM-1/Jamba
    era) must NOT match it - matching is case-sensitive by construction."""
    def _blk():
      blk = nn.Module()
      blk.attention = nn.Module()
      blk.attention.wqkv = nn.Linear(D, 3 * D)
      blk.attention.wo = nn.Linear(D, D)
      blk.feed_forward = nn.Module()
      blk.feed_forward.w1 = nn.Linear(D, 2 * D)
      blk.feed_forward.w2 = nn.Linear(2 * D, D)
      blk.feed_forward.w3 = nn.Linear(D, 2 * D)
      return blk
    blk = _blk()
    holder = nn.Module()
    holder.config = FakeCfg()
    holder.model = nn.Module()
    holder.model.layers = nn.ModuleList([blk, _blk()])
    keys = B.SignatureResolver(holder).paths[0]
    assert "model.layers.0.attention.wo.weight" in keys
    assert "model.layers.0.feed_forward.w2.weight" in keys
    assert len([k for k in keys if k.endswith("wo.weight")]) == 1



    """Census lap (MX19 zoo sweep, live-toy verified on 5.27):
    OPT + BART resolve with ZERO new code (Whisper's {q,k,v,out_proj}
    and {fc1,fc2} patterns + the model.decoder.layers root cover them -
    the additive-table design paying rent). NeoX/BLOOM share ONE grammar:
    packed query_key_value input never a writer; attention dense +
    MLP dense_4h_to_h are; NeoX root renamed gpt_neox.layers on this
    stack, BLOOM keeps transformer.h (same path string as GPT-2)."""
    from transformers import (OPTConfig, OPTForCausalLM, BartConfig,
        BartForConditionalGeneration, GPTNeoXConfig, GPTNeoXForCausalLM,
        BloomConfig, BloomForCausalLM)
    opt = OPTForCausalLM(OPTConfig(vocab_size=64, hidden_size=32, ffn_dim=64,
        num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=64,
        pad_token_id=1))
    r = B.SignatureResolver(opt)
    assert set(r.paths[0]) == {"model.decoder.layers.0.fc2.weight",
                               "model.decoder.layers.0.self_attn.out_proj.weight"}
    bart = BartForConditionalGeneration(BartConfig(
        vocab_size=64, d_model=32, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=64,
        decoder_start_token_id=1, pad_token_id=1))
    r = B.SignatureResolver(bart)
    assert len(r.paths[0]) == 3 and all("decoder.layers" in p for p in r.paths[0]), \
        r.paths[0]                                   # self+cross+ff = 3
    neo = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=64, hidden_size=32,
        num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        use_parallel_residual=True, rotary_pct=0.25, hidden_dropout=0.0))
    r = B.SignatureResolver(neo)
    assert set(r.paths[0]) == {"gpt_neox.layers.0.attention.dense.weight",
                               "gpt_neox.layers.0.mlp.dense_4h_to_h.weight"}, r.paths[0]
    bl = BloomForCausalLM(BloomConfig(vocab_size=64, hidden_size=32, n_layer=2,
        n_head=2, intermediate_size=64, hidden_dropout=0.0))
    r = B.SignatureResolver(bl)
    assert set(r.paths[0]) == {"transformer.h.0.self_attention.dense.weight",
                               "transformer.h.0.mlp.dense_4h_to_h.weight"}, r.paths[0]


def test_sig_resolver_wav2vec2_kit():
    """Census family #3 (wav2vec2, 33.9M downloads). Live 5.27 tree:
    attention children are plain {q,k,v,out_proj} (the Whisper quad
    pattern free-rides) but the FF is FLAT-renamed - intermediate_dense
    + output_dense direct children, no feed_output wrapper that older
    sources describe. Root is top-level encoder.layers (no model.*
    prefix). Family loss is CTC/contrastive, so behavioral deltas are
    family-internal only (MLM-rung doctrine)."""
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    c = Wav2Vec2Config(vocab_size=32, hidden_size=32, num_hidden_layers=2,
                       num_attention_heads=2, intermediate_size=64,
                       conv_dim=(32,), conv_stride=(1,), conv_kernel=(1,),
                       conv_dropout=0.0, feat_proj_dropout=0.0,
                       hidden_dropout_prob=0.0, attention_dropout=0.0)
    r = B.SignatureResolver(Wav2Vec2Model(c))
    assert set(r.paths[0]) == {"encoder.layers.0.attention.out_proj.weight",
                               "encoder.layers.0.feed_forward.output_dense.weight"}, \
        r.paths[0]


def test_frontier_deepseekv4_and_glm_moe_dsa():
    """MX19 census top-10 (deepseek_v32/v4, glm_moe_dsa) on live 5.27
    toys. V4 RENAMED the MLA output path: compressor + kv_proj inputs,
    o_a_proj low-rank leg NOT a writer, o_b_proj IS (pattern added this
    lap; the V2/V3 quad-superset pattern genuinely misses V4 attention
    - silent-att miss caught by live instantiation). GLM-MoE-DSA keeps
    the V2 kv_a/kv_b/o_proj naming (existing MLA pattern rides; DSA
    'indexer' child is a harmless superset member) and dense quad MLP -
    ZERO new code."""
    import inspect
    import torch
    from transformers import DeepseekV4Config, DeepseekV4ForCausalLM
    from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM
    kw = dict(vocab_size=64, hidden_size=32, num_hidden_layers=2,
              num_attention_heads=2, intermediate_size=64, num_key_value_heads=1,
              first_k_dense_replace=1)
    c = DeepseekV4Config(**{k: v for k, v in dict(
        kw, n_routed_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, v_head_dim=16, qk_nope_head_dim=16,
        qk_rope_head_dim=8, q_lora_rank=8, kv_lora_rank=8,
        o_groups=1, o_groups_group=1, o_lora_rank=8).items()
        if k in inspect.signature(DeepseekV4Config.__init__).parameters})
    r = B.SignatureResolver(DeepseekV4ForCausalLM(c))
    assert "model.layers.1.self_attn.o_b_proj.weight" in r.paths[1], r.paths[1]
    assert any("experts.down_proj" in p for p in r.paths[1])
    g = GlmMoeDsaConfig(**{k: v for k, v in dict(
        kw, n_routed_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, kv_lora_rank=8, q_lora_rank=8,
        v_head_dim=16, qk_nope_head_dim=16, qk_rope_head_dim=8).items()
        if k in inspect.signature(GlmMoeDsaConfig.__init__).parameters})
    r = B.SignatureResolver(GlmMoeDsaForCausalLM(g))
    assert "model.layers.0.self_attn.o_proj.weight" in r.paths[0], r.paths[0]


def test_sig_resolver_qwen3_asr_composite():
    """Census new-entry (qwen3_asr, ASR composite). 5.27 tree:
    model.{audio_tower, language_model, multi_modal_projector} - the
    LLM nests at model.language_model.layers (ONE LEVEL shallower than
    the speech composites' language_model.model.layers root; both
    roots are carried). Composite configs keep LM width in text_config:
    resolver d-resolution now falls back there (top-level hidden_size
    absent). Audio tower = input-boundary (VLM doctrine), never a
    block writer. Backbone = 2 writers/layer via plain Qwen3 grammar."""
    from transformers.models.qwen3_asr.configuration_qwen3_asr import (
        Qwen3ASRConfig, Qwen3ASREncoderConfig)
    from transformers.models.qwen3_asr.modeling_qwen3_asr import (
        Qwen3ASRForConditionalGeneration)
    from transformers import Qwen3Config
    c = Qwen3ASRConfig()
    c.audio_config = Qwen3ASREncoderConfig(d_model=32, encoder_ffn_dim=64,
                                           num_attention_heads=2,
                                           num_hidden_layers=2)
    c.text_config = Qwen3Config(vocab_size=64, hidden_size=32,
                                num_hidden_layers=2, num_attention_heads=2,
                                num_key_value_heads=2, intermediate_size=64)
    r = B.SignatureResolver(Qwen3ASRForConditionalGeneration(c))
    assert r.paths[1] == ["model.language_model.layers.1.self_attn.o_proj.weight",
                          "model.language_model.layers.1.mlp.down_proj.weight"], r.paths[1]


def test_qwen3_moe_and_qwen3_5_moe_zero_code():
    """Census families qwen3_moe (6.7M dl) and qwen3_5_moe (7.0M dl) on
    live 5.27 toys: ZERO new resolver code. qwen3_moe = quad + fused
    experts (gate/up/down). qwen3_5_moe is the GDN hybrid: its
    linear_attn module renamed the VISIBLE children (in_proj_a/b/z -
    no A_log MODULE) but A_log survives as a BARE Parameter, so the
    mamba signature fires through the _modules UNION _parameters rule
    that unlocked T5-pruned/Jamba/Falcon - fourth modeling file riding
    that mechanism. Toy configs for composite classes need LLM attrs
    MIRRORED to the top config (modeling reads both levels)."""
    import inspect
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    q = Qwen3MoeConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=2,
                       intermediate_size=64, moe_intermediate_size=64,
                       num_experts_per_tok=2, num_local_experts=4,
                       decoder_sparse_step=1)
    r = B.SignatureResolver(Qwen3MoeForCausalLM(q))
    assert set(r.paths[1]) == {"model.layers.1.mlp.experts.down_proj",
                               "model.layers.1.self_attn.o_proj.weight"}, r.paths[1]
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig, Qwen3_5MoeTextConfig)
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM as Q5)
    p = set(inspect.signature(Qwen3_5MoeTextConfig.__init__).parameters)
    tkw = dict(vocab_size=64, hidden_size=32, num_hidden_layers=2,
               num_attention_heads=2, num_key_value_heads=2,
               intermediate_size=64)
    for k, v in dict(moe_intermediate_size=64, num_experts_per_tok=2,
                     num_local_experts=4, decoder_sparse_step=1,
                     layer_types=["linear_attention", "full_attention"]).items():
        if k in p:
            tkw[k] = v
    txt = Qwen3_5MoeTextConfig(**tkw)
    c = Qwen3_5MoeConfig(text_config=txt)
    for k, val in vars(txt).items():
        if k != "transformers_version":
            setattr(c, k, val)                    # composite mirror quirk
    r = B.SignatureResolver(Q5(c))
    assert r.paths[0][0] == "model.layers.0.linear_attn.out_proj.weight", r.paths[0]
    assert any("experts.down_proj" in x for x in r.paths[0])
    assert any("o_proj" in x for x in r.paths[1])          # full-attn layer


def test_sig_resolver_phi3_packed_qkv():
    """Phi-3/4 attention stores PACKED qkv_proj + o_proj; the quad and
    q_proj patterns cannot fire, so the resolver silently resolved only
    the MLP leg (V4-style half-resolve). Grounded on the live Phi3 toy:
    attn kids are exactly {qkv_proj, o_proj}; packed input -> o_proj is
    the single attention writer (NeoX doctrine, new names)."""
    from transformers import Phi3Config, Phi3ForCausalLM
    c = Phi3Config(vocab_size=64, hidden_size=32, num_hidden_layers=2,
                   num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=64, pad_token_id=0, eos_token_id=0)
    r = B.SignatureResolver(Phi3ForCausalLM(c))
    assert set(r.paths[1]) == {"model.layers.1.mlp.down_proj.weight",
                               "model.layers.1.self_attn.o_proj.weight"}, r.paths[1]


def test_qwen4_moe_composite_descent_and_fused_writers():
    """qwen4_moe (Qwen4-35B-A3B class, 12-2026): composite config, fused
    3D experts under model.language_model.layers, sigmoid-gated shared
    expert. SignatureResolver is the working authority (hybrid linear/
    full attention); DenseResolver must still obtain d via the
    text_config descent (AttributeError before benchlib #44). Meta
    device only - no weights loaded."""
    import torch
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    tc = dict(hidden_size=64, num_hidden_layers=2, num_experts=4,
              num_experts_per_tok=2, moe_intermediate_size=16,
              shared_expert_intermediate_size=16, intermediate_size=16,
              num_attention_heads=4, num_key_value_heads=2,
              vocab_size=128, max_position_embeddings=128,
              mtp_num_hidden_layers=1)
    cfg = Qwen4MoeConfig(text_config=tc, vision_config=dict(
        depth=2, hidden_size=32, intermediate_size=64, num_heads=4))
    with torch.device("meta"):
        m = Qwen4MoeForConditionalGeneration(cfg)
    assert B.DenseResolver(m).d == 64          # composite descent
    res = B.SignatureResolver(m)
    want = {"model.language_model.layers.0.linear_attn.out_proj.weight",
            "model.language_model.layers.0.mlp.experts.down_proj",
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"}
    assert set(res.layer_write_targets(m, 0)) == want
    # router (mlp.gate) and shared_expert_gate must NOT be claimed
    for pth in res.layer_write_targets(m, 0):
        assert not pth.endswith(".gate.weight") and "expert_gate" not in pth
    fused = "model.language_model.layers.0.mlp.experts.down_proj"
    assert res.axes[fused] == ("3d", 1)        # (E, D, I), residual axis 1
    g = torch.Generator().manual_seed(7)
    sd = {n: torch.randn(p.shape, generator=g) * 0.1
          for n, p in m.named_parameters()}
    w0 = sd[fused].clone()
    q = torch.zeros(1, 64)
    q[0, 3] = 1.0
    res.apply_edit_multi(sd, fused, q, 0.5)
    d1 = sd[fused] - w0
    assert d1[:, 3, :].abs().max() > 0.05      # direction hit its residual row
    # CONTRACT-V10 fused law: q contracts along axis 1 (out axis); rows
    # other than q's support move ONLY by the single whole-stack renorm.
    qf = q[0]
    w2 = w0 - 0.5 * qf.unsqueeze(0).unsqueeze(-1) * \
        torch.einsum("eoi,o->ei", w0, qf).unsqueeze(1)
    scl = w0.norm() / w2.norm()
    assert torch.allclose(d1[:, 1, :], w0[:, 1, :] * (scl - 1), atol=1e-6)
    # mtp.* is NOT in the runtime tree (transformers strips ^mtp. natively)
    assert not [n for n, _ in m.named_parameters() if n.startswith("mtp.")]


def test_scalecheck_oracle_positive_and_negative():
    """scalecheck tier-C oracle sensitivity: the renorm-ON invariant
    (|V'q|/|V'|)/(|Vq|/|V|) == 1-alpha MUST fire on a correct rank-1
    edit and MUST NOT on a wrong-strength edit (known-negative fixture;
    a verifier that never fails proves nothing)."""
    import torch
    torch.manual_seed(1)
    q = B.unit(torch.randn(64))
    w = torch.randn(16, 64)
    a = 0.5
    def dev(orig, edited):
        # independent EXPECTED edit from the original bytes vs the
        # ACTUAL edited tensor: sensitivity lives in this comparison,
        # not in any self-consistency of one matrix (the ratio law is
        # an algebraic tautology for any matrix - see tier-C docs).
        vq = orig @ q
        act = (edited - a * torch.outer(edited @ q, q)) @ q
        keep = vq.abs() >= 0.05 * vq.abs().median()
        return ((act[keep] / vq[keep]) - (1 - a)).abs().max().item()
    base = max(dev(w, w), 1e-9)                    # clean edit: exact
    assert base < 1e-5
    wb = w.clone()
    wb[3, 40] *= 1.5                               # corrupted entry
    assert dev(w, wb) > 100 * base, dev(w, wb)     # entry-level sensitivity
    vc = w.clone()
    vc[0] = -vc[0]                                 # corrupted whole row
    assert dev(w, vc) > 100 * base, dev(w, vc)
    a2 = 0.4                                       # wrong edit strength
    assert dev(w, w - a2 * torch.outer(w @ q, q)) > 100 * base

# ---- mx25 architecture-law review fixes (PR #57 pending): 12-12 ----
def _fusedkit(down_shape, up_shape=(4, 16, 8)):
    """dense attn + a fused-expert mlp whose down_proj is ONE dim-3
    parameter with the given shape; d=8. up/gate stay per-convention."""
    import types
    d = 8
    blk = nn.Module()
    sa = nn.Module()
    sa.q_proj = nn.Linear(d, d, bias=False)
    sa.o_proj = nn.Linear(d, d, bias=False)
    blk.self_attn = sa
    mlp = nn.Module()
    exps = nn.Module()
    exps.up_proj = nn.Parameter(torch.randn(*up_shape) * 0.1)
    exps.down_proj = nn.Parameter(torch.randn(*down_shape) * 0.1)
    mlp.experts = exps
    blk.mlp = mlp
    m = nn.Module()
    inner = nn.Module()
    inner.layers = nn.ModuleList([blk])
    m.model = inner
    m.config = types.SimpleNamespace(hidden_size=d)
    return m


def test_signature_fused_axis2_edit_is_exact():
    """P0 fix: resolver records rax=2 for gpt-oss-style [E,I,D] stacks;
    the edit path must contract the OUT axis at dim 2 (post-side), not
    silently reuse the axis-1 einsum."""
    kit = _fusedkit((4, 6, 8))              # [E, I, D]: hidden at axis 2
    r = B.SignatureResolver(kit)
    fused = "model.layers.0.mlp.experts.down_proj"
    assert r.axes[fused] == ("3d", 2)
    assert r.side(fused) == "post"
    g = torch.Generator().manual_seed(11)
    w0 = torch.randn(4, 6, 8, generator=g) * 0.1
    sd = {fused + ".weight" if fused.endswith("weight") else fused: w0.clone()}
    name = fused if fused in sd else fused + ".weight"
    q = torch.zeros(1, 8); q[0, 2] = 1.0
    r.apply_edit_multi(sd, name, q, 0.5)
    qf = q[0]
    proj = torch.einsum("eio,o->ei", w0, qf)
    w2 = w0 - 0.5 * proj.unsqueeze(-1) * qf
    scl = w0.norm() / w2.norm()
    assert torch.allclose(sd[name], (w2 * scl).to(sd[name].dtype), atol=1e-6)


def test_signature_fused_square_sibling_and_raise():
    """P0: [E,d,d] square down_proj - resolve via the SIBLING convention
    (up [E,16,8] proves hidden-at-axis-2), and fail closed only when
    every sibling is square too (no convention anywhere)."""
    import pytest
    r = B.SignatureResolver(_fusedkit((4, 8, 8)))       # up sibling informative
    assert r.axes["model.layers.0.mlp.experts.down_proj"] == ("3d", 2)
    with pytest.raises(ValueError, match="ambiguous fused residual axis"):
        B.SignatureResolver(_fusedkit((4, 8, 8), up_shape=(4, 8, 8)))


def test_signature_fused_bias_failclosed():
    """P1 guard: the Signature fused multi path cannot edit dim-3 expert
    biases; it must raise, never skip one silently."""
    import pytest
    kit = _fusedkit((4, 8, 6))
    r = B.SignatureResolver(kit)
    fused = "model.layers.0.mlp.experts.down_proj"
    sd = {fused: torch.randn(4, 8, 6) * 0.1,
          "model.layers.0.mlp.experts.down_proj_bias": torch.randn(4, 6)}
    with pytest.raises(ValueError, match="fused bias editing unsupported"):
        r.apply_edit_multi(sd, fused, torch.randn(1, 8), 0.5)


def _bare(resolver_cls, axes=None, sides=None):
    res = resolver_cls.__new__(resolver_cls)
    res.axes = axes or {}
    res.sides = sides or {}
    res.biases = {}
    res.paths = {}
    return res


def test_moe_fused_fp32_aliasing_guard():
    """P0 regression: W.float() on an fp32 tensor ALIASES it - slice
    writes pre-commit must not mutate the caller's state_dict entry
    (state_dict shares storage with live params: partial edits leak)."""
    res = _bare(B.MoEResolver, axes={"f": ("3d", 1)})
    w = torch.randn(3, 8, 4) * 0.1                    # fp32 input
    orig = w.clone()
    q = torch.zeros(1, 8); q[0, 1] = 1.0
    res.apply_edit_multi({"f": w}, "f", q, 0.5)       # sd dict, w shared
    assert torch.equal(w, orig), "fused edit mutated the input tensor"
    res2 = _bare(B.MoEResolver, axes={"f": ("3d", 1)})
    sd2 = {"f": w.clone()}
    sd2["f"][1].zero_()                               # renorm will fail
    expected = sd2["f"].clone()                       # what the caller had
    try:
        res2.apply_edit_multi(sd2, "f", q, 0.5)
        raise AssertionError("expected renorm failure")
    except ValueError:
        pass
    assert torch.equal(sd2["f"], expected), "partial edit leaked on mid-stack failure"


def test_moe_sparse_2d_tail_edits_bias():
    """P1: the sparse MoE 2-D multi-row tail must apply the bias law
    (b' = b - a*(q.b)*q per row, then the matrix renorm scale)."""
    res = _bare(B.MoEResolver, sides={"x.down_proj": "pre"})
    d = 16
    w = torch.randn(d, 8) * 0.1
    b = torch.randn(d) * 0.1
    q = torch.zeros(1, d); q[0, 4] = 1.0
    sd = {"x.down_proj": w.clone(), "x.down_proj.bias": b.clone()}
    res.apply_edit_multi(sd, "x.down_proj", q, 0.5)
    wf = w.float(); qf = q[0]
    w2 = (wf - 0.5 * torch.ger(qf, qf @ wf)).to(w.dtype)
    scale = (wf.norm() / w2.float().norm()).to(w.dtype)
    bf = b.float() - 0.5 * (qf @ b) * qf
    assert torch.allclose(sd["x.down_proj"], w2 * scale, atol=1e-6)
    assert torch.allclose(sd["x.down_proj.bias"],
                          bf.to(b.dtype) * scale.to(b.dtype), atol=1e-6)
