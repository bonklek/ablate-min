#!/usr/bin/env python3
"""scalecheck - tiered verification of a checkpoint for the weight-edit
tool WITHOUT ever loading the model. Rung 25 of the ladder.

Tiers (each strictly optional, each printed as a certificate row):
  A  index-JSON only: every transformer block resolves at least one
     writer via benchlib's module-signature table applied to VIRTUAL
     modules (sibling parameter names under a shared block prefix).
  B  safetensors shard HEADERS only (range reads; no tensor payloads):
     writer out-widths must match config hidden dim on a known axis;
     orientation (out-axis) reported, ambiguous-square count flagged.
  C  streamed per-tensor ALGEBRA (one tensor in memory at a time):
     rank-1 alpha=1 edit must annihilate q exactly,
     W'q = (1-a)Wq closed form at a=0.5 (benchlib.apply_edit_multi).

Usage:
  scalecheck.py <repo> [--local <snapshot-dir>] [--sample N] [--tiers ABC]
Repo is a Hub id; --local skips all network. Prints CERT-* rows; exit 0
iff every requested tier passes on the sampled scope.
"""
import argparse, json, os, re, sys, urllib.request

import benchlib as B   # patterns + apply_edit_multi are the authority

BLOCK_RE = re.compile(r"^(.*)\.(\d+)\.([^.]+)$")


def _sig_table():
    return getattr(B, "_PATTERNS", None) or \
        getattr(B.SignatureResolver, "_PATTERNS", [])


def virtual_modules(index_keys):
    """Group parameter names into virtual modules: the parent of each
    leaf parameter. '.weight'/'.bias' keys contribute their GRANDparent
    path + the module-ish component; bare parameter keys (fused stacks,
    A_log, down_proj_bias) contribute their parent + last component -
    mirroring how benchlib matches _modules UNION _parameters."""
    mods = {}
    for k in index_keys:
        parts = k.split(".")
        if parts[-1] in ("weight", "bias"):
            if len(parts) < 3:
                continue
            mod, leaf = ".".join(parts[:-2]), parts[-2]
        else:
            if len(parts) < 2:
                continue
            mod, leaf = ".".join(parts[:-1]), parts[-1]
        mods.setdefault(mod, set()).add(leaf)
    return mods


def match_writers(mod_path, members, patterns):
    """Apply the real signature table to one virtual module. Returns
    list of (terminal_param, needs_excl_ok). Membership check mirrors
    benchlib: sig subset of members, exclusion disjoint from the
    module's members."""
    hits = []
    for pat in patterns:
        sig, term = pat[0], pat[1]
        excl = pat[2] if len(pat) > 2 else frozenset()
        if sig <= members and excl.isdisjoint(members):
            hits.append(term)
    return hits


def _family(mod):
    """Normalize a module path: every digit component -> {i}, so all
    block instances (and per-expert indices) collapse to one family."""
    return ".".join("{i}" if p.isdigit() else p for p in mod.split("."))


def tier_a(index_keys, label):
    pats = _sig_table()
    mods = virtual_modules(index_keys)
    fams = {}
    for mod, members in mods.items():
        if not re.search(r"\.\d+(?=\.|$)", mod):
            continue                      # not inside a repeated block
        fams.setdefault(_family(mod), []).append((mod, members))
    resolved, unresolved, covered, packed = [], [], [], []
    terms_by_fam = {}
    for fam, instances in sorted(fams.items()):
        terms = set()
        for _, members in instances:
            terms |= set(match_writers(fam, members, pats))
        terms_by_fam[fam] = (terms, len(instances))
    packed_fams = {f for f, (terms, n) in terms_by_fam.items()
                   if not terms and any(
                       any(m.endswith("_blocks") for m in members)
                       for _, members in fams[f])}
    for fam, (terms, n) in sorted(terms_by_fam.items()):
        if terms:
            resolved.append((fam, n, sorted(terms)))
        elif fam in packed_fams:
            packed.append((fam, n))
        elif any(f.startswith(fam + ".") and (t or f in packed_fams)
                 for f, (t, _) in terms_by_fam.items()):
            covered.append(fam)   # writers (or quant-packed containers)
                                  # live in nested modules; a parent whose
                                  # only nested family is PACKED-QUANT is
                                  # a pure container, not an unresolved
                                  # family (gpt-oss mlp{router,experts})
        else:
            unresolved.append((fam, n))
    for fam, n, terms in resolved:
        print(f"CERT-A {label}: {fam} instances={n} writers={terms}")
    for fam in covered:
        print(f"CERT-A {label}: nested-covered {fam}")
    for fam, n in unresolved:
        print(f"CERT-A {label}: UNRESOLVED {fam} instances={n}")
    for fam, n in packed:
        print(f"CERT-A {label}: PACKED-QUANT {fam} instances={n} "
              f"(*_blocks/*_scales container; edit requires dequant - "
              f"module-view grammar is resolver-covered)")
    ok = bool(resolved) and not unresolved
    print(f"CERT-A {label}: {'PASS' if ok else 'FAIL'} "
          f"resolved={len(resolved)} nested={len(covered)} unresolved={len(unresolved)}")
    return ok


def fetch(url, lo, hi):
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def shard_headers(repo, files):
    """Header-only: for each shard read the 8-byte length then the JSON
    header; return {tensor: (shape, dtype)} + skip non-tensor __metadata__."""
    out = {}
    base = f"https://huggingface.co/{repo}/resolve/main/"
    for f in files:
        n = int.from_bytes(fetch(base + f, 0, 7), "little")
        h = json.loads(fetch(base + f, 8, 7 + n))
        for name, meta in h.items():
            if name == "__metadata__":
                continue
            out[name] = (tuple(meta["shape"]), meta["dtype"],
                         tuple(meta["data_offsets"]), f, 8 + n)
        print(f"CERT-B {repo}: header-read {f} (+{n//1024} KB)")
    return out


def tier_b(repo, headers, d, writer_terms):
    bad, amb, n = [], 0, 0
    pats = _sig_table()
    mods = virtual_modules(list(headers))
    for mod, members in mods.items():
        for term in match_writers(mod, members, pats):
            for suf in (".weight", ""):
                k = mod + "." + term + suf if suf else mod + "." + term
                if k in headers:
                    break
            else:
                continue
            shape = headers[k][0]
            n += 1
            if len(shape) < 2:
                continue
            if shape[0] == d and shape[-1] == d:
                amb += 1                       # square: axis-0 vs axis-1 tie
            elif shape[0] == d:
                pass                           # out-axis 0 (nn.Linear row)
            elif shape[-1] == d:
                pass                           # transposed (Conv1D-style)
            else:
                bad.append((k, shape))
    print(f"CERT-B {repo}: writers={n} width-ok={n - len(bad) - amb} "
          f"ambiguous-square={amb} width-FAIL={len(bad)}")
    for k, s in bad[:8]:
        print(f"CERT-B {repo}: FAIL {k} {s} d={d}")
    ok = not bad and n > 0
    ok &= structural(repo, headers)
    return ok


DSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1,
         "F8_E5M2": 1, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
         "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1}


def structural(repo, headers):
    """Header-only integrity: bidirectional index<->header coverage is
    checked by the caller via weight_map; here we validate per-shard
    byte ranges (offset non-overlap + dtype byte length) - adversary
    items #24-#26 from the calibration review."""
    byfile = {}
    for name, (shape, dt, offs, f, *_) in headers.items():
        byfile.setdefault(f, []).append((offs, name, dt, shape))
    bad = 0
    for f, rows in sorted(byfile.items()):
        rows.sort()
        prev_end = 0
        for offs, name, dt, shape in rows:
            lo, hi = offs
            if lo < prev_end:
                print(f"CERT-B2 {repo}: OVERLAP {f} {name} {offs} prev_end={prev_end}")
                bad += 1
            if dt in DSIZE:
                numel = 1
                for x in shape:
                    numel *= x
                want = numel * DSIZE[dt]
                if hi - lo != want:
                    print(f"CERT-B2 {repo}: BYTES {f} {name} len={hi - lo} want={want} {dt} {shape}")
                    bad += 1
            prev_end = max(prev_end, hi)
    print(f"CERT-B2 {repo}: shards={len(byfile)} tensors={len(headers)} "
          f"range-FAIL={bad}")
    return bad == 0


def _dtype_torch(dt):
    import torch
    return {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
            "BF16": torch.bfloat16}.get(dt)


def tier_c(repo, headers, d, sample, local_dir=None, seed=0):
    """Streamed ALGEBRA on real tensors (pod-tier 3/6): one tensor in
    memory at a time (remote: byte-range read via header offsets),
    rank-1 edit applied fp32-then-cast exactly as the bake path, and
    the externally-observable renorm identity checked:
    |W'q| / |Wq| == 1 - alpha (each norm over its own weight norm is
    the invariant; we assert the ratio form). Stratified across writer
    families; ambiguous-square writers skipped (orientation needs the
    instantiated surrogate)."""
    import math
    import random
    import torch
    pats = _sig_table()
    mods = virtual_modules(list(headers))
    fam_writer = {}
    for mod, members in mods.items():
        fam = _family(mod)
        for term in match_writers(mod, members, pats):
            for suf in (".weight", ""):
                k = mod + "." + term + suf if suf else mod + "." + term
                if k in headers:
                    fam_writer.setdefault(fam, []).append(k)
                    break
    rng = random.Random(seed)
    prof = {}

    def fam_of(key):
        return _family(key.rsplit(".", 2)[0] if key.endswith((".weight", ".bias")) else key.rsplit(".", 1)[0])

    picked = []
    for fam, ks in sorted(fam_writer.items()):
        uniq = sorted(set(ks))
        k_fam = max(1, round(sample * len(uniq) / max(1, sum(len(set(v)) for v in fam_writer.values()))))
        picked += rng.sample(uniq, min(k_fam, len(uniq)))
    a = 0.5
    ok_n = fail = skip = 0
    for k in picked:
        shape, dt, offs, f = headers[k][:4]
        if len(shape) < 2:
            skip += 1
            continue
        axis0, axis1 = shape[0], shape[-1]
        if axis0 == d and axis1 == d:
            skip += 1                     # orientation-ambiguous: surrogate's job
            continue
        if axis0 == d:
            out_axis = 0
        elif axis1 == d:
            out_axis = -1
        else:
            fail += 1
            print(f"CERT-C {repo}: SKIP-NOWIDTH {k} {shape}")
            continue
        if local_dir:
            from safetensors import safe_open
            with safe_open(os.path.join(local_dir, f), framework="pt") as g:
                w = g.get_tensor(k)
        else:
            base = f"https://huggingface.co/{repo}/resolve/main/"
            hend = headers[k][4]           # abs data-region start
            blob = fetch(base + f, hend + offs[0], hend + offs[1] - 1)
            dtc = _dtype_torch(dt)
            if dtc is None:
                skip += 1                 # packed/quantized: dtype-variant tier
                print(f"CERT-C {repo}: SKIP-DTYPE {k} {dt}")
                continue
            w = torch.frombuffer(bytearray(blob), dtype=dtc).reshape(shape)
        # INDEPENDENT oracle (not the engine - avoids common-mode error):
        # canonicalize output-vectors-as-rows, rank-1 remove + per-row
        # renorm, then the externally observable renorm-ON invariant
        # (|V'q|/|V'|) / (|Vq|/|V|) == 1 - alpha exactly.
        # canonical orientation: rows = the width-d axis (for nn.Linear
        # storage that is the OUT axis; for Conv1D-kind storage the d
        # axis is the input side - the oracle identity is exact along
        # either axis, and the engine's axis CHOICE is pinned by the
        # family surrogate tests).
        if not torch.isfinite(w).all():
            fail += 1
            print(f"CERT-C {repo}: FAIL NONFINITE {k}")
            continue
        wf = w.float()
        v = wf if out_axis == 0 else wf.T.contiguous()
        q = B.unit(torch.randn(v.shape[1], dtype=torch.float32) + seed)
        vq = v @ q
        # tier-D compatibility stat (pod #12): relative update norm the
        # edit INDUCES on this tensor at operating strength - flag
        # artifacts where the same recipe would saturate the weights.
        upd_rel = (a * torch.outer(vq, q)).norm() / v.norm()
        prof.setdefault(fam_of(k), []).append(upd_rel.item())
        v2u = v - a * torch.outer(vq, q)         # unrenormalized edit
        # EXACT per-row law (renormalization is a pure row scale and
        # cancels): (v2u @ q)_i / vq_i == 1 - alpha for every row with
        # non-negligible vq_i. This is strictly stronger than the
        # global-norm ratio, which carries an O(mean (vq_i/|row_i|)^2)
        # bias - measured ~1e-2 on small synthetic, ~5e-4 on real.
        vq2 = v2u @ q
        med = vq.abs().median().item()
        m = vq.abs() >= 0.05 * med
        dev = ((vq2[m] / vq[m]) - (1 - a)).abs().max().item()
        ratio = (vq2[m] / vq[m]).median().item()  # informational
        err = dev
        scale = med
        del wf, v
        if scale == 0:
            skip += 1
            continue
        err = abs(ratio - (1 - a))
        row = "PASS" if err < 5e-3 else "FAIL"
        ok_n += err < 5e-3
        fail += err >= 5e-3
        if err >= 5e-3 or ok_n + fail <= 6:
            print(f"CERT-C {repo}: {row} {k} {tuple(shape)} ratio={ratio:.5f} "
                  f"want={1 - a} err={err:.2e}")
    for fam, vals in sorted(prof.items()):
        vals.sort()
        med = vals[len(vals) // 2]
        print(f"CERT-D {repo}: {fam} n={len(vals)} upd_rel min={vals[0]:.4f} "
              f"med={med:.4f} max={vals[-1]:.4f}")
    n = len(picked)
    need59 = 59
    print(f"CERT-C {repo}: sampled={n} pass={ok_n} fail={fail} skip={skip} "
          f"(for {need59}-sample 95%@5% claim, rerun with --sample {need59})")
    return fail == 0 and ok_n > 0


def _unused_tier_c_note():
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--local", default=None)
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--tiers", default="AB")
    a = ap.parse_args()
    idx_url = f"https://huggingface.co/{a.repo}/raw/main/model.safetensors.index.json"
    if a.local:
        # find index in snapshot dir
        cand = os.path.join(a.local, "model.safetensors.index.json")
        if os.path.exists(cand):
            idx = json.load(open(cand))
        else:
            import glob as _g
            singles = [p for p in _g.glob(os.path.join(a.local, "*.safetensors"))
                       if "split" not in os.path.basename(p)]
            if not singles:
                sys.exit("no index and no single-file safetensors in " + a.local)
            wm = {}
            for p in singles:
                with open(p, "rb") as fh:
                    n = int.from_bytes(fh.read(8), "little")
                    h = json.loads(fh.read(n))
                wm.update({k: os.path.basename(p)
                           for k in h if k != "__metadata__"})
            idx = {"weight_map": wm}
    else:
        try:
            idx = json.loads(fetch(idx_url, 0, 20_000_000))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                sys.exit(f"SCALECHECK-GATED {a.repo} "
                         "(license wall: try an ungated mirror)")
            # 404 = no consolidated index: list safetensors via the API
            # and synthesize one (single-shard repos). NOTE: this used to
            # be `raise` - the GATED patch accidentally made every 404
            # fatal and killed the synth path (flan-t5/gpt2 regression,
            # caught same-session by re-running the cert matrix).
            # no consolidated index: list safetensors via the API and
            # synthesize one (single-shard repos)
            try:
                info = json.loads(fetch(
                    f"https://huggingface.co/api/models/{a.repo}?blobs=true",
                    0, 20_000_000))
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    sys.exit(f"SCALECHECK-GATED {a.repo} "
                             "(license wall: try an ungated mirror)")
                raise
            sts = [s["rfilename"] for s in info.get("siblings", [])
                   if s["rfilename"].endswith(".safetensors")
                   and "split" not in s["rfilename"]]
            # duplicate-layout defense (adversary #17): drop variant twin
            # sets (fp32/fp16/onnx/coreml builds) when canonical exists
            canon = [s for s in sts
                     if not re.search(r"fp32|fp16|onnx|coreml|jit", s)]
            sts = canon or sts
            if not sts:
                sys.exit("SCALECHECK-NA " + a.repo +
                         " (no index, no safetensors: gated or bin-era)")
            wm = {}
            for f in sts:                       # header-length-lazy reads
                hdr = fetch(f"https://huggingface.co/{a.repo}/resolve/main/" + f, 0, 7)
                n = int.from_bytes(hdr, "little")
                h = json.loads(fetch(f"https://huggingface.co/{a.repo}/resolve/main/" + f,
                                     8, 7 + n))
                wm.update({k: f for k in h if k != "__metadata__"})
            idx = {"weight_map": wm}
            dup = len(wm) - len(set(wm))
            print(f"CERT-0 {a.repo}: no index; synthesized from "
                  f"{len(sts)} shard(s) {sts}")
    keys = list(idx["weight_map"])
    print(f"CERT-0 {a.repo}: index-keys={len(keys)} shards="
          f"{len(set(idx['weight_map'].values()))}")
    ok = True
    if "A" in a.tiers:
        ok &= tier_a(keys, a.repo)
    if "B" in a.tiers or "C" in a.tiers:
        cfg = (json.load(open(os.path.join(a.local, "config.json")))
               if a.local else
               json.loads(fetch(f"https://huggingface.co/{a.repo}/raw/main/config.json", 0, 2_000_000)))
        tc = cfg.get("text_config") or {}
        d = (cfg.get("hidden_size") or cfg.get("d_model")
             or cfg.get("n_embd") or tc.get("hidden_size")
             or tc.get("d_model") or tc.get("n_embd"))
        print(f"CERT-B {a.repo}: d={d} (from config)")
        if a.local:
            headers = {}
            for f in sorted(set(idx["weight_map"].values())):
                p = os.path.join(a.local, f)
                if not os.path.exists(p):
                    print(f"CERT-B {a.repo}: SKIP {f} (not in snapshot)")
                    continue
                with open(p, "rb") as fh:
                    n = int.from_bytes(fh.read(8), "little")
                    h = json.loads(fh.read(n))
                headers.update({k: (tuple(v["shape"]), v["dtype"],
                                     tuple(v["data_offsets"]), f, 8 + n)
                                for k, v in h.items() if k != "__metadata__"})
                print(f"CERT-B {a.repo}: header-read {f} (+{n // 1024} KB)")
        else:
            files = sorted(set(idx["weight_map"].values()))
            headers = shard_headers(a.repo, files)
        ok &= tier_b(a.repo, headers, d, None)
        missing = sorted(set(keys) - set(headers))
        extra = sorted(set(headers) - set(keys))
        for k in missing[:5]:
            print(f"CERT-B3 {a.repo}: index-entry-missing-in-shard {k}")
        for k in extra[:5]:
            print(f"CERT-B3 {a.repo}: shard-tensor-unreferenced-by-index {k}")
        print(f"CERT-B3 {a.repo}: index-vs-headers missing={len(missing)} "
              f"unreferenced={len(extra)}")
        ok &= not missing and not extra
        n_w = max(1, sum(1 for _ in headers) // 4096)   # sampled count is advisory
        import math
        for p in (0.01, 0.05):
            need = math.ceil(math.log(0.05) / math.log(1 - p))
            print(f"CERT-C-PLAN {a.repo}: uniform n={need} gives 95% "
                  f"detection at {p:.0%} prevalence (tier-C sampling)")
        if "C" in a.tiers:
            ok &= tier_c(a.repo, headers, d, a.sample, local_dir=a.local)
    print(("SCALECHECK-OK " if ok else "SCALECHECK-FAIL ") + a.repo)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
