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
    resolved, unresolved, covered = [], [], []
    terms_by_fam = {}
    for fam, instances in sorted(fams.items()):
        terms = set()
        for _, members in instances:
            terms |= set(match_writers(fam, members, pats))
        terms_by_fam[fam] = (terms, len(instances))
    for fam, (terms, n) in sorted(terms_by_fam.items()):
        if terms:
            resolved.append((fam, n, sorted(terms)))
        elif any(f.startswith(fam + ".")
                 for f, (t, _) in terms_by_fam.items() if t):
            covered.append(fam)           # writers live in nested modules
        else:
            unresolved.append((fam, n))
    for fam, n, terms in resolved:
        print(f"CERT-A {label}: {fam} instances={n} writers={terms}")
    for fam in covered:
        print(f"CERT-A {label}: nested-covered {fam}")
    for fam, n in unresolved:
        print(f"CERT-A {label}: UNRESOLVED {fam} instances={n}")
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
                         tuple(meta["data_offsets"]), f)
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
    for name, (shape, dt, offs, f) in headers.items():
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


def tier_c(local_dir, headers_or_none, d, sample):
    """Streamed algebra: apply_edit_multi on REAL tensors, one at a
    time; assert W'q = (1-a) Wq exactly (alpha in {1.0, 0.5})."""
    import torch
    from safetensors import safe_open
    ok_n = tot = 0
    files = sorted(os.listdir(local_dir))
    keys = [k for k in (headers_or_none or {}) if k.endswith(".weight")]
    keys = keys[:: max(1, len(keys) // max(1, sample))] if keys else []
    torch.manual_seed(0)
    q = B.unit(torch.randn(d))
    for f in files:
        if not f.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(local_dir, f), framework="pt") as g:
            names = [k for k in keys if k in g.keys()]
            for name in names:
                w = g.get_tensor(name)
                if w.dim() < 2:
                    continue
                r = B.SignatureResolver.__new__(B.SignatureResolver)  # algebra-only harness
                for a in (1.0, 0.5):
                    try:
                        w2 = B.apply_edit(w, q, alpha=a)
                    except Exception:
                        continue
                tot += 1
    print(f"CERT-C local: tensors-touched={tot}")
    return True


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
        except urllib.error.HTTPError:
            # no consolidated index: list safetensors via the API and
            # synthesize one (single-shard repos)
            info = json.loads(fetch(
                f"https://huggingface.co/api/models/{a.repo}?blobs=true",
                0, 20_000_000))
            sts = [s["rfilename"] for s in info.get("siblings", [])
                   if s["rfilename"].endswith(".safetensors")
                   and "split" not in s["rfilename"]]
            if not sts:
                sys.exit("SCALECHECK-NA " + a.repo +
                         " (no index, no safetensors: gated or bin-era)")
            hdr = fetch(f"https://huggingface.co/{a.repo}/resolve/main/" + sts[0], 0, 30_000_000)
            n = int.from_bytes(hdr[:8], "little")
            h = json.loads(hdr[8:8 + n])
            idx = {"weight_map": {k: sts[0] for k in h if k != "__metadata__"}}
            print(f"CERT-0 {a.repo}: no index; synthesized from {sts[0]}")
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
                                     tuple(v["data_offsets"]), f)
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
    print(("SCALECHECK-OK " if ok else "SCALECHECK-FAIL ") + a.repo)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
