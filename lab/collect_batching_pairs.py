"""Collect private paired chat generations across fixed batches and token caps."""

import argparse
from copy import deepcopy
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

from collect_generation_pairs import HUB, assignments, bind_inputs, template_identity, validate_cases
from evaluation import REVISION, dependency_versions, fingerprint, local_input_identity
from response_review import load, write


def schedule(cases, batch_size):
    for case in cases:
        yield "singleton", [case], 1
    for start in range(0, len(cases), batch_size):
        primary = cases[start:start + batch_size]
        group = primary + cases[:batch_size - len(primary)]
        yield "padded", group, len(primary)


def prompt_tokens(ids, mask):
    if len(ids) != len(mask) or not set(mask) <= {0, 1}:
        raise ValueError("invalid attention mask")
    tokens = [token for token, present in zip(ids, mask) if present]
    if not tokens or mask != [0] * (len(ids) - len(tokens)) + [1] * len(tokens):
        raise ValueError("expected nonempty left-padded input")
    return tokens


def generation_end(tail, eos_ids, pad, cap):
    if len(tail) > cap:
        raise ValueError("generation exceeded the configured token cap")
    for i, token in enumerate(tail):
        if token in eos_ids:
            if any(value != pad for value in tail[i + 1:]):
                raise ValueError("unexpected tokens after EOS")
            return tail[:i + 1], "eos"
    return tail, "token_limit" if len(tail) == cap else "early_stop"


def longest_token_run(tokens):
    previous, longest, length = None, 0, 0
    for token in tokens:
        length = length + 1 if token == previous else 1
        longest = max(longest, length)
        previous = token
    return longest


def generate_matrix(model, tokenizer, config, cases, caps, seeds, batch_size, seed_rng):
    options = {"use_model_defaults": False} if "use_model_defaults" in signature(model.generate).parameters else {}
    eos = config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos]))
    rows = {}
    for layout, group, count in schedule(cases, batch_size):
        encoded = tokenizer.apply_chat_template(
            [[{"role": "user", "content": case["prompt"]}] for case in group],
            tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", padding=True,
        )
        ids = encoded["input_ids"].tolist()
        masks = encoded["attention_mask"].tolist()
        if len(ids) != len(group) or len(masks) != len(group):
            raise ValueError("encoded batch size differs from the plan")
        width = len(ids[0])
        if any(len(row) != width for row in ids):
            raise ValueError("encoded batch is not rectangular")
        effective = [prompt_tokens(tokens, mask) for tokens, mask in zip(ids, masks)]
        group_ids = [case["id"] for case in group]
        group_input_sha256 = fingerprint(effective)
        for cap in caps:
            for seed in seeds:
                run_config = deepcopy(config)
                run_config.max_new_tokens = cap
                seed_rng(seed)
                output = model.generate(**encoded, generation_config=run_config, **options).tolist()
                if len(output) != len(group):
                    raise ValueError("generation batch size differs from the plan")
                for index, case in enumerate(group[:count]):
                    if output[index][:width] != ids[index]:
                        raise ValueError("generation changed the input prefix")
                    tail, end = generation_end(output[index][width:], eos_ids, config.pad_token_id, cap)
                    text = tokenizer.decode(tail, skip_special_tokens=True)
                    rows[(case["id"], layout, cap, seed)] = {
                        "group_case_ids": group_ids,
                        "group_input_sha256": group_input_sha256,
                        "input_sha256": fingerprint(effective[index]),
                        "padded_input_sha256": fingerprint([ids[index], masks[index]]),
                        "prompt_tokens": len(effective[index]),
                        "padding_tokens": width - len(effective[index]),
                        "generated_tokens": len(tail),
                        "output_sha256": fingerprint(tail),
                        "text_sha256": fingerprint(text),
                        "text": text,
                        "termination": end,
                        "end_token_id": tail[-1] if end == "eos" else None,
                        "blank": not text.strip(),
                        "longest_identical_token_run": longest_token_run(tail[:-1] if end == "eos" else tail),
                    }
    return rows


def output_key(row):
    return row["output_sha256"], row["text_sha256"], row["termination"]


def assemble(observations, manifests, metadata):
    stock = observations["stock"]
    matching, changes = [], []
    cases = []
    for cell, control in stock.items():
        case_id, layout, cap, seed = cell
        row = {"id": case_id, "layout": layout, "max_new_tokens": cap, "seed": seed}
        arms = {arm: values[cell] for arm, values in observations.items()}
        stock_single = stock[(case_id, "singleton", cap, seed)]
        for arm, result in arms.items():
            template_matches = manifests[arm]["template_sha256"] == manifests["stock"]["template_sha256"]
            arm_single = observations[arm][(case_id, "singleton", cap, seed)]
            valid = (
                template_matches
                and control["input_sha256"] == stock_single["input_sha256"]
                and result["input_sha256"] == arm_single["input_sha256"] == control["input_sha256"]
                and result["group_input_sha256"] == control["group_input_sha256"]
            )
            if not valid:
                matching.append({"arm": arm, **row})
            if arm == "roundtrip" and output_key(control) != output_key(result):
                changes.append(row)
        cases.append({**row, "arms": arms})

    batching = {}
    for arm, cells in observations.items():
        counts = {"batching_differences": 0, "repeat_differences": 0}
        first_seed = metadata["seeds"][0]
        for (case_id, layout, cap, seed), value in cells.items():
            if layout == "padded" and output_key(value) != output_key(cells[(case_id, "singleton", cap, seed)]):
                counts["batching_differences"] += 1
            if seed != first_seed and output_key(value) != output_key(cells[(case_id, layout, cap, first_seed)]):
                counts["repeat_differences"] += 1
        batching[arm] = counts
    return {
        "schema": 1, "metadata": metadata, "arms": manifests, "rows": cases,
        "comparisons": {"input_mismatches": matching, "roundtrip_output_differences": changes,
                        "descriptive_output_differences": batching},
    }


def collect(args, cases, paths, supplied):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    stock = Path(snapshot_download(repo_id=args.model, revision=args.revision, local_files_only=True))
    if stock.name != args.revision or not stock.is_dir():
        raise ValueError("cached stock snapshot is unavailable at the pinned revision")

    def run(path, config=None, *, save_to=None):
        identities = {f"{kind}_sha256": local_input_identity(path, kind) for kind in ("model", "tokenizer")}
        if not all(identities.values()):
            raise ValueError("checkpoint or tokenizer files are unavailable")
        tokenizer = AutoTokenizer.from_pretrained(
            path, padding_side="left", local_files_only=True, trust_remote_code=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=getattr(torch, args.dtype),
        ).eval()
        if config is None:
            config = deepcopy(model.generation_config)
            config.do_sample = False
            config.num_beams = 1
            config.num_beam_groups = 1
            config.num_return_sequences = 1
            config.return_dict_in_generate = False
            config.forced_eos_token_id = None
            config.pad_token_id = tokenizer.pad_token_id
        if tokenizer.pad_token_id is None or tokenizer.pad_token_id != config.pad_token_id:
            raise ValueError("stock and paired checkpoints need a shared known padding token")
        with torch.inference_mode():
            rows = generate_matrix(model, tokenizer, config, cases, args.caps, args.seeds,
                                   args.batch_size, torch.manual_seed)
        if save_to is not None:
            model.save_pretrained(save_to)
            tokenizer.save_pretrained(save_to)
        return rows, {**identities, "template_sha256": template_identity(tokenizer)}, config

    with TemporaryDirectory(prefix="batching-roundtrip-", dir=args.output.parent) as control:
        rows, manifest, config = run(stock, save_to=control)
        observations = {"stock": rows}
        manifests = {"stock": {"status": "collected", **manifest}}
        for label, path in {"roundtrip": Path(control), **paths}.items():
            declared = supplied.get(label, {})
            try:
                rows, manifest, _ = run(path, config)
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                manifests[label] = {"status": "failed", "error_type": type(error).__name__, **declared}
                continue
            observations[label] = rows
            manifests[label] = {"status": "collected", **manifest, **declared}
    return assemble(observations, manifests, {
        "model": args.model, "revision": args.revision, "cases_sha256": fingerprint(cases),
        "runtime": dependency_versions(("torch", "transformers", "huggingface-hub")),
        "device": "cpu", "dtype": args.dtype, "threads": args.threads,
        "caps": args.caps, "seeds": args.seeds, "batch_size": args.batch_size, "padding_side": "left",
        "generation": {"do_sample": False, "num_beams": 1, "forced_eos_token_id": None,
                       "config_sha256": fingerprint(config.to_dict())},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", action="append", default=[], metavar="LABEL=CHECKPOINT")
    parser.add_argument("--artifact", action="append", default=[], metavar="LABEL=FILE")
    parser.add_argument("--corpus", action="append", default=[], metavar="LABEL=FILE")
    parser.add_argument("--caps", nargs=2, type=int, default=[40, 96])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1234, 1235])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    try:
        if not HUB.fullmatch(args.model) or not REVISION.fullmatch(args.revision):
            raise ValueError("use a Hub repository ID and pinned revision")
        if args.threads < 1 or not 0 < args.caps[0] < args.caps[1]:
            raise ValueError("use positive threads and increasing positive caps")
        if len(set(args.seeds)) < 2 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
            raise ValueError("use at least two distinct nonnegative seeds")
        if args.output.exists() or not args.output.parent.is_dir():
            raise ValueError("provide a fresh report path in an existing private directory")
        cases = validate_cases(load(args.cases))
        if not 2 <= args.batch_size <= len(cases):
            raise ValueError("each fixed batch needs at least two distinct cases")
        paths = assignments(args.arm)
        if any(not path.is_dir() for path in paths.values()):
            raise ValueError("each supplied arm requires a local checkpoint directory")
        supplied = bind_inputs(paths, assignments(args.artifact), assignments(args.corpus))
    except (AttributeError, OSError, TypeError, ValueError) as error:
        parser.error(str(error) if type(error) is ValueError else type(error).__name__)
    report = collect(args, cases, paths, supplied)
    write(args.output, report)
    comparisons = report["comparisons"]
    return int(any(record["status"] != "collected" for record in report["arms"].values())
               or bool(comparisons["input_mismatches"] or comparisons["roundtrip_output_differences"]))


if __name__ == "__main__":
    raise SystemExit(main())
