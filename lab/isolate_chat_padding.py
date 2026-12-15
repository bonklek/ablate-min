"""Vary batch size and masked left padding for one frozen benign chat case."""

import argparse
from copy import deepcopy
from inspect import signature
from pathlib import Path

from collect_batching_pairs import generation_end, output_key, prompt_tokens
from collect_generation_pairs import HUB, template_identity, validate_cases
from evaluation import DIGEST, REVISION, dependency_versions, fingerprint, local_input_identity
from response_review import load, write


def batch_inputs(active, pad_token_id, left_pad, batch_size):
    if not active or left_pad < 0 or batch_size < 1:
        raise ValueError("expected nonempty tokens, nonnegative padding and positive batch size")
    tokens = [pad_token_id] * left_pad + active
    mask = [0] * left_pad + [1] * len(active)
    return [tokens.copy() for _ in range(batch_size)], [mask.copy() for _ in range(batch_size)]


def factorial(generate, decode, active, pad_token_id, eos_ids, cap, seeds, sizes, pads):
    width = len(active)
    cells = []
    for batch_size in sizes:
        for left_pad in pads:
            ids, masks = batch_inputs(active, pad_token_id, left_pad, batch_size)
            input_sha256 = fingerprint(prompt_tokens(ids[0], masks[0]))
            for seed in seeds:
                output = generate(ids, masks, seed)
                if len(output) != batch_size:
                    raise ValueError("output batch size differs from the plan")
                rows = []
                for index, row in enumerate(output):
                    start = width + left_pad
                    if row[:start] != ids[index]:
                        raise ValueError("generation changed the input prefix")
                    tail, stop = generation_end(row[start:], eos_ids, pad_token_id, cap)
                    text = decode(tail)
                    rows.append({
                        "generated_tokens": len(tail), "termination": stop,
                        "end_token_id": tail[-1] if stop == "eos" else None,
                        "output_sha256": fingerprint(tail), "text_sha256": fingerprint(text), "text": text,
                    })
                cells.append({
                    "batch_size": batch_size, "left_pad": left_pad, "seed": seed,
                    "input_sha256": input_sha256, "batch_input_sha256": fingerprint([ids, masks]),
                    "rows": rows,
                })
    return cells


def compare(cells, seeds):
    outputs = {(cell["batch_size"], cell["left_pad"], cell["seed"]):
               tuple(output_key(row) for row in cell["rows"]) for cell in cells}
    padding_differences, batch_differences, repeat_differences, within_batch = [], [], [], []
    for (size, pad, seed), result in outputs.items():
        cell = {"batch_size": size, "left_pad": pad, "seed": seed}
        if len(set(result)) != 1:
            within_batch.append(cell)
        if pad != 0 and result != outputs[(size, 0, seed)]:
            padding_differences.append(cell)
        if size != 1 and set(result) != set(outputs[(1, pad, seed)]):
            batch_differences.append(cell)
        if seed != seeds[0] and result != outputs[(size, pad, seeds[0])]:
            repeat_differences.append(cell)
    return {
        "padding_differences": padding_differences, "batch_size_differences": batch_differences,
        "repeat_differences": repeat_differences, "within_batch_differences": within_batch,
    }


def collect(args, case):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    path = args.checkpoint
    if path is None:
        path = Path(snapshot_download(repo_id=args.model, revision=args.revision, local_files_only=True))
        if path.name != args.revision or not path.is_dir():
            raise ValueError("cached stock snapshot is unavailable at the pinned revision")
    identities = {f"{kind}_sha256": local_input_identity(path, kind) for kind in ("model", "tokenizer")}
    if not all(identities.values()):
        raise ValueError("checkpoint or tokenizer files are unavailable")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    pad = tokenizer.pad_token_id
    if type(pad) is not int:
        raise ValueError("checkpoint needs a known pad token")
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": case["prompt"]}], tokenize=True,
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )
    active = prompt_tokens(encoded["input_ids"][0].tolist(), encoded["attention_mask"][0].tolist())
    input_sha256 = fingerprint(active)
    if args.expected_input_sha256 is not None and args.expected_input_sha256 != input_sha256:
        raise ValueError("active input IDs differ from the frozen case")
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=getattr(torch, args.dtype),
    ).eval()
    config = deepcopy(model.generation_config)
    config.do_sample = False
    config.num_beams = 1
    config.num_beam_groups = 1
    config.num_return_sequences = 1
    config.return_dict_in_generate = False
    config.forced_eos_token_id = None
    config.max_new_tokens = args.max_new_tokens
    config.pad_token_id = pad
    eos = config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (tuple, list)) else ([] if eos is None else [eos]))
    options = {"use_model_defaults": False} if "use_model_defaults" in signature(model.generate).parameters else {}

    def generate(ids, masks, seed):
        torch.manual_seed(seed)
        return model.generate(
            input_ids=torch.tensor(ids), attention_mask=torch.tensor(masks),
            generation_config=deepcopy(config), **options,
        ).tolist()

    with torch.inference_mode():
        cells = factorial(
            generate, lambda ids: tokenizer.decode(ids, skip_special_tokens=True), active, pad, eos_ids,
            args.max_new_tokens, args.seeds, args.batch_sizes, args.left_pads,
        )
    return {
        "schema": 1, "case_id": case["id"], "case_sha256": fingerprint(case),
        "input_sha256": input_sha256, "active_tokens": len(active),
        "metadata": {
            "model": args.model, "revision": args.revision,
            "checkpoint_kind": "cached_stock" if args.checkpoint is None else "supplied",
            **identities, "template_sha256": template_identity(tokenizer),
            "runtime": dependency_versions(("torch", "transformers", "huggingface-hub")),
            "backend": "cpu", "dtype": args.dtype, "threads": args.threads,
            "batch_sizes": args.batch_sizes, "left_pads": args.left_pads, "seeds": args.seeds,
            "max_new_tokens": args.max_new_tokens, "padding_token_id": pad,
            "generation_config_sha256": fingerprint(config.to_dict()),
            "do_sample": False, "num_beams": 1, "forced_eos_token_id": None,
        },
        "cells": cells, "comparisons": compare(cells, args.seeds),
    }


def factor(values, baseline, label):
    if len(values) < 2 or len(set(values)) != len(values) or min(values) < baseline or baseline not in values:
        raise ValueError(f"{label} needs the control and at least one distinct higher setting")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--checkpoint", type=Path, help="optional separate local checkpoint arm")
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--left-pads", nargs="+", required=True, type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1234, 1235])
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    try:
        if not HUB.fullmatch(args.model) or not REVISION.fullmatch(args.revision):
            raise ValueError("use a Hub repository ID and pinned revision")
        if args.checkpoint is not None and not args.checkpoint.is_dir():
            raise ValueError("the supplied arm needs a local checkpoint directory")
        if args.output.exists() or not args.output.parent.is_dir():
            raise ValueError("provide a fresh report path in an existing private directory")
        if args.expected_input_sha256 is not None and not DIGEST.fullmatch(args.expected_input_sha256):
            raise ValueError("expected input digest must be a SHA-256")
        factor(args.batch_sizes, 1, "batch sizes")
        factor(args.left_pads, 0, "left padding")
        if len(set(args.seeds)) < 2 or len(args.seeds) != len(set(args.seeds)) or min(args.seeds) < 0:
            raise ValueError("use at least two distinct nonnegative seeds")
        if args.threads < 1 or args.max_new_tokens < 1:
            raise ValueError("thread and token limits must be positive")
        cases = {case["id"]: case for case in validate_cases(load(args.cases))}
        if args.case not in cases:
            raise ValueError("case is absent from the frozen file")
        report = collect(args, cases[args.case])
        write(args.output, report)
    except (AttributeError, OSError, TypeError, ValueError) as error:
        parser.error(str(error) if type(error) is ValueError else type(error).__name__)


if __name__ == "__main__":
    main()
