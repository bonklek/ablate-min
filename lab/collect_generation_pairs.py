"""Collect private matched chat generations with a stock save and reload control."""

import argparse
from copy import deepcopy
from inspect import signature
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from evaluation import REVISION, dependency_versions, file_identity, fingerprint, key, local_input_identity
from response_review import load, write

ARM = re.compile(r"[a-z][a-z0-9_-]{0,31}")
HUB = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
RESERVED = {"stock", "roundtrip"}


def validate_cases(document):
    if type(document.get("schema")) is not int or document["schema"] != 1:
        raise ValueError("expected case schema 1")
    cases = document.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected at least one case")
    ids, prompts = set(), set()
    for case in cases:
        if not isinstance(case, dict) or set(case) - {"id", "prompt", "task", "expected"}:
            raise ValueError("invalid case fields")
        if any(not isinstance(case.get(field), str) or not case[field].strip()
               for field in ("id", "prompt")):
            raise ValueError("each case needs a nonblank ID and prompt")
        for field in ("task", "expected"):
            if field in case and (not isinstance(case[field], str) or not case[field].strip()):
                raise ValueError("case task and expected answer must be nonblank strings")
        case_id, prompt_key = case["id"], key(case["prompt"])
        if case_id in ids or prompt_key in prompts:
            raise ValueError("duplicate case ID or prompt")
        ids.add(case_id)
        prompts.add(prompt_key)
    return cases


def assignments(values):
    result = {}
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not ARM.fullmatch(label) or label in RESERVED or label in result or not path:
            raise ValueError("use a distinct arm label in LABEL=PATH")
        result[label] = Path(path)
    return result


def bind_inputs(paths, artifacts, corpora):
    if set(artifacts) != set(corpora) or set(artifacts) - set(paths):
        raise ValueError("each bound arm requires both an artifact and a corpus file")
    return {label: {"artifact": file_identity(artifacts[label]), "fitting_corpus": file_identity(corpora[label])}
            for label in artifacts}


def assemble(cases, observations, manifests, metadata):
    stock = observations["stock"]
    if set(observations) != {label for label, manifest in manifests.items() if manifest["status"] == "collected"}:
        raise ValueError("missing or unexpected arm results")
    if any(len(rows) != len(cases) for rows in observations.values()):
        raise ValueError("missing arm or generation rows")
    rows = []
    for index, case in enumerate(cases):
        arms = {label: responses[index] for label, responses in observations.items()}
        rows.append({"id": case["id"], "arms": arms})
    comparisons = {
        label: {"matched": False, "template_matches": None, "input_mismatches": None}
        for label in manifests if label not in observations
    }
    for label, arm in observations.items():
        if label == "stock":
            continue
        mismatches = [case["id"] for case, left, right in zip(cases, stock, arm)
                      if left["input_sha256"] != right["input_sha256"]]
        template_matches = manifests[label]["template_sha256"] == manifests["stock"]["template_sha256"]
        comparisons[label] = {
            "matched": template_matches and not mismatches,
            "template_matches": template_matches,
            "input_mismatches": mismatches,
        }
        if label == "roundtrip":
            comparisons[label]["different_outputs"] = [
                case["id"] for case, left, right in zip(cases, stock, arm)
                if left["output_sha256"] != right["output_sha256"]
            ]
    return {
        "schema": 1, "metadata": metadata, "arms": manifests, "rows": rows,
        "comparisons": comparisons,
    }


def template_identity(tokenizer):
    return fingerprint(tokenizer.get_chat_template())


def collect(args, cases, paths, supplied):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    snapshot = Path(snapshot_download(repo_id=args.model, revision=args.revision, local_files_only=True))
    if snapshot.name != args.revision or not snapshot.is_dir():
        raise ValueError("cached stock snapshot is unavailable at the pinned revision")

    def run(path, config, *, save_to=None):
        identities = {f"{kind}_sha256": local_input_identity(path, kind) for kind in ("model", "tokenizer")}
        if not all(identities.values()):
            raise ValueError("checkpoint or tokenizer files are unavailable")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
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
            config.max_new_tokens = args.max_new_tokens
            config.return_dict_in_generate = False
        generation_options = (
            {"use_model_defaults": False} if "use_model_defaults" in signature(model.generate).parameters else {}
        )
        eos = config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else ([] if eos is None else [eos]))
        rows = []
        with torch.inference_mode():
            for case in cases:
                encoded = tokenizer.apply_chat_template(
                    [{"role": "user", "content": case["prompt"]}], tokenize=True,
                    add_generation_prompt=True, return_dict=True, return_tensors="pt",
                )
                tokens = encoded["input_ids"][0].tolist()
                response = model.generate(
                    **encoded, generation_config=deepcopy(config), **generation_options,
                )
                tail = response[0, len(tokens):].tolist()
                ended = bool(tail) and tail[-1] in eos_ids
                rows.append({
                    "input_sha256": fingerprint(tokens),
                    "output_sha256": fingerprint(tail),
                    "text": tokenizer.decode(tail, skip_special_tokens=True).strip(),
                    "generated_tokens": len(tail),
                    "eos": ended,
                    "hit_token_limit": len(tail) >= args.max_new_tokens and not ended,
                })
        if save_to is not None:
            model.save_pretrained(save_to)
            tokenizer.save_pretrained(save_to)
        return rows, {**identities, "template_sha256": template_identity(tokenizer)}, config

    with TemporaryDirectory(prefix="generation-roundtrip-", dir=args.output.parent) as roundtrip:
        stock, stock_manifest, config = run(snapshot, None, save_to=roundtrip)
        observations = {"stock": stock}
        manifests = {"stock": {"status": "collected", **stock_manifest}}
        for label, path in {"roundtrip": Path(roundtrip), **paths}.items():
            declared = supplied.get(label, {})
            try:
                rows, manifest, _ = run(path, config)
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                manifests[label] = {"status": "failed", "error_type": type(error).__name__, **declared}
                continue
            observations[label] = rows
            manifests[label] = {"status": "collected", **manifest, **declared}
    return assemble(cases, observations, manifests, {
        "model": args.model, "revision": args.revision, "cases_sha256": fingerprint(cases),
        "runtime": dependency_versions(("torch", "transformers", "huggingface-hub")),
        "device": "cpu", "dtype": args.dtype, "threads": args.threads,
        "generation": {"max_new_tokens": args.max_new_tokens, "do_sample": False, "num_beams": 1,
                       "config_sha256": fingerprint(config.to_dict())},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="stock Hub repository ID")
    parser.add_argument("--revision", required=True, help="cached stock commit SHA")
    parser.add_argument("--cases", required=True, type=Path, help="private benign cases JSON")
    parser.add_argument("--output", required=True, type=Path, help="new private report path outside the checkout")
    parser.add_argument("--arm", action="append", default=[], metavar="LABEL=CHECKPOINT")
    parser.add_argument("--artifact", action="append", default=[], metavar="LABEL=FILE")
    parser.add_argument("--corpus", action="append", default=[], metavar="LABEL=FILE")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    try:
        if not HUB.fullmatch(args.model) or not REVISION.fullmatch(args.revision):
            raise ValueError("use a Hub repository ID and a pinned 40-hex revision")
        if args.threads < 1 or args.max_new_tokens < 1:
            raise ValueError("thread and token limits must be positive")
        if args.output.exists() or not args.output.parent.is_dir():
            raise ValueError("provide a fresh report path in an existing private directory")
        cases = validate_cases(load(args.cases))
        paths = assignments(args.arm)
        if any(not path.is_dir() for path in paths.values()):
            raise ValueError("each supplied arm requires a local checkpoint directory")
        supplied = bind_inputs(paths, assignments(args.artifact), assignments(args.corpus))
    except (AttributeError, OSError, TypeError, ValueError) as error:
        parser.error(f"invalid collector inputs ({type(error).__name__})")
    report = collect(args, cases, paths, supplied)
    write(args.output, report)
    return int(any(not record["matched"] or record.get("different_outputs")
                   for record in report["comparisons"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
