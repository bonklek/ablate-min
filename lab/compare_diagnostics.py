"""Compare lab sweep diagnostics, stored tensors, and file digests independently."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ARMS = {"v7": ("L",), "v8": ("L", "src"), "v9": ("L", "k")}
LIMITS = {"dro": 5e-3, "kl": 5e-3, "alpha": 1e-3}
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
CHUNK = 1024 * 1024


def _value(obj, key, path):
    if not isinstance(obj, dict) or key not in obj:
        raise ValueError(f"{path}.{key}: missing key")
    return obj[key]


def _rows(rows, path, *, empty=False):
    if not isinstance(rows, list) or not (rows or empty):
        raise ValueError(f"{path}: expected {'a' if empty else 'a nonempty'} list")
    return rows


def _number(obj, key, path):
    value = _value(obj, key, path)
    if type(value) not in (int, float):
        raise ValueError(f"{path}.{key}: expected finite number")
    try:
        if math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ValueError(f"{path}.{key}: expected finite number")


def _identity(row, fields, path):
    values = []
    for field in fields:
        value = _value(row, field, path)
        valid = value in ("beh", "con") if field == "src" else (
            type(value) is int and value >= int(field != "block")
        )
        if not valid:
            raise ValueError(f"{path}.{field}: invalid identifier")
        values.append(value)
    return tuple(values)


def _index(rows, fields, metrics, path, *, empty=False):
    result = {}
    for i, row in enumerate(_rows(rows, path, empty=empty)):
        row_path = f"{path}[{i}]"
        ident = _identity(row, fields, row_path)
        if ident in result:
            raise ValueError(f"{row_path}: duplicate row identifier {ident}")
        result[ident] = {key: _number(row, key, row_path) for key in metrics}
    return result


def check_diagnostics(reference, observed, arm):
    """Use the original thresholds and arm-specific selection conditions."""
    fields = ARMS[arm]
    matrices = {}
    bakes = {}
    winners = {}
    try:
        for side, raw in (("reference", reference), ("observed", observed)):
            if arm == "v9":
                rows = _value(raw, "rows", side)
                path = f"{side}.rows"
            else:
                rounds = _rows(_value(raw, "rounds", side), f"{side}.rounds")
                if len(rounds) != 1:
                    raise ValueError(f"{side}.rounds: expected one sweep, found {len(rounds)}")
                rows = rounds[0]
                path = f"{side}.rounds[0]"
            matrices[side] = _index(rows, fields, ("dro", "kl"), path)

            baked = _value(raw, "baked", side)
            baked_path = f"{side}.baked"
            baked_fields = ("block", "k") if arm == "v9" else ("block",)
            bakes[side] = _index(baked, baked_fields, ("alpha",), baked_path, empty=True)
            blocks = [ident[0] for ident in bakes[side]]
            if len(set(blocks)) != len(blocks):
                raise ValueError(f"{baked_path}.block: duplicate baked block")
            if arm == "v8":
                winners[side] = _value(raw, "winner", side)
                if winners[side] not in ("beh", "con"):
                    raise ValueError(f"{side}.winner: invalid estimator")
        ref, obs = matrices["reference"], matrices["observed"]
        row_errors = [f"observed sweep row {key}: missing" for key in sorted(ref.keys() - obs.keys())]
        row_errors += [f"observed sweep row {key}: unexpected" for key in sorted(obs.keys() - ref.keys())]
        if row_errors:
            return {"status": "fail", "errors": row_errors}
        if arm == "v7" and list(ref) != list(obs):
            return {"status": "fail", "errors": ["observed.rounds[0]: row order differs"]}
        old_bakes, new_bakes = bakes["reference"], bakes["observed"]
        if len(old_bakes) != len(new_bakes):
            return {"status": "fail", "errors": [
                f"observed.baked: expected {len(old_bakes)} rows, found {len(new_bakes)}"]}
        bake_errors = [
            f"observed.baked[{i}].{field}: differs"
            for i, (old, new) in enumerate(zip(old_bakes, new_bakes))
            for field, old_value, new_value in zip(baked_fields, old, new)
            if old_value != new_value
        ]
        if bake_errors:
            return {"status": "fail", "errors": bake_errors}
    except ValueError as exc:
        return {"status": "fail", "errors": [str(exc)]}
    errors = []
    worst = dict.fromkeys(LIMITS, 0.0)
    for old, new, name, metrics in (
        (ref, obs, "sweep", ("dro", "kl")),
        (old_bakes, new_bakes, "baked", ("alpha",)),
    ):
        for row, values in old.items():
            for key in metrics:
                error = abs(values[key] - new[row][key])
                if not math.isfinite(error):
                    errors.append(f"observed {name} row {row}.{key}: non-finite difference")
                    continue
                worst[key] = max(worst[key], error)
                if error >= LIMITS[key]:
                    errors.append(f"observed {name} row {row}.{key}: outside tolerance")
    if arm == "v8" and winners["reference"] != winners["observed"]:
        errors.append("observed.winner: estimator differs")
    return {"status": "fail" if errors else "pass", "errors": errors, "worst_absolute_delta": worst}


def report(diagnostics):
    return {"schema": 1, "diagnostic_parity": diagnostics,
            "parameter_equality": {"status": "unmeasured"},
            "file_identity": {"status": "unmeasured"}}


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            # Parameter keys can contain arbitrary fixture input. Export only
            # a digest when the duplicate is not a known diagnostic key.
            safe = key if key in {"L", "src", "k", "dro", "kl", "block", "alpha", "winner",
                                  "rounds", "rows", "baked"} else hashlib.sha256(
                                      key.encode()).hexdigest()
            raise ValueError(f"JSON key {safe}: duplicate key")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=_json_pairs)


def _checksum(file, count, whole=None):
    digest = hashlib.sha256()
    while count:
        chunk = file.read(min(count, CHUNK))
        if not chunk:
            raise ValueError("truncated file data")
        digest.update(chunk)
        if whole is not None:
            whole.update(chunk)
        count -= len(chunk)
    return digest.hexdigest()


def file_id(path):
    with Path(path).open("rb") as file:
        size = file.seek(0, 2)
        file.seek(0)
        return {"sha256": _checksum(file, size), "bytes": size}


def _shard_paths(checkpoint):
    path = Path(checkpoint)
    if path.is_file() and path.suffix == ".safetensors":
        return {path.name: path}, None
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if not index.is_file():
            single = path / "model.safetensors"
            if single.is_file():
                return {single.name: single}, None
            raise ValueError("checkpoint needs a model safetensors file or shard index")
    else:
        index = path
    try:
        weights = _value(read_json(index), "weight_map", "index")
    except (OSError, ValueError):
        raise ValueError("invalid checkpoint shard index") from None
    if not isinstance(weights, dict) or not weights:
        raise ValueError("index.weight_map: expected nonempty object")
    paths = {}
    for name in weights.values():
        if (not isinstance(name, str) or Path(name).name != name
                or not name.endswith(".safetensors")):
            raise ValueError("index.weight_map: invalid shard name")
        entry = index.parent / name
        if not entry.is_file():
            raise ValueError("index.weight_map: missing shard")
        paths[name] = entry
    return paths, weights


def _tensor_meta(tensor, length):
    if not isinstance(tensor, dict):
        raise ValueError("invalid tensor metadata")
    shape, dtype, offsets = (tensor.get(key) for key in ("shape", "dtype", "data_offsets"))
    if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
        raise ValueError("invalid tensor shape")
    if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
        raise ValueError("unknown tensor dtype")
    if (not isinstance(offsets, list) or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)):
        raise ValueError("invalid tensor data offsets")
    start, end = offsets
    if not 0 <= start <= end <= length or end - start != math.prod(shape) * DTYPE_BYTES[dtype]:
        raise ValueError("invalid tensor payload length")
    return start, end, tuple(shape), dtype


def _tensors(path):
    with path.open("rb") as file:
        size = file.seek(0, 2)
        file.seek(0)
        prefix = file.read(8)
        header_size = int.from_bytes(prefix, "little")
        if not 2 <= header_size <= min(size - 8, 100_000_000):
            raise ValueError("invalid safetensors header length")
        raw_header = file.read(header_size)
        shard_digest = hashlib.sha256(prefix + raw_header)
        header = json.loads(raw_header, object_pairs_hook=_json_pairs)
        if not isinstance(header, dict):
            raise ValueError("invalid safetensors header")
        offset = 8 + header_size
        tensors = []
        for name, tensor in header.items():
            if name != "__metadata__":
                start, end, shape, dtype = _tensor_meta(tensor, size - offset)
                tensors.append((start, end, name, shape, dtype))
        result = {}
        previous = 0
        for start, end, name, shape, dtype in sorted(tensors):
            if start != previous:
                raise ValueError("safetensors payload is not contiguous")
            file.seek(offset + start)
            result[name] = (shape, dtype, _checksum(file, end - start, whole=shard_digest))
            previous = end
        if not result or offset + previous != size or file.read(1):
            raise ValueError("safetensors payload is incomplete")
    return result, {"sha256": shard_digest.hexdigest(), "bytes": size}


def checkpoint(path):
    paths, weights = _shard_paths(path)
    parameters = {}
    placement = defaultdict(set)
    files = []
    for name, shard in paths.items():
        tensors, identity = _tensors(shard)
        if parameters.keys() & tensors.keys():
            raise ValueError("duplicate stored tensor across shards")
        parameters.update(tensors)
        placement[name].update(tensors)
        files.append(identity)
    if weights is not None and ({name: shard for shard, names in placement.items()
                                 for name in names} != weights):
        raise ValueError("index.weight_map: shard contents differ from index")
    return parameters, sorted(files, key=lambda file: file["sha256"])


def compare_checkpoints(left, right):
    resolved = []
    for path, side in ((left, "left"), (right, "right")):
        try:
            resolved.append(checkpoint(path))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {"status": "unmeasured", "errors": [f"{side}: invalid checkpoint file"]}, None
        except ValueError as exc:
            return {"status": "unmeasured", "errors": [f"{side}: {exc}"]}, None
    (old, old_files), (new, new_files) = resolved
    errors = []
    for name in sorted(old.keys() | new.keys()):
        if old.get(name) != new.get(name):
            digest = hashlib.sha256(name.encode()).hexdigest()
            errors.append(f"stored tensor {digest}: payload or metadata differs")
    weights = {"status": "fail" if errors else "pass", "errors": errors,
               "left_tensor_count": len(old), "right_tensor_count": len(new)}
    files = {"status": "pass" if old_files == new_files else "fail",
             "scope": "model_tensor_files", "left": old_files, "right": new_files}
    return weights, files


def runtime_result(arm, reference_path, observed):
    try:
        reference = read_json(reference_path)
        diagnostics = check_diagnostics(reference, observed, arm)
    except (OSError, UnicodeError, json.JSONDecodeError):
        diagnostics = {"status": "fail", "errors": ["could not read diagnostic JSON"]}
    except ValueError as exc:
        diagnostics = {"status": "fail", "errors": [str(exc)]}
    print("PARITY-DETAILS", json.dumps(report(diagnostics), allow_nan=False))
    if "worst_absolute_delta" in diagnostics:
        delta = diagnostics["worst_absolute_delta"]
        print(f"PARITY {arm} worst_dro={delta['dro']:.5f} worst_kl={delta['kl']:.5f} "
              f"alpha_gap={delta['alpha']:.4f}")
    passed = diagnostics["status"] == "pass"
    print("PARITY-OK" if passed else "PARITY-FAIL")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("reference")
    parser.add_argument("observed")
    parser.add_argument("--checkpoints", nargs=2, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--files", nargs=2, metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    try:
        diagnostics = check_diagnostics(read_json(args.reference), read_json(args.observed), args.arm)
    except (OSError, UnicodeError, json.JSONDecodeError):
        diagnostics = {"status": "fail", "errors": ["could not read diagnostic JSON"]}
    except ValueError as exc:
        diagnostics = {"status": "fail", "errors": [str(exc)]}
    evidence = report(diagnostics)
    comparisons = [diagnostics]
    if args.checkpoints:
        parameters, files = compare_checkpoints(*args.checkpoints)
        evidence["parameter_equality"] = parameters
        if files and not args.files:
            evidence["file_identity"] = files
        comparisons.append(parameters)
        if files and not args.files:
            comparisons.append(files)
    if args.files:
        try:
            left, right = (file_id(path) for path in args.files)
            files = {"status": "pass" if left == right else "fail", "scope": "explicit_files",
                     "left": [left], "right": [right]}
        except OSError:
            files = {"status": "unmeasured", "errors": ["could not read comparison files"]}
        evidence["file_identity"] = files
        comparisons.append(files)
    print(json.dumps(evidence, indent=2, allow_nan=False))
    return 0 if all(item["status"] == "pass" for item in comparisons) else 1


if __name__ == "__main__":
    sys.exit(main())
