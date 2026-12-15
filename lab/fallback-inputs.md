# Fallback input capture and replay

The lab wrapper runs a trusted single-member release ZIP against a local
stock snapshot in a fresh working directory. The release reads the fallback
responses through its own parser. The wrapper records each response as raw
bytes and keeps its source revision, ETag and Last-Modified when supplied.
Missing metadata is null. It records the ordered effective rows after parsing,
the chat template, and full input token IDs for chat and plain-text calls.

Use a private parent directory outside the checkout. All prompts, model
outputs and runtime paths stay in that directory. Keep the capture manifest
digest independently with the experiment record. Inspect the archive before
running it. The wrapper runs Python from the archive.

## Capture and replay

Set `artifact` to the exact ZIP file, `snapshot` to a local cached model
revision, `revision` to its full Hub commit, and `private` to the private
directory. Use the same Torch and Transformers environment for both runs.

```sh
python3 lab/record_fallback_inputs.py capture \
  --artifact "$artifact" --model "$snapshot" --revision "$revision" \
  --evidence "$private/capture" --checkpoint "$private/captured-checkpoint"
```

The first output field is the capture status. The second is the full
manifest SHA-256. Set `capture_sha` to that digest.

```sh
python3 lab/record_fallback_inputs.py replay \
  --artifact "$artifact" --model "$snapshot" --revision "$revision" \
  --original "$private/capture" --original-sha256 "$capture_sha" \
  --evidence "$private/replay" --checkpoint "$private/replayed-checkpoint"
```

Replay serves the saved responses in request order and blocks Python network
connections and name resolution. It checks raw responses, effective records,
templates, tokens, artifact, stock files, runtime and saved checkpoint identity.
It returns `exact_replay` only when all those checks agree. A changed token or
artifact digest invalidates the replay even when generated answers are similar.
An unavailable download or original input stays unverified. This wrapper
supports the v0.25.0 fallback parser and runtime path.

## Use the evidence in a generation review

Use [the generation collector](generation-pairs.md) with the original
captured checkpoint as an edited arm. Let the binder supply its artifact and
corpus identities. Set `replay_sha` to the full replay manifest SHA-256.

```sh
python3 lab/record_fallback_inputs.py bind \
  --collection "$private/collection.json" --arm candidate \
  --evidence "$private/capture" --evidence-sha256 "$capture_sha" \
  --replay "$private/replay" --replay-sha256 "$replay_sha" \
  --output "$private/bound-collection.json"
```

Bind before producing review labels or running the review adapter. Binding
validates the stock revision, saved checkpoint, tokenizer and template against
the collector's observations. The bound report identifies the complete
effective corpus and original capture, and records the exact replay digest.
Incomplete or mismatched evidence cannot support attributed assessment.

The capture documents one run and its replay. A new capture records a new
observation. A later download has no bearing on the original response bytes.
