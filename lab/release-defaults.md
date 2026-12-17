# Release defaults

Run `python3 tools/audit_release_defaults.py` in a clone with pinned tags.
The inventory reads Git objects and archive members. It never runs the
release or contacts a dataset server. Inspect the release audit warnings
under `review`. Tag contents cannot prove historical download attribution.

The checkout column assumes the tag root as working directory.
The standalone column assumes an empty directory plus the tagged artifact.
The inventory recognizes the local file opens and fallback calls in the
reviewed releases. It is a static inventory. Inspect control flow again
before adding tags. A required file with a different name stays missing.
A fetch requirement has no digest until the actual request succeeds.

## Measuring checkpoint identity

Use a fresh directory for each release and mode. Preserve the exact filenames.
Keep the model snapshot and destination outside that directory. Do not copy
an override into the standalone directory. Record missing files and failed
requests as outcomes. Keep fixes and retries under separate conditions.

Record the script digest, working directory mode and ordered effective input
digest. Keep fetch evidence with the run. See [fallback input capture](fallback-inputs.md)
for supported archives. Pin the model revision and runtime. Check the full
saved manifest and weight file hashes independently. Matching input hashes
alone cannot establish equal weights. Keep fixed-input results separate.
