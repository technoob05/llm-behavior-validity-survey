# Presence gate proof
Run `lean formal/InputPresence.lean` with Lean 4.35.0 (core only).
Run `python analysis/test_public_core_inputs.py -v` for synthetic local checks.

The model encodes each expected file name as a roster index with state missing, empty, directory or nonempty. The gate accepts iff all roster slots are nonempty; any failing expected slot is rejected; other slots cannot change the result. The 109 count is 24 + 84 + 1. Python tests exercise the actual `require_inputs` gate for each of 109 names independently in three bad states (327 cases), then restore the fixture and check success.

This is a model of file presence under a stable filesystem, not a proof of Python equivalence, actual corpus integrity, file contents, hashes, data provenance, analysis reproducibility or research claims. No real raw dataset is read or downloaded.
