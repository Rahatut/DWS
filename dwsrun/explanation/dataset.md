`dwsrun/dataset.py` is the **data bridge** between the generated dataset package (`dwsbench`) and the evaluation harness (`dwsrun`). It handles deterministic data loading, subsampling, simulator replay, and state-history lookups.

---

### 1. Deterministic Hashing & File Integrity

* **`stable_hash(*parts)`:** Uses the first 48 bits (`[:12]` hex chars) of a SHA-256 digest rather than Python's built-in `hash()`, which is randomized per process (`PYTHONHASHSEED`). Every module in `dwsrun` (`views.py`, `prompts.py`, `mock.py`, `dataset.py`) relies on `stable_hash` so sampling, entity renamings, and option shuffles are 100% reproducible across machines and Python sessions.
* **`load_rows(path)` & `sha256_file(path)`:** Streams JSONL records from the generated dataset and computes the full file's SHA-256 checksum (used by `runner.py` to lock results to an exact dataset version via `context_id`).

---

### 2. Order-Independent Subsampling (`select`)

`select` filters the full dataset down to the subset requested by your YAML config's `select:` block:

1. **`instance_ids`**: Filters to an explicit allowlist of story IDs (useful for debugging specific edge cases).
2. **`spec_regex`**: Filters by matching a regex against `row["spec"]["spec_id"]` (e.g., selecting only specific difficulty tiers or parameter cells).
3. **`per_spec`**: Groups rows by `spec_id`, sorts each group by `stable_hash(seed, r["instance_id"])`, and takes the top `per_spec` stories. Sorting by a hash of `(seed, instance_id)` guarantees you get the exact same stratified subset for a given seed even if lines in `dataset.jsonl` are reordered.

---

### 3. Simulator Replay & World Indexing

A dataset row splits a story into two phases:

* **`setup`**: Initial placement events (e.g., `put`) establishing the starting world state.
* **`body`**: Subsequent state-modifying events (`move`, `undo`, `redo`, `narrate`).
* **`step_gold`**: A precomputed list of dictionaries (`item -> place`) recording the ground-truth world state after every single event (`len(setup) + len(body)` total entries).

Three helper functions expose this timeline to the rest of the codebase:

* **`replay(row)`:** Reconstructs `Universe` and `Event` objects from the JSON row and runs them through `dwsbench.core.runner.run(...)` to obtain a full `Trace` object (cached in `_CACHE` by `instance_id`). `views.py` uses this `Trace` when re-rendering sentences into alternative wording packs (`terse`, `formal`, `log`, `json`, etc.).
* **`world_index(row, upto)`:** Converts a `body`-relative step count `upto` (where `None` means all body events) into the zero-based index into `step_gold` (`len(row["setup"]) - 1 + k`). When `upto=0`, it points to the final `setup` state right before any `body` events occur.
* **`history(row, item, upto)`:** Slices `step_gold` up to `world_index(row, upto)` and extracts the timeline of locations for a single `item`. Both `probes.py` (to count `prefix_T` state transitions) and `score.py` (to diagnose `initial` vs. `stale` errors and compute `lag`) depend directly on this sequence.