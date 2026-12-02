`dwsrun/runner.py` is the **execution engine** of the evaluation harness. It ties together dataset selection, prompt rendering, model inference, output parsing, and error classification into a fault-tolerant, resumable, and reproducible pipeline.

---

### 1. Reproducibility & Resumability Guards

Before running any inference, `runner.py` sets up strict safeguards so sweeps can be paused, resumed, sharded across multiple GPUs/machines, and audited later:

* **Context Hashing (`context_id`):** Computes a 12-character SHA-1 hash of `dataset_sha256` + `seed`. Because the seed determines entity renamings, few-shot examples, and option ordering, `run_plan` checks `load_results(out_dir)` and refuses to run if `out_dir` already contains results from a different dataset or seed.
* **Append-Only JSONL & Automatic Resume (`load_results` & `todo`):**
* Results are written line-by-line to `results.shard{shard[0]}.jsonl` and flushed after every chunk (`chunk = 32`).
* On restart, `load_results` indexes existing rows by `"{vid}|{probe_id}|{sample}"`. Any prompt already completed without an error is skipped (`todo`), while any prompt that previously recorded an `"error"` is automatically re-queued and overwritten upon rerun.


* **Provenance Metadata (`variants.json` & `manifest.shardN.json`):** Records redacted config settings, dataset SHA-256, Git commit hashes for both the dataset generator (`git_dwsbench`) and the harness (`git_harness`), and installed library versions (`torch`, `transformers`, `PyYAML`, `bitsandbytes`).

---

### 2. Model-Grouped Sweep Execution (`run_plan`)

Rather than loading and unloading heavy models repeatedly, `run_plan` groups all experiment variants (`by_model`) by the underlying model they use:

1. **Lazy Model Loading:** A backend (`make_backend(plan.models[model])`) is only instantiated if a model actually has unfinished `todo` prompts. Once all variants for that model finish, `backend.close()` is called to free GPU VRAM before moving to the next model.
2. **Sharding Support:** `variants = plan.variants[shard[0]::shard[1]]` allows splitting a large sweep across parallel workers (e.g., `shard=(0, 4)` through `(3, 4)`), each writing to its own `results.shard{i}.jsonl` file.
3. **Chunked Dispatch:** Splits `todo` prompts into batches of `chunk` (default `32`):
* If `decode.mode == "choice_logprob"`, calls `backend.score_choices(reqs)`.
* Otherwise, calculates per-request dynamic token limits via `decode.budget(...)` and calls `backend.generate(reqs, decode, budgets)`.



---

### 3. End-to-End Scoring & Serialization (`_line`)

For every individual completion (`sample` $i$) returned in `gen.texts`, `_line` produces a self-contained JSON record combining experiment metadata, raw model outputs, and diagnostic scores:

* **Error Short-Circuit:** If `gen.error` is set (e.g., an API timeout in `OpenAICompatBackend`), it logs `"category": "error"` and `"correct": None` without crashing the run.
* **Choice vs. Generative Resolution:**
* **`choice_logprob`:** Selects the winning candidate using `gen.scores_norm` (if `choice_score == "mean"`) or `gen.scores` (if `"sum"`), maps candidates back to canonical place names via `inverse`, and stores the full score distributions (`scores` and `scores_norm`).
* **Generative (`greedy` / `sample`):** Runs `parse(...)` to extract the predicted place name from the raw text, then maps it back to the canonical dataset name (`orig = back(place)`).


* **Error Diagnosis:** Calls `classify(row, probe, orig)` (from `score.py`) to attach `correct`, `category` (`correct`, `stale`, `ignored_history`, `other_item`, etc.), and `lag`.

---

### 4. Pre-Flight Cost Estimation (`estimate`)

`estimate(...)` builds all requests without loading any models, summing word counts (multiplied by `1.4`) across all variants to report exact prompt counts, sample counts, and approximate input token volume before you commit compute to a sweep.