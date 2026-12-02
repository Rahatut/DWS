`dwsrun/analyze.py` is the **statistical reporting and aggregation engine** of the harness. Built entirely on Python's standard library (`csv`, `json`, `math`, `random`, `collections`), it reads the raw JSONL logs produced by `runner.py` and generates both a Markdown summary (`analysis/report.md`) and structured CSVs (`conditions.csv`, `knob_effects.csv`, `baseline_cells.csv`).

---

### 1. Statistical & Aggregation Primitives

Before building tables, `analyze.py` handles multi-sample aggregation and clustered uncertainty estimation:

* **Multi-Sample Aggregation (`_per_probe`):** When `decode.n > 1`, groups completions by `(vid, probe_id)` and combines them according to `decode.aggregate`—either taking the first sample (`"first"`) or running majority vote (`Counter(...).most_common(1)`) across parsed predictions, while also tracking `any` (pass@k) and `mean` sample accuracy.
* **Story-Level Cluster Bootstrap (`cluster_ci` & `pooled_delta`):** Because probes from the same story (such as intermediate checkpoints in `prefix_steps` or different items in `final_all`) are statistically correlated, naive probe-level confidence intervals would be artificially narrow. `cluster_ci` resamples **whole stories** with replacement (`1,000` bootstrap iterations) to compute accurate 95% confidence intervals, and `pooled_delta` uses the exact same story-level resampling for paired differences (`b[k] - a[k]`).
* **Context Filtering:** Cross-checks `manifest*.json` context hashes (`ctx`) and filters out any stray JSONL lines from a different dataset or seed, emitting a warning in the report if any were dropped.

---

### 2. The Six Analytical Sections in `analyze()`

| Section | Output Artifact | What It Measures |
| --- | --- | --- |
| **1. Accuracy per condition** | Markdown table + `conditions.csv` | Ranks conditions per model by overall accuracy (`acc %` with 95% story-cluster CI), alongside **clean-format accuracy** (`acc_strict`, excluding fallback rescues), format compliance (`strict %`), `unparseable %`, budget truncation (`cut off %`), and API/runtime `errors %`. |
| **2. Effect of each knob** | Markdown table + `knob_effects.csv` | Automatically discovers every pair of conditions `(a, b)` that differ in **exact one knob** (`len(diff) == 1`), pools all matching pairs for that `(knob, from, to, model)` transition, and computes the paired percentage-point change (`delta_pp`) with a 95% story-bootstrap interval. |
| **3. Baseline by benchmark cell** | Markdown table + `baseline_cells.csv` | Isolates each model's baseline condition (accounting for base models forced onto `prompt.template="raw"`) and breaks down end-of-story accuracy (`k is None`) across dataset difficulty cells (`spec_id`). |
| **4. Mistake types** | Markdown table | Breaks down each condition's outputs across the error taxonomy from `score.py` (`unparseable`, `initial`, `ignored_history`, `stale`, `other_item`, `unvisited_place`) so you can see *how* a model fails, not just how often. |
| **5. Failure onset** | Markdown bullet list | For `prefix_steps` and `prefix_quarters` runs, sorts checkpoints per story by step `k`, builds an accuracy curve across state-change counts (`prefix_T`), and computes the **mean onset $T$**—the average number of target-moving events before the model makes its first mistake. |
| **6. Whole-world consistency** | Markdown table | For `final_all` runs (where every item in the story is queried), compares the empirical rate at which the model gets **all items right** in a story against `expected if independent` ($\text{item\_acc}^{N_{\text{items}}}$). A large gap indicates correlated world-state collapse vs. independent per-item noise. |