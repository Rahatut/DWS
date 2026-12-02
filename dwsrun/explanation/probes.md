`dwsrun/probes.py` defines **what questions get asked** about each story in your dataset. Instead of limiting an evaluation to a single question at the very end of a story, `probes.py` turns one dataset story (`row`) into one or more evaluation checkpoints (`Probe` objects) depending on the configured `scope`.

---

### 1. The `Probe` Data Structure

`Probe` is an immutable record representing a single evaluation question at a specific point in a story:

* **`probe_id` & `instance_id` / `spec_id**`: Uniquely identifies the question (`"<instance_id>#<tag>"`), the parent story, and the dataset generation cell (`spec_id`).
* **`asked`**: The canonical name of the item being queried.
* **`upto` & `n_body**`: How many `body` events are shown (`None` means the entire story), alongside the total number of `body` events (`n_body`).
* **`gold`**: The ground-truth location of `asked` after `upto` body events, pulled directly from `row["step_gold"]`.
* **`prefix_T`**: The exact number of times `asked` actually changed location during the shown `body` prefix—computed by `prefix_changes(...)`. (Recall that `MockBackend`'s `capacity:<k>` policy uses this exact field to simulate memory saturation.)

---

### 2. Query Scopes (`probes_for`)

`probes_for(row, scope)` expands a single story into a list of `Probe` instances across four evaluation modes:

| Scope | What It Generates | What It Tests |
| --- | --- | --- |
| **`final_target`** | 1 probe: asks about `row["target"]` after all body events (`upto=None`, tag `"final"`). | **Standard benchmark mode:** Measures end-of-story accuracy on the story's primary target item. |
| **`final_all`** | $N$ probes: asks about *every* item in `row["universe"]["items"]` at the end of the story (`tag="item:<name>"`). | **Full-world state tracking:** Prevents a model from succeeding by tracking only one salient item; tests whether it maintains the entire world state simultaneously (and catches `other_item` confusion). |
| **`prefix_steps`** | $n_{\text{body}} + 1$ probes: queries `row["target"]` after $0, 1, 2, \dots, n_{\text{body}}$ body events (`tag="k00"`, `"k01"`, etc.). | **Step-by-step degradation curve:** Pinpoints the exact event count (`k`) and state-change count (`prefix_T`) where a model loses track of the target. |
| **`prefix_quarters`** | Up to 5 probes: queries `row["target"]` at `0%`, `25%`, `50%`, `75%`, and `100%` of the story's body events (deduplicated via `set`). | **Coarse trajectory curve:** Gives a fast approximation of `prefix_steps` on long stories without running every single intermediate step. |

---

### How It Fits Into the Pipeline

In `runner.py`, `build_requests` calls `probes_for(row, v.settings["scope"])` for each selected dataset row, passes each resulting `Probe` into `prompts.build_request(...)` (which slices the story at `probe.upto` and asks about `probe.asked`), and later passes the same `Probe` into `score.classify(...)` to evaluate the model's reply against `probe.gold`.