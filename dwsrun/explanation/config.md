`dwsrun/config.py` is the **experiment planner** that translates a declarative YAML file (like `configs/eval_slm_sweep.yaml`) into a concrete, validated list of `Variant` objects to run.

---

### 1. The 25-Knob Search Space (`AXES` & `BASELINE`)

`AXES` defines every experimental variable across four namespaces (`view.*`, `prompt.*`, `decode.*`, and `scope`) along with its allowed values or numeric type, while `BASELINE` sets the default control condition:

* **`view.*`**: Surface rendering (`pack`, `layout`, `rename`, `frame`, `pad_words`, `pad_pos`, `q_phrasing`).
* **`prompt.*`**: Prompt engineering (`system`, `instruction`, `reasoning`, `answer_format`, `options`, `q_position`, `fewshot_k`, `fewshot_source`, `fewshot_layout`, `template`).
* **`decode.*`**: Inference parameters (`mode`, `n`, `temperature`, `top_p`, `max_new_tokens`, `aggregate`, `choice_score`).
* **`scope`**: Query granularity (`final_target`, `final_all`, `prefix_steps`, `prefix_quarters`).

`catalog()` prints this entire parameter space and calculates the combinatorial size of the named options.

---

### 2. Experimental Designs (`build_plan`)

Instead of manually writing out dozens of repetitive JSON/YAML blocks, you define a `baseline` and a dictionary of `axes` overrides, then choose a `design` strategy:

* **`oat` (One-at-a-Time):** Runs the `baseline` plus each alternative value changed individually while holding everything else at baseline. Ideal for cheap, clean paired comparisons.
* **`full`:** Takes the Cartesian product (`itertools.product`) of all listed `axes` alternatives—useful for small multi-factor interaction grids.
* **`random`:** Samples `random_n` combinations from the full Cartesian product using `seed`.
* **`extra_variants`:** Allows appending specific hand-picked combinations on top of the generated design.

Every generated parameter combination is then crossed with the target models (`cross_models` or all `models`).

---

### 3. Automatic Coercion, Validation & Deduplication

Before emitting a `Variant`, `build_plan` applies smart defaults and filters out nonsensical combinations via `invalid_reason`:

* **Smart Coercions:**
* If a model is marked `chat: false` (a base completion model) and `prompt.template` wasn't explicitly overridden, it automatically switches `template` to `"raw"`.
* If a variant switches `decode.mode` to `"sample"` without specifying a temperature, it defaults `temperature` to `0.7` instead of leaving it at `0.0`.


* **Constraint Filtering (`invalid_reason`):** Incompatible combinations are recorded in `Plan.skipped` with a human-readable explanation rather than crashing or producing invalid runs—for example:
* Using `choice_logprob` with the `openai` backend, Chain-of-Thought reasoning, or free-form formats like `json`/`sentence`.
* Greedy decoding with `n > 1` or `temperature != 0`.
* Setting `fewshot_source` or `fewshot_layout` when `fewshot_k == 0`.
* Overriding `view.layout` on packs (`log`, `json`) that enforce `NATIVE_LAYOUT = "lines"`.


* **Content-Addressed Variant IDs (`_vid`):** Hashes the model's full non-secret configuration (`model_identity`—including `id`, `dtype`, `quant`, `revision`) together with the nested `settings` dictionary into a 10-character SHA-1 `vid`. This deduplicates identical variants and guarantees that changing a model's quantization or revision behind the same nickname produces a new `vid` in `runner.py`.