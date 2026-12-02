`dwsrun/parse.py` extracts a predicted place from a model's raw text output while preventing common evaluation loopholes (such as giving credit when a model hedges with multiple locations, or accidentally harvesting intermediate places mentioned during Chain-of-Thought). Because it runs standalone on saved outputs, you can refine parsing rules and re-score historical JSONL logs without re-running model inference.

---

### 1. Pre-Processing (`clean`)

Before looking for any place names, `clean(output, cot)` strips away text that shouldn't be graded:

* **`<think>` Blocks:** Removes complete `<think>...</think>` reasoning traces, as well as any trailing text after an unclosed `<think>` tag (e.g., if a reasoning model ran out of tokens mid-thought).
* **Base-Model Run-Ons (`_RUNON`):** Truncates the output at the first hallucinated continuation marker (`Question:`, `Story:`, `Example N:`, or `Reasoning:`) so completion models that start generating a brand-new problem after answering don't pollute the parse.

---

### 2. Core Design Rules

* **First vs. Last Selection (`pick`):** When `cot=False` (direct answering), `pick` selects the **first** match (`seq[0]`), ignoring anything a chatty model adds afterward. When `cot=True` (step-by-step reasoning), `pick` selects the **last** match (`seq[-1]`), reading the conclusion rather than intermediate steps.
* **No Credit for Hedging (`ambiguous`):** If a single-answer slot contains two or more distinct candidate places (e.g., `"attic or bin"`), it returns `(None, "ambiguous", False)` rather than rewarding a lucky first or last guess.
* **Strict vs. Fallback Tracking (`strict`):** Returns a boolean `strict` indicating whether the model obeyed the requested output schema (`json`, `letter`, `marker`, `bare`, `sentence`) versus requiring heuristic rescue (`marker_first`, `last_line`, `fallback_last`). `analyze.py` uses this to report both strict-format accuracy and lenient accuracy.

---

### 3. Parsing Cascade (`parse`)

`parse` attempts extraction in a strict order from most structured to most heuristic:

| Step | Method Returned | Condition / Behavior | `strict` |
| --- | --- | --- | --- |
| **1. Empty Check** | `"truncated"` / `"empty"` | If `clean()` leaves nothing, returns `None` immediately. | `False` |
| **2. JSON Format** | `"json"` | When `fmt == "json"`, extracts `"answer": "<val>"` matches, picks first/last via `cot`, and checks for an `_exact` place match (stripping articles like `"the"` and punctuation). | `True` |
| **3. Letter Format** | `"letter"` | When `fmt == "letter"`, matches standalone option letters (`Answer: B`, `(B)`, or a lone letter) and maps them via `letters`. Carefully avoids matching words like `"Answer: A man..."`. | `True` |
| **4. Explicit Marker** | `"marker"` / `"marker_first"` / `"ambiguous"` | Splits on `answer:`. If the first line is an `_exact` place match, returns `"marker"` (`strict=True` if `fmt` is `"marker"` or `"letter"`). Otherwise scans the paragraph for place names: 1 distinct place yields `"marker_first"` (`strict=False`); >1 yields `"ambiguous"`. | Varies |
| **5. Truncation Cutoff** | `"truncated"` | **Crucial safeguard:** If `truncated=True` (the model hit `max_new_tokens`) and no explicit `"Answer:"` marker was reached, stops here and returns `None` so an incomplete reasoning trace is never rescued by whatever place happened to be mentioned last. | `False` |
| **6. Exact Whole Reply** | `"exact"` | Checks if the entire cleaned reply is a single place name (`strict=True` for `"bare"` or `"marker"`). | Varies |
| **7. First / Last Line** | `"last_line"` / `"ambiguous"` | Scans the last non-empty line (`cot=True`) or first line (`cot=False`). For `cot=True`, returns the last place on that line (`strict=True` if `fmt == "sentence"` and the reply is a single line naming one place). For `cot=False`, fails as `"ambiguous"` if >1 place appears on that first line. | Varies |
| **8. Full-Text Fallback** | `"fallback_last"` / `"fallback_first"` / `"ambiguous"` / `"none"` | Last resort across the whole reply: returns the last hit if `cot=True`, the sole distinct hit if `cot=False` (`"ambiguous"` if multiple), or `(None, "none", False)` if no known places appear at all. | `False` |