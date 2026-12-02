`dwsrun/views.py` is the **experimental manipulation layer** of the harness. Its core job is to take an underlying ground-truth story from the dataset and render it into different surface representations (`Rendered`) without altering the logical state transitions (`put`, `move`, `undo`, `redo`, `narrate`).

This separation lets you test whether a model is genuinely tracking world state or relying on surface shortcuts, memorization, or specific prompt formatting.

---

### 1. The Six Orthogonal Knobs (`View`)

`View` is an immutable configuration dataclass defining six independent ways to transform a story:

* **`pack` (Wording / Style):** Rewrites the event sentences from `as_built` into different linguistic or symbolic styles using `PACKS`:
* *Natural language variants:* `terse`, `formal`, `casual`, and `alt_verbs`. Notably, all standard packs mention the destination (`{dst}`) *last* in a `move` sentence so rewording doesn't break a "last place mentioned" heuristic.
* *Adversarial control (`src_last_control`):* Flips word order (`"ends up in the {dst}, having come from the {src}"`) so the *source* comes last. If a model's accuracy collapses on `src_last_control` while staying high on other packs, it proves the model is using a "last location mentioned" shortcut rather than tracking state.
* *Symbolic / structured formats:* `log` (`[01] MOVE item src dst`) and `json` (`{"op": "move", ...}`). Both force `NATIVE_LAYOUT = "lines"`.


* **`layout` (Visual Structure):** Controls how sentences are joined (`inline` paragraph, `lines`, `numbered`, `bulleted`, or `steps`).
* **`rename` (Entity Substitution):** Applies a deterministic 1-to-1 bijection (`make_mapping`) to all item and place names to test out-of-distribution generalization and prevent world-knowledge priors:
* `none` / `upper`: Original names or uppercase.
* `abstract` / `alt_vocab` / `nonce`: Replaces entities with abstract labels, alternative vocabularies, or nonsense words from `vocab.py`.
* `permute`: Swaps entities with *other* real items/places from `dwsbench.gen.wordlists` (e.g., putting an object in an implausible location) to test whether real-world semantic priors override the text.


* **`frame` (System/Context Framing):** Prepends a framing wrapper from `vocab.FRAMES` (e.g., treating the text as a log, story, or puzzle).
* **`pad_words` & `pad_pos` (Distractor / Context Length):** Injects irrelevant filler sentences (`vocab.PAD_SENTENCES`) up to `pad_words` either `before`, `after`, or `spread` evenly between story events to test needle-in-a-haystack / long-context degradation.
* **`q_phrasing` (Query Template):** Selects how the final question is phrased (`vocab.QUESTIONS[view.q_phrasing]`).

---

### 2. Transformation Pipeline (`render`)

When `render(row, view, upto, asked, seed)` is called, it executes the pipeline in a strict order so labels and entities stay synchronized:

1. **Prefix Slicing (`n_included`):** Includes all `setup` events plus the first `upto` `body` events (allowing evaluation at intermediate checkpoints `prefix_T`, not just the end of the story).
2. **Repacking (`_pack_sentences`):** Replays the raw events via `dwsrun.dataset.replay(row)` and renders each step using the chosen `pack` template (deterministically picking template variants via `stable_hash`).
3. **Padding & Layout (`_pad` & `_layout`):** Inserts distractor sentences (if `pad_words > 0`) and joins the lines according to `layout`.
4. **Framing & Simultaneous Renaming (`apply_names`):** Prepends `frame` and applies the `mapping` dictionary using a single compiled regex (`\b(k1|k2|...)\b`, sorted longest-first). Replacing all keys in one pass prevents cascading collisions (e.g., if `A -> B` and `B -> C`, `A` won't accidentally turn into `C`).
5. **Synchronized Metadata Output (`Rendered`):**
* Formats `question` and applies the exact same `mapping`.
* Looks up the ground-truth answer at the requested prefix (`row["step_gold"][world_index(row, upto)][asked]`) and maps it to `gold` in the renamed vocabulary.
* Returns `places` (shuffled), `items`, and both `mapping` and `inverse` dictionaries so downstream parsers and scorers can translate model outputs back to canonical names.