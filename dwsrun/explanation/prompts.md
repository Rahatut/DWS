`dwsrun/prompts.py` is the **prompt assembly engine** that takes a rendered story (`views.py`) and a specific question (`Probe`) and formats them into a complete `Request` object ready for any backend (`hf.py`, `openai_compat.py`, or `mock.py`).

It isolates prompt-engineering variables—such as instruction style, Chain-of-Thought cues, question placement, option lists, few-shot examples, and chat vs. completion templates—into a frozen `PromptCfg` dataclass.

---

### 1. Core Data Structures (`PromptCfg` & `Request`)

* **`PromptCfg`**: Controls 10 orthogonal prompt parameters:
* **Framing & Instructions:** `system`, `instruction`, and `q_position` (`before`, `after`, or `both`—testing whether placing the question before the story helps the model focus attention on the target item while reading).
* **Reasoning & Output Format:** `reasoning` (`direct`, `brief`, `ledger`, `zero_shot_cot`, `target_trace`, `self_check`), `answer_format` (`marker`, `bare`, `json`, `sentence`, `letter`), and `options` (`none`, `places`, `places_items`).
* **Few-Shot & Layout:** `fewshot_k`, `fewshot_source` (`same_cell` vs. `easy`), `fewshot_layout` (`inline` vs. `turns`), and `template` (`chat` vs. `raw`).


* **`Request`**: The backend-agnostic payload carrying either `messages` (chat format) or `text` (raw completion format), optional `prefill` / `candidates` (for `choice_logprob` scoring), and the rich `meta` dictionary read by `MockBackend`, `runner.py`, and `parse.py`.

---

### 2. Building Prompt Components

* **Option Lists (`_options_line`):**
* If `answer_format == "letter"`, shuffles `rendered.places` deterministically using `stable_hash("letters", key)` and assigns `A`, `B`, `C`, etc., returning both the formatted options block and the `letter -> shown_place` dictionary.
* Otherwise, optionally lists valid `places` or `places_items` to constrain the model's vocabulary.


* **User Prompt Assembly (`_user_text` & `_cue`):** Combines the task instruction, optional pre-story question, the story, optional post-story question, options, and a combined reasoning + formatting cue (`_cue`).
* **Synthetic Few-Shot Scratchpads (`_scratch` & `final_text`):**
* When `fewshot_k > 0`, `pick_demos` deterministically selects `k` examples from either the exact same difficulty cell (`same_cell`) or simple baseline stories (`easy` where `T <= 2` and `V == 0`), raising an error if too few examples exist rather than silently running with fewer shots.
* `_scratch` automatically generates gold Chain-of-Thought reasoning traces directly from the simulator's `step_gold` state history—producing full world-state tables for `ledger` mode or item trajectory chains (`A -> B -> C`) for `target_trace` / `self_check` modes—and applies the demo's entity renaming (`apply_names`).



---

### 3. Chat vs. Raw Completion Packaging (`build_request`)

`build_request` assembles the pieces and populates `meta` (including `n_events` and `n_items` used by `Decode.budget(...)` and `inverse` used by `runner.py` to undo renamings):

* **Forced-Choice Setup (`scoring == "choice"`):** Sets `candidates` to either the option letters (`("A", "B", ...)`) or the shown place names, and sets `prefill = "Answer:"` in chat mode so `HFBackend.score_choices` scores the candidates immediately after `"Answer:"`.
* **Raw Completion Layout (`template == "raw"`):** Concatenates the system prompt, few-shot demo blocks (stripping each demo's cue line and replacing it with `Reasoning:` or `Answer:`), the target user prompt, and a trailing `Reasoning:` or `Answer:` cue.
* **Chat Layout (`template == "chat"`):**
* Prepends a `system` message if configured.
* Formats few-shot demonstrations either as alternating `user` / `assistant` conversation turns (`fewshot_layout == "turns"`) or packed into a single user message (`"Example 1: ... Now the real question."`).
* Computes a 12-character `prompt_sha` over the serialized messages and prefill for exact prompt-level caching and auditing.