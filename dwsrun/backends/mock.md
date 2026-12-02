`mock.py` implements **synthetic reference policies** that mimic an LLM without running any neural network. Instead of reading the prompt text, `MockBackend` reads the ground-truth metadata (`req.meta`) attached to each dataset example.

It serves two crucial purposes in the harness:

1. **Pipeline Verification:** Testing that prompt formatting, parsing (`parse.py`), scoring (`score.py`), and analysis (`analyze.py`) work end-to-end without needing a GPU.
2. **Scientific Baselines:** Providing exact reference curves (chance, recency bias, memory decay, and upper bounds) to compare real Small Language Models against.

---

### 1. Reveals the Underlying Dataset Task

Looking at `req.meta` keys (`story_text`, `asked`, `places`, `gold`, `prefix_T`, `letters`, `cand_to_place`) clarifies what the generated dataset actually is: a **dynamic entity-tracking / object-location benchmark** (similar to bAbI tasks or state-tracking stories).

* A story (`story_text`) describes a sequence of events moving items (`asked`) across various locations (`places`).
* `prefix_T` tracks how many state changes/events occurred in the story prefix.
* `gold` is the true final location of the queried item.

---

### 2. Output Formatter (`_format`)

```python
def _format(meta: dict, place: str, cot: bool) -> str:

```

Once a policy picks a target `place`, `_format` wraps that answer into the exact output schema requested by the experiment configuration (`meta["fmt"]`):

* **`json`**: `{"answer": "<place>"}`
* **`sentence`**: `The <item> is in the <place>.`
* **`letter`**: Maps the place to its multiple-choice letter (`A`, `B`, `C`, etc. via `meta["letters"]`), outputting `"Answer: <letter>"` if Chain-of-Thought (`cot`) is enabled or just `<letter>` otherwise.
* **`bare`**: Just the place name.
* **Default**: `Answer: <place>`
* If `cot` is `True` (i.e., `reasoning != "direct"`), it prepends `"Thinking it through.\n"` to simulate step-by-step reasoning before the final answer.

---

### 3. Reference Policies (`MockBackend._answer`)

`MockBackend` uses a deterministic RNG seeded via `stable_hash(self.policy, self.seed, m["story_text"], m["asked"], sample)` so every sample (`0 .. decode.n - 1`) produces reproducible yet distinct guesses when sampling.

| Policy | Behavior | Purpose in Benchmarking |
| --- | --- | --- |
| **`oracle`** | Always returns `m["gold"]` | **Upper-bound sanity check:** Verifies that `parse.py` and `score.py` achieve 100% accuracy across all formats (`json`, `letter`, `cot`, etc.). |
| **`random`** | Picks uniformly from `m["places"]` | **Chance floor:** Establishes random-guessing baseline accuracy. |
| **`recency`** | Uses `find_places()` to pick the *last* place mentioned in `story_text` | **Recency bias baseline:** Tests how well a naive model scores just by repeating the most recently mentioned location. |
| **`first_mention`** | Uses `find_places()` to pick the *first* place mentioned in `story_text` | **Primacy bias baseline:** Tests a model that gets stuck on the initial state and ignores updates. |
| **`noisy:<p>`** | Returns `gold` with probability $1 - p$, otherwise guesses randomly | **Calibration check:** Simulates an imperfect model with a known error rate $p$ (e.g., `noisy:0.2` should score ~80% plus chance on misses). |
| **`capacity:<k>`** | Returns `gold` if `prefix_T <= k`, otherwise guesses randomly | **Working-memory curve:** Models an agent that tracks state perfectly up to $k$ state transitions and loses track afterward—useful for comparing against real SLM degradation curves as `n_events` grows. |
| **`garbage`** | Handled in `generate()`: returns `"I am not sure what you mean."` | **Parser hardening check:** Verifies that `parse.py` and `analyze.py` gracefully handle unparseable/refusal responses without crashing. |

---

### 4. `generate` & `score_choices`

* **`generate(...)`**: Loops `decode.n` times per request, calling `_answer(req, i)` for each independent sample `i` and formatting the reply. It reports dummy token counts (`n_in` = word count of story, `n_out = 8`).
* **`score_choices(...)`**: Simulates log-probability scoring (`choice_logprob` mode) by inspecting `req.meta["cand_to_place"]`. It assigns a high log-probability (`-0.1`) to the candidate matching the policy's chosen `place` and a low log-probability (`-3.0`) to all other candidates, returning both `scores` and `scores_norm`.