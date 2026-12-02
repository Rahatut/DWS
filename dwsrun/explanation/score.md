`dwsrun/score.py` goes beyond simple binary accuracy: it performs **automated error taxonomy**, diagnosing *why* a model got an answer wrong by comparing its prediction against the simulator's full step-by-step state history.

### Inputs & Setup

* **`answer_original`**: The model's parsed answer *after* inverting any vocabulary renaming (`Rendered.inverse`), so it matches the canonical names in `row`.
* **`history(row, probe.asked, probe.upto)`**: Reconstructs the timeline (`hist`) of where the queried item (`probe.asked`) actually was after every single step `0 .. idx`.
* **Return Value `(category, lag)**`: Returns one of the 7 `CATEGORIES` plus an optional integer `lag` measuring how many steps out-of-date the model's mental state was.

---

### Decision Cascade (`classify`)

The checks run in a strict priority order from top to bottom:

| Priority | Category | Condition | What It Diagnoses |
| --- | --- | --- | --- |
| **1** | `"unparseable"` | `answer_original is None` | The model failed to output a recognizable place/candidate (or refused/truncated before answering). `lag = None`. |
| **2** | `"correct"` | `answer_original == probe.gold` | Exact match with the true state at step `idx`. `lag = None`. |
| **3** | `"initial"` | `answer_original == hist[n_setup - 1]` | **Primacy / anchoring error:** The model answered with the item's starting location right after the `setup` phase, failing to apply subsequent updates. Returns `lag = idx - (n_setup - 1)`. |
| **4** | `"ignored_history"` | Story has `undo`/`redo` events, and `answer_original` equals the `place` of the most recent `put`/`move` for that item | **Stack/rollback failure:** The model used a naive "last `put`/`move` wins" heuristic and failed to revert or re-apply state when encountering an `undo` or `redo` operation. `lag = None`. |
| **5** | `"stale"` | `hist[j] == answer_original` for some earlier step `j < idx` | **Memory drop-off / partial tracking:** The model tracked the item part-way through the story, then stopped updating it (or missed a later move). Scans backward from `idx - 1` so it finds the *most recent* step `j` where that answer was true, returning `lag = idx - j`. |
| **6** | `"other_item"` | `answer_original` is the current location of a *different* item in `row["step_gold"][idx]` | **Entity binding / variable confusion:** The model tracked the world accurately, but mixed up which item was being asked about. `lag = None`. |
| **7** | `"unvisited_place"` | None of the above matched | **Hallucination / distractor leak:** The model guessed a place from the vocabulary where the queried item was *never* located (and no other item currently sits). `lag = None`. |

---

### Why This Matters for Analysis

In `dwsrun/analyze.py`, these categories and `lag` values let you separate fundamentally different failure modes across models, quantizations, or `View` settings—for example, showing whether a smaller or 4-bit quantized model fails because it forgets history (`stale` with high `lag`), confuses entities (`other_item`), or breaks specifically on `undo`/`redo` state rollbacks (`ignored_history`).