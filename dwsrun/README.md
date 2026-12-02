# dwsrun: run language models on DWS-Bench

Reads a `dataset.jsonl` made by `dwsbench.build`, asks a model the question for each story, parses the reply,
checks it against the simulator's answer, and says what kind of mistake it was. It never edits `dwsbench`.

```bash
pip install -r requirements.txt            # PyYAML only; the hf backend also needs torch + transformers + accelerate
python -m dwsbench.build configs/core.yaml out/

python -m dwsrun axes                      # every knob and its options
python -m dwsrun plan configs/eval_pilot.yaml      # conditions, prompt counts, rough token counts (nothing is run)
python -m dwsrun show configs/eval_pilot.yaml --variant 3     # print one exact prompt, always do this first
python -m dwsrun run  configs/eval_pilot.yaml --out runs/pilot   # resumes if interrupted
python -m dwsrun analyze runs/pilot        # runs/pilot/analysis/report.md + CSVs
python -m pytest                           # includes the harness tests
```

## What can vary

| group | knobs |
|---|---|
| model | any number of models, crossed with every condition: `hf` (local transformers), `openai` (Ollama, vLLM, llama.cpp, hosted), `mock` (reference policies) |
| view: wording | `pack`: as_built, terse, formal, casual, alt_verbs, log, json, src_last_control (a shortcut control). Unknown future ops fall back to the dataset's own sentence |
| view: layout | inline, lines, numbered, bulleted, steps; `frame` (none/log/diary/report) |
| view: names | `rename`: upper, permute (real words, wrong plausibility), alt_vocab, abstract, nonce |
| view: length | `pad_words` with `pad_pos` before/after/spread, independent of the benchmark's N and D |
| view: question | five phrasings, placed before / after / both |
| prompt | system text, instruction (none to formal rules), reasoning (direct, zero_shot_cot, ledger, target_trace, brief, self_check), answer format (marker, bare, json, sentence, letter), option lists, few-shot k with source and layout, chat vs raw completion |
| decode | greedy, sampling with n replies, choice_logprob (forced choice from log-probabilities, no parsing; `choice_score` mean per token or sum), token budget |
| scope | final_target, final_all (every item), prefix_steps (every step, for failure onset), prefix_quarters |

Designs: `oat` (baseline plus one knob changed at a time, so comparisons are paired on the same questions),
`full` (every combination), `random` (random_n combinations). `extra_variants` adds hand-picked combinations.
Invalid combinations are skipped with a reason, listed by `plan`.

## Things worth knowing

- Renaming and rewording never change the answer: the gold place is mapped with the names. The test suite runs a
  perfect policy under every option of every knob and requires 100%.
- Every reply is stored raw, with parser method and whether it followed the format, so it can be re-scored.
  Step-by-step replies are scored on their final answer, never on "the gold place is mentioned somewhere".
- Mistake types: initial, ignored_history (undo/redo skipped), stale (with lag in events), other_item, unvisited_place.
- Always keep the reference rows (`random`, `recency`) in a sweep. `recency` answers with the last place named in the story.
- `--shard i/n` splits conditions across processes or GPUs (each writes its own results file).
- Not tested here: the `hf` backend (no model download was possible). Run the pilot on a 0.5B model and read
  `show` output and a few raw replies before launching anything large.

## Honesty rules (added after a review of the harness)

- **Shortcut floors.** On the current `core.yaml` the answer "the last place named in the story" is right for 100% of rq1,
  rq3_filler, rq4_entity_load, rq2 V00 and V06, and so is "the destination of the target's last move" for every cell
  except rq2 V02/V04. A model's accuracy there means nothing unless it beats those floors. Always keep `ref-recency`
  in a sweep; the generator, not this harness, has to be changed to remove the shortcut.
- **`src_last_control`** names the source last in a move sentence, so a "last place mentioned" shortcut answers wrongly there.
  Every other pack names the destination last. A drop on the control pack that the other packs do not show is a sign
  of that shortcut.
- **Results are tied to the dataset file and the seed** (`ctx` in every line and manifest). A folder that already holds
  results for a different dataset or seed is refused; use a new `--out`. A condition id also covers the model's whole
  entry (id, dtype, quant, revision), so give fp16 and 4-bit versions different keys and they stay separate.
- **Parsing.** Hedged answers ("attic or bin") get no credit. A direct reply is its first answer; made-up follow-on
  `Question:`/`Story:` blocks and `<think>` blocks are cut. Replies cut off by the token budget are only read if they hold
  an explicit answer marker. Fallback reads (`marker_first`, `last_line`, `fallback_last`) are marked not-clean, and the report
  shows accuracy with and without them, plus cut-off and error rates per condition.
- **Token budgets** for step-by-step replies grow with story length and item count (an explicit `max_new_tokens` wins).
- **Forced choice** decides by the per-token log-probability by default (`decode.choice_score: mean`); `sum` favours short
  place names. Both scores are stored. Candidates are scored a few at a time (`score_batch`, default 8).
- **4-bit** loads as nf4 with the compute dtype of the model's `dtype` (fp16 if `auto`); `quant`/`dtype` typos are errors.
- **Few-shot** conditions fail loudly if fewer than k other stories qualify (for example `easy` on a dataset with no T<=2 cell).
- **Intervals** resample whole stories (probes of one story are not independent) and pooled rows use one interval.
- `tests/test_run_solver.py` re-derives the gold from the rendered text alone for every wording, layout, renaming, frame,
  padding and question phrasing; `tests/test_run_hardening.py` pins each fix above.
- Not covered by tests here: the `hf` backend (no torch available), including the log-probability scoring rewrite. Run the pilot
  on a 0.5B model, compare `choice_logprob` against a generated answer on a few stories, and read the stored
  `rendered_sha`/`prompt_sha` values before a large run.
