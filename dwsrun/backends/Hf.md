# Hugging face

hf.py implements the local Hugging Face transformers backend for running Small Language Models (SLMs) on your dataset
Before importing heavy libraries check_spec validates the model dictionary from YAML config ; prevents typos in your config from silently falling back to loading an unquantized, full-precision model and skewing your benchmark results.

## Model & Tokenizer Initialization
Left-Padding (padding_side="left"): Crucial for batched causal LLM generation. Because models generate tokens at the right end of a sequence, shorter prompts in a batch must be padded on the left so all prompts end at the exact same tensor index.

Uses BitsAndBytesConfig when quant is "4bit" or "8bit". It explicitly sets bnb_4bit_quant_type (defaulting to "nf4") and compute dtype so precision experiments remain controlled and reproducible.

Automatically assigns device_map="auto" if CUDA is available, sets self.model.eval() (disabling dropout), and records the model's device.

## Prompt Formatting (_text)

_text converts a dataset request into the exact string fed to the tokenizer, returning (prompt_string, add_special_tokens):

    Chat Model with Template: Calls apply_chat_template(..., add_generation_prompt=True) and appends any req.prefill (e.g., "{" for JSON or "Answer:"). Returns add_special_tokens=False because the chat template already inserts BOS/EOS tokens.

    Chat Messages without Template: Flattens the messages with \n\n and appends req.prefill (or "Answer:").

    Raw Completion Prompt: Concatenates req.text + req.prefill.

## Batched Text Generation (generate)

generate is engineered for high throughput and accurate truncation tracking:

    Length-Sorted Batching: Sorts all incoming requests by prompt length (order = sorted(...)). Grouping similarly sized prompts minimizes padding waste and speeds up inference.

    Batch Token Budget: Sets max_new_tokens for the batch to the largest individual budget in that slice (max(budgets[i] for i in ids)).

    Sampling vs. Greedy: Configures do_sample=True (clamping temperature to at least 1e-5) for "sample" mode, or disables sampling (do_sample=False) for "greedy" mode.

    Slicing & Truncation Detection:

        Slices off the prompt tokens (new = seq[:, enc["input_ids"].shape[1]:]).

        Counts non-pad tokens generated (used) and checks if a sequence hit its assigned budget (used >= budgets[i]) to populate Gen.truncated.

        Computes a 12-character SHA-1 hash (rendered_sha) of the exact rendered prompt string for reproducibility tracking.

## Forced-Choice Scoring (_encode_pair & score_choices)

When Decode.mode == "choice_logprob", the model doesn't generate free text; instead, it computes the exact log-probability of every candidate answer in req.candidates:

    Boundary Merge Protection (_encode_pair): Tokenizers (like BPE) sometimes merge the last character of the prompt with the leading space of the candidate into a single token, shifting token boundaries. _encode_pair checks if full[:len(p)] == p; if they differ, it tokenizes the prompt and " " + cand separately and concatenates their IDs so n_prompt is always an exact boundary.

    Chunked Forward Passes (score_choices):

        Processes candidates in mini-batches of self.score_batch (right-padded, since no autoregressive generation happens here) so prompts with dozens of candidates don't trigger out-of-memory (OOM) errors.

        Logit Alignment: In causal LMs, the logits at index t predict the token at index t + 1. Therefore, pos = torch.arange(n_prompt - 1, len(ids) - 1) extracts the exact logits predicting the candidate tokens ids[n_prompt:].

        Sum vs. Normalized Scores: Sums the log-probabilities of the candidate tokens (scores[cand]) and divides by the candidate's token length (scores_norm[cand]) to prevent the model from unfairly favoring shorter answers.

        Picks the candidate with the highest summed log-probability (best) and returns a Gen object containing both score dictionaries.

