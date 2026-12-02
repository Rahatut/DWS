# Explanation of backend directory base

## Decode
Decode holds all the hyperparameters controlling how the LLM generates text. frozen=True makes instances immutable (read-only) once created, which prevents accidental mutation during evaluation runs.
Fields:

    mode: Determines the inference strategy—"greedy" (always pick the most likely token), "sample" (probabilistic sampling), or "choice_logprob" (scoring predefined answer options rather than generating free text).

    n & aggregate: Number of independent completions to generate per prompt, and how to combine them (e.g., "majority" voting).

    temperature & top_p: Standard sampling controls for randomness/creativity.

    max_new_tokens: Hard cap on output length. If None, the token limit is calculated dynamically.

    seed: Ensures reproducible sampling.

    choice_score: Used in "choice_logprob" mode to decide whether to rank multiple-choice candidates by total log-probability ("sum") or length-normalized log-probability ("mean").

## Controlling tokens
budget(...) Method:
Calculates a dynamic max_new_tokens limit based on the prompt's complexity so responses don't get prematurely cut off:

    If max_new_tokens is explicitly set, return it immediately.

    If reasoning == "direct" (just the answer, no explanation), allocate a tiny budget (48 tokens for JSON/full sentences, 24 otherwise).

    If reasoning == "brief", allocate 128 tokens.

    For full step-by-step reasoning, scale the budget linearly with the number of events (n_events) and tracked items (n_items), with a floor of 512 tokens. As the docstring notes, tracking a "ledger" of items across many events requires more tokens per step (14 + 6 * n_items).

## Gen
Gen packages the results and telemetry returned by a model for a single prompt. Unlike Decode, it is mutable.

Fields:

    texts: A list of generated string responses (length matches Decode.n).

    n_in / n_out: Input (prompt) and output (completion) token counts—useful for tracking API costs and throughput.

    latency: Time taken for the generation call.

    scores / scores_norm: Dictionaries mapping candidate answer strings to their raw and length-normalized log-probabilities (populated when mode == "choice_logprob").

    error: Captures any API or runtime error message if the request failed.

    truncated: A list of booleans indicating whether each generated reply hit the budget ceiling before naturally finishing.

    rendered_sha: A SHA-1 hash of the exact prompt string fed into the model (after applying chat templates), used for caching, debugging, or verifying prompt consistency.

