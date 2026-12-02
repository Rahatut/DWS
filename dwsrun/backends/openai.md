This file (`dwsrun/backends/openai_compat.py`) implements an HTTP client backend for any local inference server (such as Ollama, vLLM, `llama.cpp`, or LM Studio) or hosted API that follows the OpenAI `/chat/completions` and `/completions` REST specification.

By relying solely on Python's built-in `urllib.request`, `json`, and `concurrent.futures` modules, it avoids third-party SDK dependencies like `openai` or `httpx`. Note that because `supports_logprob` remains `False` (inherited from `Backend`), this backend is strictly for text generation—forced-choice log-probability scoring is reserved for `HFBackend`.

---

### 1. Configuration (`__init__`)

Reads server connection and concurrency settings from the model's YAML `spec` dictionary:

* **`base_url`**: Defaults to `"http://localhost:11434/v1"` (Ollama's default local endpoint) and strips any trailing slash so paths append cleanly.
* **`api_key_env` / `api_key**`: Supports reading credentials safely from an environment variable (e.g., `OPENAI_API_KEY`) or directly from the config, leaving it empty for unauthenticated local servers.
* **`workers`, `timeout`, `retries**`: Controls thread concurrency (default `4`), per-request socket timeouts (default `300s`), and retry attempts (default `3`).
* **`extra_body`**: A pass-through dictionary merged into the JSON payload, allowing server-specific options (e.g., vLLM sampling parameters or Ollama `options`) without changing Python code.

---

### 2. Resilient HTTP POST with Exponential Backoff (`_post`)

```python
def _post(self, path: str, body: dict) -> dict:

```

Handles the low-level JSON-over-HTTP request:

* Serializes the request dictionary to UTF-8 bytes and attaches `Content-Type: application/json` (plus `Authorization: Bearer <key>` if a key is provided).
* Wraps `urllib.request.urlopen` in a retry loop catching transient network issues (`URLError`, `TimeoutError`, `ConnectionError`).
* Uses **exponential backoff** (`time.sleep(2 ** attempt)` -> `1s`, `2s`, `4s`) between retries before raising a `RuntimeError` if all attempts fail.

---

### 3. Single-Request Execution & Error Isolation (`_one`)

```python
def _one(self, req, decode: Decode, budget: int) -> Gen:

```

Translates one dataset request and its dynamic token `budget` into an API call and packages the result into a `Gen` object:

* **Payload Construction:** Maps `budget` to `max_tokens`, sets `temperature` to `0.0` when `decode.mode != "sample"` (forcing deterministic greedy decoding), and merges `self.extra`.
* **Endpoint Routing:**
* If `req.messages` is present, it hits `/chat/completions` and reads `c["message"]["content"]`.
* Otherwise (raw prompt text), it hits the legacy `/completions` endpoint and reads `c["text"]`.


* **Telemetry & Truncation:** Extracts token counts from the response's `usage` block (`prompt_tokens`, `completion_tokens`) and flags a reply as truncated whenever `finish_reason == "length"`.
* **Graceful Fault Isolation:** The broad `except Exception as e:` block ensures that a single failed prompt (such as a server timeout or context-length error) returns a `Gen` object with `error=str(e)` instead of crashing an entire multi-hour benchmark sweep—allowing failed items to be inspected or re-run later.

---

### 4. Concurrent Batch Execution (`generate`)

```python
def generate(self, requests, decode, budgets):
    with ThreadPoolExecutor(self.workers) as pool:
        return list(pool.map(lambda a: self._one(a[0], decode, a[1]), zip(requests, budgets)))

```

Unlike `HFBackend`, which groups prompts into padded GPU tensors, `OpenAICompatBackend` dispatches individual HTTP requests across a `ThreadPoolExecutor` of size `self.workers`. `pool.map` sends requests concurrently (allowing servers like vLLM or Ollama to perform continuous batching on the backend) while preserving the exact input order of `requests` in the returned list of `Gen` objects.