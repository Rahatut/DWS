"""Any server that speaks the OpenAI chat/completions API: Ollama, vLLM, llama.cpp server, LM Studio, hosted APIs.
Standard library only. Choice scoring is not offered here (servers differ too much); use the hf backend."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from dwsrun.backends.base import Backend, Decode, Gen


class OpenAICompatBackend(Backend):
    def __init__(self, spec: dict):
        self.base = spec.get("base_url", "http://localhost:11434/v1").rstrip("/")
        self.model = spec["id"]
        key_env = spec.get("api_key_env")
        self.key = os.environ.get(key_env, "") if key_env else spec.get("api_key", "")
        self.workers = int(spec.get("workers", 4))
        self.timeout = float(spec.get("timeout", 300))
        self.retries = int(spec.get("retries", 3))
        self.extra = spec.get("extra_body", {})

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.base + path, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"request failed after {self.retries} tries: {last}")

    def _one(self, req, decode: Decode, budget: int) -> Gen:
        t0 = time.time()
        body = {"model": self.model, "max_tokens": budget, "n": decode.n, "seed": decode.seed,
                "temperature": decode.temperature if decode.mode == "sample" else 0.0,
                "top_p": decode.top_p, **self.extra}
        try:
            if req.messages is not None:
                r = self._post("/chat/completions", {**body, "messages": req.messages})
                texts = [c["message"]["content"] or "" for c in r["choices"]]
            else:
                r = self._post("/completions", {**body, "prompt": req.text})
                texts = [c["text"] for c in r["choices"]]
            u = r.get("usage", {})
            cut = [c.get("finish_reason") == "length" for c in r["choices"]]
            return Gen(texts, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), time.time() - t0, truncated=cut)
        except Exception as e:   # one bad request must not kill a sweep; it is recorded and can be re-run
            return Gen([""] * decode.n, latency=time.time() - t0, error=str(e))

    def generate(self, requests, decode, budgets):
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(lambda a: self._one(a[0], decode, a[1]), zip(requests, budgets)))
