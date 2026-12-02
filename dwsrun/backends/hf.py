"""Hugging Face transformers backend for local small models (needs torch + transformers).

Generation uses left-padded batches sorted by length. Choice scoring computes the log-probability of every
candidate answer given the prompt, which gives a forced-choice accuracy that does not depend on parsing.
"""
from __future__ import annotations

import hashlib
import time

from dwsrun.backends.base import Backend, Decode, Gen

QUANT_MODES = (None, "4bit", "8bit")
DTYPES = ("float16", "bfloat16", "float32", "auto")


def check_spec(spec: dict) -> None:
    """Refuse a model entry whose precision settings would silently do something else (needs no torch)."""
    if spec.get("quant") not in QUANT_MODES:
        raise ValueError(f"quant must be one of {QUANT_MODES}, got {spec.get('quant')!r} "
                         f"(a typo here would quietly load the full-precision model)")
    if spec.get("dtype", "auto") not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {spec.get('dtype')!r}")
    if spec.get("quant") == "4bit" and spec.get("bnb_quant_type", "nf4") not in ("nf4", "fp4"):
        raise ValueError("bnb_quant_type must be nf4 or fp4")


class HFBackend(Backend):
    supports_logprob = True

    def __init__(self, spec: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        check_spec(spec)
        self.torch = torch
        self.spec = spec
        self.score_batch = int(spec.get("score_batch", 8))
        self.batch = int(spec.get("batch_size", 8))
        self.chat = bool(spec.get("chat", True))
        kw = {"trust_remote_code": bool(spec.get("trust_remote_code", False))}
        if spec.get("revision"):
            kw["revision"] = spec["revision"]
        self.tok = AutoTokenizer.from_pretrained(spec["id"], padding_side="left", **kw)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32,
                 "auto": "auto"}[spec.get("dtype", "auto")]
        mk = dict(kw)
        if spec.get("quant") in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            if spec["quant"] == "4bit":
                # state every 4-bit choice: the library defaults (fp4, float32 compute) are not what most papers use,
                # and a precision comparison must change only the weights' precision
                compute = dtype if dtype != "auto" else torch.float16
                mk["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type=spec.get("bnb_quant_type", "nf4"),
                    bnb_4bit_compute_dtype=compute, bnb_4bit_use_double_quant=bool(spec.get("double_quant", False)))
            else:
                mk["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        if torch.cuda.is_available():
            mk["device_map"] = spec.get("device_map", "auto")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(spec["id"], dtype=dtype, **mk)
        except TypeError:   # older transformers
            self.model = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=dtype, **mk)
        self.model.eval()
        self.device = next(self.model.parameters()).device

    # ---- prompt text
    def _text(self, req) -> tuple[str, bool]:
        """(text, whether to add special tokens)"""
        if req.messages is not None and getattr(self.tok, "chat_template", None):
            t = self.tok.apply_chat_template(req.messages, tokenize=False, add_generation_prompt=True)
            return t + req.prefill, False
        if req.messages is not None:   # a model with no chat template: flatten the messages
            flat = "\n\n".join(m["content"] for m in req.messages)
            return flat + "\n\n" + (req.prefill or "Answer:"), True
        return req.text + req.prefill, True

    # ---- generation
    def generate(self, requests, decode: Decode, budgets):
        torch = self.torch
        torch.manual_seed(decode.seed)
        texts = [self._text(r) for r in requests]
        order = sorted(range(len(requests)), key=lambda i: len(texts[i][0]))
        out: list[Gen | None] = [None] * len(requests)
        for s in range(0, len(order), self.batch):
            ids = order[s: s + self.batch]
            budget = max(budgets[i] for i in ids)
            enc = self.tok([texts[i][0] for i in ids], return_tensors="pt", padding=True,
                           add_special_tokens=texts[ids[0]][1]).to(self.device)
            gen_kw = dict(max_new_tokens=budget, pad_token_id=self.tok.pad_token_id, num_return_sequences=decode.n)
            if decode.mode == "sample":
                gen_kw.update(do_sample=True, temperature=max(decode.temperature, 1e-5), top_p=decode.top_p)
            else:
                gen_kw.update(do_sample=False, temperature=None, top_p=None)
            t0 = time.time()
            with torch.no_grad():
                seq = self.model.generate(**enc, **gen_kw)
            dt = (time.time() - t0) / len(ids)
            new = seq[:, enc["input_ids"].shape[1]:]
            dec = self.tok.batch_decode(new, skip_special_tokens=True)
            used = (new != self.tok.pad_token_id).sum(dim=1)       # tokens before the end-of-reply marker
            for j, i in enumerate(ids):
                replies = dec[j * decode.n:(j + 1) * decode.n]
                cut = [int(used[j * decode.n + s]) >= budgets[i] for s in range(decode.n)]
                out[i] = Gen(replies, int(enc["attention_mask"][j].sum()), int(used[j * decode.n]), dt,
                             truncated=cut, rendered_sha=hashlib.sha1(texts[i][0].encode()).hexdigest()[:12])
        return out

    # ---- choice scoring
    def _encode_pair(self, prompt: str, special: bool, cand: str) -> tuple[list[int], int]:
        """Token ids of prompt + ' ' + candidate, and how many of them are the prompt's."""
        p = self.tok(prompt, add_special_tokens=special)["input_ids"]
        full = self.tok(prompt + " " + cand, add_special_tokens=special)["input_ids"]
        if full[: len(p)] != p:   # tokenizer merged across the boundary: encode the pieces separately
            c = self.tok(" " + cand, add_special_tokens=False)["input_ids"]
            return p + c, len(p)
        return full, len(p)

    def score_choices(self, requests):
        """Log-probability of each candidate answer after the prompt. Only the candidate's own positions are
        turned into probabilities, and candidates go through the model a few at a time, so long prompts with
        many candidates do not exhaust memory."""
        torch = self.torch
        out = []
        for req in requests:
            prompt, special = self._text(req)
            pairs = [self._encode_pair(prompt, special, c) for c in req.candidates]
            scores, norm = {}, {}
            for s0 in range(0, len(pairs), self.score_batch):
                part = pairs[s0: s0 + self.score_batch]
                width = max(len(ids) for ids, _ in part)
                pad = self.tok.pad_token_id
                batch = torch.full((len(part), width), pad, dtype=torch.long)
                mask = torch.zeros((len(part), width), dtype=torch.long)
                for r, (ids, _) in enumerate(part):
                    batch[r, : len(ids)] = torch.tensor(ids)   # right-padded for scoring
                    mask[r, : len(ids)] = 1
                with torch.no_grad():
                    logits = self.model(input_ids=batch.to(self.device), attention_mask=mask.to(self.device)).logits
                for r, (ids, n_prompt) in enumerate(part):
                    cand = req.candidates[s0 + r]
                    pos = torch.arange(n_prompt - 1, len(ids) - 1, device=logits.device)
                    lp = torch.log_softmax(logits[r, pos].float(), dim=-1)
                    tgt = torch.tensor(ids[n_prompt:], device=logits.device)
                    tot = lp.gather(1, tgt[:, None]).sum().item()
                    scores[cand] = tot
                    norm[cand] = tot / max(1, len(ids) - n_prompt)
                del logits
            best = max(scores, key=scores.get)
            out.append(Gen([best], n_in=len(pairs[0][0]), scores=scores, scores_norm=norm,
                           rendered_sha=hashlib.sha1(prompt.encode()).hexdigest()[:12]))
        return out

    def close(self):
        import gc
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
