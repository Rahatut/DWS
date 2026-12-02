"""Run a plan: build every prompt, call the model, parse and score, and append one line per reply.

Results are append-only JSONL, one line per (variant, probe, sample). A rerun skips lines already
there, so an interrupted sweep resumes where it stopped.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata

from dwsrun import dataset
from dwsrun.backends import make_backend
from dwsrun.backends.base import Decode
from dwsrun.config import Plan, Variant, model_identity
from dwsrun.parse import parse
from dwsrun.probes import probes_for
from dwsrun.prompts import PromptCfg, build_request
from dwsrun.score import classify
from dwsrun.views import View


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_results(out_dir: str) -> dict[str, dict]:
    """key -> last line for that key (a rerun of an errored request replaces the earlier line)."""
    found: dict[str, dict] = {}
    for name in sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []:
        if name.startswith("results") and name.endswith(".jsonl"):
            with open(os.path.join(out_dir, name), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        found[f"{r['vid']}|{r['probe_id']}|{r['sample']}"] = r
    return found


def context_id(dataset_sha: str, seed: int) -> str:
    """What a stored reply depends on besides its condition: the exact dataset file and the run seed
    (the seed picks renamings, few-shot demos and option letters). Results from another context are never reused."""
    return hashlib.sha1(f"{dataset_sha}|{seed}".encode()).hexdigest()[:12]


def _redacted(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    for spec in (out.get("models") or {}).values():
        if isinstance(spec, dict) and "api_key" in spec:
            spec["api_key"] = "<redacted>"
    return out


def _git(path: str) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("torch", "transformers", "PyYAML", "bitsandbytes"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def view_of(v: Variant) -> View:
    return View(**v.settings["view"])


def build_requests(v: Variant, sel_rows: list[dict], all_rows: list[dict], seed: int):
    p_cfg = PromptCfg(**v.settings["prompt"])
    view = view_of(v)
    scoring = "choice" if v.settings["decode"]["mode"] == "choice_logprob" else "generate"
    items = []
    for row in sel_rows:
        for probe in probes_for(row, v.settings["scope"]):
            items.append((row, probe, build_request(row, probe, view, p_cfg, all_rows, seed, scoring)))
    return items


def estimate(plan: Plan, all_rows: list[dict], sel_rows: list[dict], seed: int) -> list[dict]:
    out = []
    for v in plan.variants:
        items = build_requests(v, sel_rows, all_rows, seed)
        words = sum(len((r.text or " ".join(m["content"] for m in r.messages)).split()) for _, _, r in items)
        n = v.settings["decode"]["n"]
        out.append({"vid": v.vid, "label": v.label, "prompts": len(items), "samples": len(items) * n,
                    "approx_input_tokens": int(words * 1.4)})
    return out


def run_plan(plan: Plan, out_dir: str, shard: tuple[int, int] = (0, 1), max_prompts: int | None = None,
             chunk: int = 32) -> dict:
    cfg = plan.cfg
    os.makedirs(out_dir, exist_ok=True)
    data_path = cfg["dataset"]
    all_rows = dataset.load_rows(data_path)
    sel = cfg.get("select", {})
    seed = int(cfg.get("seed", 0))
    sel_rows = dataset.select(all_rows, sel.get("spec_regex"), sel.get("per_spec"), sel.get("seed", seed),
                              sel.get("instance_ids"))
    variants = plan.variants[shard[0]:: shard[1]]
    data_sha = dataset.sha256_file(data_path)
    ctx = context_id(data_sha, seed)
    existing = load_results(out_dir)
    other = {r.get("ctx") for r in existing.values()} - {ctx}
    if other:
        raise RuntimeError(f"{out_dir} already holds results made with a different dataset file or seed "
                           f"(context {sorted(map(str, other))}, now {ctx}). Use a new --out folder; reusing them "
                           f"would mix answers to different stories.")
    done = existing

    with open(os.path.join(out_dir, "variants.json"), "w", encoding="utf-8") as f:
        json.dump({"baseline": plan.baseline,
                   "variants": [{"vid": v.vid, "label": v.label, "model": v.model, "settings": v.settings,
                                 "model_chat": plan.models[v.model].get("chat", True),
                                 "model_spec": model_identity(plan.models[v.model])}
                                for v in plan.variants],
                   "skipped": plan.skipped}, f, indent=1)
    manifest = {"name": plan.name, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": _redacted(cfg),
                "dataset": data_path, "dataset_sha256": data_sha, "ctx": ctx,
                "n_rows_selected": len(sel_rows), "git_dwsbench": _git(os.path.dirname(os.path.abspath(data_path))),
                "git_harness": _git(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "versions": _versions(), "shard": list(shard)}
    with open(os.path.join(out_dir, f"manifest.shard{shard[0]}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)

    out_path = os.path.join(out_dir, f"results.shard{shard[0]}.jsonl")
    written, budget = 0, max_prompts
    by_model: dict[str, list[Variant]] = {}
    for v in variants:
        by_model.setdefault(v.model, []).append(v)

    for model, vs in by_model.items():
        backend = None
        for v in vs:
            d = v.settings["decode"]
            decode = Decode(d["mode"], d["n"], d["temperature"], d["top_p"], d["max_new_tokens"], d["aggregate"], seed,
                            d.get("choice_score", "mean"))
            items = build_requests(v, sel_rows, all_rows, seed)
            todo = [it for it in items if f"{v.vid}|{it[1].probe_id}|0" not in done
                    or done[f"{v.vid}|{it[1].probe_id}|0"].get("error")]
            if budget is not None:
                todo = todo[: max(0, budget - written)]
            if not todo:
                continue
            if backend is None:
                log(f"loading model {model}")
                backend = make_backend(plan.models[model])
            log(f"[{model}] {v.label}: {len(todo)}/{len(items)} prompts")
            with open(out_path, "a", encoding="utf-8") as sink:
                for s in range(0, len(todo), chunk):
                    part = todo[s: s + chunk]
                    reqs = [r for _, _, r in part]
                    if decode.mode == "choice_logprob":
                        gens = backend.score_choices(reqs)
                    else:
                        budgets = [decode.budget(r.meta["reasoning"], r.meta["fmt"], r.meta["n_events"], r.meta["n_items"])
                                   for r in reqs]
                        gens = backend.generate(reqs, decode, budgets)
                    for (row, probe, req), gen in zip(part, gens):
                        for i, text in enumerate(gen.texts):
                            sink.write(json.dumps(_line(v, row, probe, req, gen, i, text, decode, ctx)) + "\n")
                            written += 1
                    sink.flush()
        if backend is not None:
            backend.close()
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["lines_written"] = written
    with open(os.path.join(out_dir, f"manifest.shard{shard[0]}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return {"lines_written": written, "variants": len(variants)}


def _line(v: Variant, row: dict, probe, req, gen, i: int, text: str, decode: Decode, ctx: str = "") -> dict:
    meta = req.meta
    inverse = meta["inverse"]
    back = lambda shown: inverse.get(shown, shown) if shown is not None else None
    base = {"vid": v.vid, "probe_id": probe.probe_id, "instance_id": probe.instance_id, "spec_id": probe.spec_id,
            "spec": {k: probe.spec[k] for k in ("E", "T", "D", "V", "N", "places")}, "asked": probe.asked,
            "k": probe.upto, "n_body": probe.n_body, "prefix_T": probe.prefix_T, "gold": probe.gold,
            "sample": i, "output": text, "n_in": gen.n_in, "n_out": gen.n_out, "latency": round(gen.latency, 3),
            "ctx": ctx, "prompt_sha": meta.get("prompt_sha"), "rendered_sha": gen.rendered_sha,
            "n_demos": meta.get("n_demos", 0)}
    cut = bool(gen.truncated[i]) if gen.truncated and i < len(gen.truncated) else False
    base["truncated"] = cut
    if gen.error:
        return {**base, "error": gen.error, "parsed": None, "correct": None, "category": "error", "lag": None}
    if decode.mode == "choice_logprob":
        src = gen.scores_norm if decode.choice_score == "mean" else gen.scores
        if src:   # the decision uses the configured score; the backend's own pick is always the summed one
            text = max(src, key=src.get)
        place = meta["cand_to_place"][text]
        orig = back(place)
        scores = {back(meta["cand_to_place"][c]): s for c, s in (gen.scores or {}).items()}
        norm = {back(meta["cand_to_place"][c]): s for c, s in (gen.scores_norm or {}).items()}
        method, strict = "choice", True
    else:
        place, method, strict = parse(text, meta["places"], meta["fmt"], meta["letters"],
                                      cot=meta["reasoning"] != "direct", truncated=cut)
        orig = back(place)
        scores = norm = None
    cat, lag = classify(row, probe, orig)
    return {**base, "error": None, "parsed": orig, "method": method, "strict": strict,
            "correct": orig == probe.gold, "category": cat, "lag": lag, "scores": scores, "scores_norm": norm}
