"""Turn an evaluation config (YAML) into a list of concrete conditions ("variants").

A variant is one choice for every knob. The config gives a baseline and lists alternatives per knob.
design: oat    = the baseline, plus each alternative changed on its own (paired comparisons, cheap)
design: full   = every combination of the listed alternatives
design: random = random_n combinations drawn from the full product
Every design is crossed with the listed models.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import random
from dataclasses import dataclass

import yaml

from dwsrun import vocab
from dwsrun.probes import SCOPES
from dwsrun.views import NATIVE_LAYOUT, PACKS

# knob -> allowed values (list) or a type for free numbers
AXES: dict[str, object] = {
    "view.pack": ["as_built", *PACKS],
    "view.layout": ["inline", "lines", "numbered", "bulleted", "steps"],
    "view.rename": ["none", "upper", "permute", "alt_vocab", "abstract", "nonce"],
    "view.frame": list(vocab.FRAMES),
    "view.pad_words": int,
    "view.pad_pos": ["before", "after", "spread"],
    "view.q_phrasing": list(vocab.QUESTIONS),
    "prompt.system": list(vocab.SYSTEMS),
    "prompt.instruction": list(vocab.INSTRUCTIONS),
    "prompt.reasoning": list(vocab.REASONING),
    "prompt.answer_format": list(vocab.FORMATS),
    "prompt.options": ["none", "places", "places_items"],
    "prompt.q_position": ["after", "before", "both"],
    "prompt.fewshot_k": int,
    "prompt.fewshot_source": ["same_cell", "any_cell", "easy"],
    "prompt.fewshot_layout": ["inline", "turns"],
    "prompt.template": ["chat", "raw"],
    "decode.mode": ["greedy", "sample", "choice_logprob"],
    "decode.n": int,
    "decode.temperature": float,
    "decode.top_p": float,
    "decode.max_new_tokens": int,
    "decode.aggregate": ["majority", "first"],
    "decode.choice_score": ["mean", "sum"],
    "scope": list(SCOPES),
}

BASELINE = {
    "view": {"pack": "as_built", "layout": "inline", "rename": "none", "frame": "none",
             "pad_words": 0, "pad_pos": "before", "q_phrasing": "where_now"},
    "prompt": {"system": "none", "instruction": "plain", "reasoning": "direct", "answer_format": "marker",
               "options": "none", "q_position": "after", "fewshot_k": 0, "fewshot_source": "same_cell",
               "fewshot_layout": "inline", "template": "chat"},
    "decode": {"mode": "greedy", "n": 1, "temperature": 0.0, "top_p": 1.0, "max_new_tokens": None,
               "aggregate": "majority", "choice_score": "mean"},
    "scope": "final_target",
}


@dataclass(frozen=True)
class Variant:
    vid: str
    label: str
    model: str
    settings: dict   # nested: view / prompt / decode / scope


def flatten(settings: dict) -> dict:
    flat = {}
    for k, v in settings.items():
        if isinstance(v, dict):
            flat.update({f"{k}.{kk}": vv for kk, vv in v.items()})
        else:
            flat[k] = v
    return flat


def _set(settings: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    d = settings
    for p in parts[:-1]:
        d = d[p]
    d[parts[-1]] = value


def check_value(axis: str, value) -> None:
    allowed = AXES.get(axis)
    if allowed is None:
        raise ValueError(f"unknown knob {axis!r}; run `python -m dwsrun axes` to list them")
    if isinstance(allowed, list):
        if value not in allowed:
            raise ValueError(f"{axis}: {value!r} is not one of {allowed}")
    elif value is not None and not isinstance(value, (int, float)):
        raise ValueError(f"{axis}: expected a number, got {value!r}")


def invalid_reason(settings: dict, model_spec: dict) -> str | None:
    v, p, d = settings["view"], settings["prompt"], settings["decode"]
    backend = model_spec.get("backend", "hf")
    if d["mode"] == "choice_logprob":
        if backend == "openai":
            return "choice_logprob needs the hf or mock backend"
        if p["reasoning"] != "direct":
            return "choice_logprob scores the first answer, so reasoning must be direct"
        if p["answer_format"] not in ("marker", "bare", "letter"):
            return "choice_logprob needs answer_format marker, bare or letter"
    if d["mode"] == "greedy" and (d["n"] != 1 or d["temperature"] != 0.0):
        return "greedy decoding means n=1 and temperature 0"
    if d["mode"] == "sample" and d["temperature"] <= 0:
        return "sampling needs temperature > 0"
    if p["template"] == "chat" and not model_spec.get("chat", True):
        return "model has no chat template (set chat: true to force)"
    if p["template"] == "raw" and p["fewshot_layout"] == "turns" and p["fewshot_k"] > 0:
        return "raw layout has no chat turns"
    if v["pack"] in NATIVE_LAYOUT and v["layout"] != "inline" and v["layout"] != NATIVE_LAYOUT[v["pack"]]:
        return f"pack {v['pack']} fixes its own layout"
    if p["fewshot_k"] == 0 and (p["fewshot_source"] != "same_cell" or p["fewshot_layout"] != "inline"):
        return "few-shot options without any examples"
    return None


_SECRET_KEYS = ("api_key",)


def model_identity(spec: dict) -> dict:
    """The parts of a model entry that change what it computes (secrets left out)."""
    return {k: v for k, v in spec.items() if k not in _SECRET_KEYS}


def _vid(model: str, settings: dict, spec: dict | None = None) -> str:
    """Condition id. It covers the model's whole entry (id, dtype, quant, revision ...), not just its nickname,
    so changing the model behind a nickname can never be mistaken for a finished condition."""
    blob = json.dumps({"m": model, "spec": model_identity(spec or {}), "s": settings}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def _label(model: str, settings: dict, baseline: dict) -> str:
    flat, base = flatten(settings), flatten(baseline)
    diff = [f"{k}={flat[k]}" for k in flat if flat[k] != base.get(k)]
    return "; ".join([f"model={model}", *diff]) if diff else f"model={model}; baseline"


@dataclass
class Plan:
    name: str
    variants: list[Variant]
    skipped: list[tuple[str, str]]
    models: dict
    baseline: dict
    cfg: dict


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_plan(cfg: dict) -> Plan:
    baseline = copy.deepcopy(BASELINE)
    for dotted, value in flatten(cfg.get("baseline", {})).items():
        check_value(dotted, value)
        _set(baseline, dotted, value)

    axes = {k: list(v) for k, v in cfg.get("axes", {}).items()}
    for k, vals in axes.items():
        for val in vals:
            check_value(k, val)

    models = cfg["models"]
    crossed = cfg.get("cross_models") or list(models)
    design = cfg.get("design", "oat")

    combos: list[dict] = []
    if design == "oat":
        combos.append({})
        for k, vals in axes.items():
            combos += [{k: v} for v in vals if v != flatten(baseline).get(k)]
    elif design in ("full", "random"):
        keys = list(axes)
        product = [dict(zip(keys, vs)) for vs in itertools.product(*(axes[k] for k in keys))] if keys else [{}]
        if design == "random":
            rng = random.Random(cfg.get("seed", 0))
            product = rng.sample(product, min(int(cfg.get("random_n", 50)), len(product)))
        combos = product
    else:
        raise ValueError("design must be oat, full or random")
    for extra in cfg.get("extra_variants", []):
        for k, v in extra.items():
            check_value(k, v)
        combos.append(dict(extra))

    variants, skipped, seen = [], [], set()
    for model in crossed:
        for ov in combos:
            settings = copy.deepcopy(baseline)
            for k, v in ov.items():
                _set(settings, k, v)
            if not models[model].get("chat", True) and "prompt.template" not in ov:
                settings["prompt"]["template"] = "raw"   # base models have no chat template
            if settings["decode"]["mode"] == "sample" and "decode.temperature" not in ov \
                    and settings["decode"]["temperature"] == 0.0:
                settings["decode"]["temperature"] = 0.7   # a sampling variant with no stated temperature
                settings["decode"]["n"] = max(settings["decode"]["n"], 1)
            label = _label(model, settings, baseline)
            why = invalid_reason(settings, models[model])
            if why:
                skipped.append((label, why))
                continue
            vid = _vid(model, settings, models[model])
            if vid in seen:
                continue
            seen.add(vid)
            variants.append(Variant(vid, label, model, settings))
    return Plan(cfg.get("name", "run"), variants, skipped, models, baseline, cfg)


def catalog() -> str:
    lines, total = [], 1
    for k, v in AXES.items():
        if isinstance(v, list):
            lines.append(f"{k:26s} {len(v):3d}  {', '.join(v)}")
            total *= len(v)
        else:
            lines.append(f"{k:26s}  free number ({v.__name__})")
    lines.append(f"\nfull product of the named options alone: {total:,} conditions per model (before free numbers)")
    return "\n".join(lines)
