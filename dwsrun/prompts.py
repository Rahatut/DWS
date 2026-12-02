"""Turn a probe into a model request: system text, instruction, question placement, reasoning cue,
answer format, option lists, few-shot demos, and chat versus raw-completion layout."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

from dwsrun import vocab
from dwsrun.dataset import history, stable_hash, world_index
from dwsrun.probes import Probe
from dwsrun.views import View, apply_names, render

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class PromptCfg:
    system: str = "none"
    instruction: str = "plain"
    reasoning: str = "direct"
    answer_format: str = "marker"
    options: str = "none"
    q_position: str = "after"
    fewshot_k: int = 0
    fewshot_source: str = "same_cell"
    fewshot_layout: str = "inline"
    template: str = "chat"


@dataclass
class Request:
    messages: list[dict] | None = None   # chat layout
    text: str | None = None              # raw-completion layout
    prefill: str = ""                    # forced start of the reply (choice scoring)
    candidates: tuple[str, ...] = ()
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------ pieces
def _options_line(cfg: PromptCfg, rendered, key: str) -> tuple[str, dict[str, str]]:
    """Returns (text, letter -> shown place)."""
    if cfg.answer_format == "letter":
        order = list(rendered.places)
        random.Random(stable_hash("letters", key)).shuffle(order)
        letters = {LETTERS[i]: p for i, p in enumerate(order)}
        return "Options:\n" + "\n".join(f"{l}. {p}" for l, p in letters.items()), letters
    if cfg.options == "places":
        return "Possible places: " + ", ".join(rendered.places) + ".", {}
    if cfg.options == "places_items":
        return ("Possible items: " + ", ".join(rendered.items) + ". Possible places: "
                + ", ".join(rendered.places) + "."), {}
    return "", {}


def _cue(cfg: PromptCfg) -> str:
    cot = cfg.reasoning != "direct"
    fmt = vocab.FORMATS[cfg.answer_format][1 if cot else 0]
    return " ".join(x for x in (vocab.REASONING[cfg.reasoning], fmt) if x)


def _user_text(cfg: PromptCfg, rendered, options: str, with_instruction: bool = True) -> str:
    parts = []
    if with_instruction and vocab.INSTRUCTIONS[cfg.instruction]:
        parts.append(vocab.INSTRUCTIONS[cfg.instruction])
    q = f"Question: {rendered.question}"
    if cfg.q_position in ("before", "both"):
        parts.append(q)
    parts.append("Story:\n" + rendered.story)
    if cfg.q_position in ("after", "both"):
        parts.append(q)
    if options:
        parts.append(options)
    parts.append(_cue(cfg))
    return "\n\n".join(p for p in parts if p)


def _scratch(row: dict, probe: Probe, cfg: PromptCfg, mapping: dict) -> str:
    """Reasoning text for a demo, written from the simulator's own record of the world."""
    r = cfg.reasoning
    if r == "direct":
        return ""
    n_setup = len(row["setup"])
    idx = world_index(row, probe.upto)
    if r == "ledger":
        lines = []
        for i in range(idx + 1):
            w = row["step_gold"][i]
            placed = ", ".join(f"{it} in {pl}" for it, pl in w.items() if pl is not None)
            lines.append(f"After sentence {i + 1}: {placed}.")
        text = "\n".join(lines) + "\n"
    elif r == "brief":
        text = f"The latest change that affects the {probe.asked} leaves it in the {probe.gold}.\n"
    else:  # zero_shot_cot, target_trace, self_check
        hist = history(row, probe.asked, probe.upto)[n_setup - 1:]
        path = [hist[0]] + [b for a, b in zip(hist, hist[1:]) if a != b]
        text = f"Tracking the {probe.asked}: " + " -> ".join(path) + ".\n"
        if r == "self_check":
            text += "Re-reading the story gives the same result.\n"
    return apply_names(text, mapping)


def final_text(cfg: PromptCfg, rendered, letters: dict[str, str]) -> str:
    gold = rendered.gold
    direct = cfg.reasoning == "direct"
    f = cfg.answer_format
    if f == "marker":
        return f"Answer: {gold}"
    if f == "bare":
        return gold
    if f == "json":
        return '{"answer": "%s"}' % gold
    if f == "sentence":
        return f"The {rendered.asked} is in the {gold}."
    letter = next(l for l, p in letters.items() if p == gold)
    return letter if direct else f"Answer: {letter}"


def pick_demos(rows: list[dict], row: dict, cfg: PromptCfg, seed: int) -> list[dict]:
    if cfg.fewshot_k <= 0:
        return []
    sid = row["spec"]["spec_id"]
    pool = [r for r in rows if r["instance_id"] != row["instance_id"]]
    if cfg.fewshot_source == "same_cell":
        pool = [r for r in pool if r["spec"]["spec_id"] == sid]
    elif cfg.fewshot_source == "easy":
        pool = [r for r in pool if r["spec"]["T"] <= 2 and r["spec"]["V"] == 0]
    pool.sort(key=lambda r: stable_hash(seed, row["instance_id"], r["instance_id"]))
    if len(pool) < cfg.fewshot_k:
        # never quietly run a "k-shot" condition with fewer examples than its label says
        raise ValueError(f"fewshot_k={cfg.fewshot_k} with source {cfg.fewshot_source!r}, but only {len(pool)} "
                         f"other stories qualify for {sid} (build more stories or lower k)")
    return pool[: cfg.fewshot_k]


# ------------------------------------------------------------------ build
def build_request(row: dict, probe: Probe, view: View, cfg: PromptCfg, rows: list[dict], seed: int,
                  scoring: str = "generate") -> Request:
    rendered = render(row, view, probe.upto, probe.asked, seed)
    options, letters = _options_line(cfg, rendered, probe.probe_id)
    system = vocab.SYSTEMS[cfg.system]
    raw = cfg.template == "raw"
    cot = cfg.reasoning != "direct"

    demos = []
    for d in pick_demos(rows, row, cfg, seed):
        dp = Probe(f"{d['instance_id']}#demo", d["instance_id"], d["spec"]["spec_id"], d["target"], None,
                   len(d["body"]), d["step_gold"][-1][d["target"]], 0)
        dr = render(d, view, None, d["target"], seed)
        d_opts, d_letters = _options_line(cfg, dr, dp.probe_id)
        scratch = _scratch(d, dp, cfg, dr.mapping)
        demos.append((_user_text(cfg, dr, d_opts, with_instruction=False), scratch + final_text(cfg, dr, d_letters)))

    user = _user_text(cfg, rendered, options)
    meta = {"places": rendered.places, "inverse": rendered.inverse, "fmt": cfg.answer_format, "letters": letters,
            "gold": rendered.gold, "asked": rendered.asked, "story_text": rendered.story,
            "prefix_T": probe.prefix_T, "reasoning": cfg.reasoning,
            "n_events": len(row["setup"]) + (len(row["body"]) if probe.upto is None else probe.upto),
            "n_items": len(row["universe"]["items"]), "n_demos": len(demos)}

    if scoring == "choice":
        meta["cand_to_place"] = {l: p for l, p in letters.items()} if letters else {p: p for p in rendered.places}
        candidates = tuple(meta["cand_to_place"])
    else:
        candidates = ()

    if raw:
        cue = "Reasoning:" if cot else "Answer:"
        blocks = []
        for u, a in demos:
            tail = f"Reasoning: {a}" if cot else (a if a.startswith("Answer:") else f"Answer: {a}")
            # a demo shows the story, question and options, then the finished answer (its own cue line is dropped)
            blocks.append(u.rsplit("\n\n", 1)[0] + "\n\n" + tail)
        text = "\n\n".join(x for x in (system, *blocks, user + "\n\n" + cue) if x)
        meta["prompt_sha"] = hashlib.sha1(text.encode()).hexdigest()[:12]
        return Request(text=text, candidates=candidates, meta=meta)

    msgs = [{"role": "system", "content": system}] if system else []
    if cfg.fewshot_layout == "turns":
        for u, a in demos:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": user})
    elif demos:
        ex = "\n\n".join(f"Example {i}:\n{u}\n\nReply: {a}" for i, (u, a) in enumerate(demos, 1))
        msgs.append({"role": "user", "content": f"{ex}\n\nNow the real question.\n\n{user}"})
    else:
        msgs.append({"role": "user", "content": user})
    prefill = "Answer:" if scoring == "choice" else ""
    meta["prompt_sha"] = hashlib.sha1(json.dumps([msgs, prefill]).encode()).hexdigest()[:12]
    return Request(messages=msgs, prefill=prefill, candidates=candidates, meta=meta)
