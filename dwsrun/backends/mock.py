"""Reference policies, not models. They read the request's side information (meta), never the prompt text,
so they test the harness and give chance / heuristic baselines next to real models."""
from __future__ import annotations

import random

from dwsrun.backends.base import Backend, Decode, Gen
from dwsrun.dataset import stable_hash
from dwsrun.parse import find_places


def _format(meta: dict, place: str, cot: bool) -> str:
    fmt = meta["fmt"]
    lead = "Thinking it through.\n" if cot else ""
    if fmt == "json":
        return lead + '{"answer": "%s"}' % place
    if fmt == "sentence":
        return lead + f"The {meta['asked']} is in the {place}."
    if fmt == "letter":
        letter = next(l for l, p in meta["letters"].items() if p == place)
        return lead + (f"Answer: {letter}" if cot else letter)
    if fmt == "bare":
        return lead + place
    return lead + f"Answer: {place}"


class MockBackend(Backend):
    """policy: oracle | random | recency | first_mention | noisy:<p> | capacity:<k> | garbage"""
    supports_logprob = True

    def __init__(self, spec: dict):
        self.policy = spec.get("policy", "oracle")
        self.seed = int(spec.get("seed", 0))

    def _answer(self, req, sample: int) -> str:
        m = req.meta
        rng = random.Random(stable_hash(self.policy, self.seed, m["story_text"], m["asked"], sample))
        pol = self.policy
        if pol == "oracle":
            return m["gold"]
        if pol == "random":
            return rng.choice(m["places"])
        if pol == "recency":   # the last place named in the story
            hits = find_places(m["story_text"], m["places"])
            return hits[-1][1] if hits else rng.choice(m["places"])
        if pol == "first_mention":   # the first place named in the story
            hits = [h for h in find_places(m["story_text"], m["places"])]
            return hits[0][1] if hits else rng.choice(m["places"])
        if pol.startswith("noisy:"):
            return m["gold"] if rng.random() >= float(pol.split(":")[1]) else rng.choice(m["places"])
        if pol.startswith("capacity:"):   # right until more than k changes, then guesses
            return m["gold"] if m["prefix_T"] <= int(pol.split(":")[1]) else rng.choice(m["places"])
        raise ValueError(f"unknown mock policy {pol!r}")

    def generate(self, requests, decode: Decode, budgets):
        out = []
        for req in requests:
            if self.policy == "garbage":
                out.append(Gen(["I am not sure what you mean."] * decode.n))
                continue
            cot = req.meta.get("reasoning", "direct") != "direct"
            out.append(Gen([_format(req.meta, self._answer(req, i), cot) for i in range(decode.n)],
                           n_in=len(req.meta["story_text"].split()), n_out=8))
        return out

    def score_choices(self, requests):
        out = []
        for req in requests:
            place = self._answer(req, 0)
            c2p = req.meta["cand_to_place"]
            scores = {c: (-0.1 if p == place else -3.0) for c, p in c2p.items()}
            best = max(scores, key=scores.get)
            out.append(Gen([best], scores=scores, scores_norm=dict(scores)))
        return out
