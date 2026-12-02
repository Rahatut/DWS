"""Load dataset.jsonl, pick a deterministic subset, and replay a story's events."""
from __future__ import annotations

import hashlib
import json
import re

from dwsbench.core import runner
from dwsbench.core.types import Event, Trace, Universe


def stable_hash(*parts) -> int:
    """A hash that is the same on every machine and Python run (unlike hash())."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select(rows: list[dict], spec_regex: str | None = None, per_spec: int | None = None,
           seed: int = 0, instance_ids: list[str] | None = None) -> list[dict]:
    """Subset of rows. per_spec keeps the same stories for the same seed, whatever the file order."""
    if instance_ids:
        wanted = set(instance_ids)
        rows = [r for r in rows if r["instance_id"] in wanted]
    if spec_regex:
        rx = re.compile(spec_regex)
        rows = [r for r in rows if rx.search(r["spec"]["spec_id"])]
    if per_spec:
        by_spec: dict[str, list[dict]] = {}
        for r in rows:
            by_spec.setdefault(r["spec"]["spec_id"], []).append(r)
        rows = [r for sid in by_spec
                for r in sorted(by_spec[sid], key=lambda r: stable_hash(seed, r["instance_id"]))[:per_spec]]
    return rows


_CACHE: dict[str, Trace] = {}


def replay(row: dict) -> Trace:
    """Replay the stored events through the simulator (cached per instance)."""
    iid = row["instance_id"]
    if iid not in _CACHE:
        uni = Universe(tuple(row["universe"]["items"]), tuple(row["universe"]["places"]))
        ev = lambda lst: tuple(Event(e["op"], e["args"]) for e in lst)
        _CACHE[iid] = runner.run(uni, ev(row["setup"]), ev(row["body"]))
    return _CACHE[iid]


def world_index(row: dict, upto: int | None) -> int:
    """Index into step_gold of the world after `upto` body events (None = all of them)."""
    n_body = len(row["body"])
    k = n_body if upto is None else upto
    return len(row["setup"]) - 1 + k


def history(row: dict, item: str, upto: int | None = None) -> list[str | None]:
    """Where `item` was after each event (setup first), up to and including `upto` body events."""
    return [w[item] for w in row["step_gold"][: world_index(row, upto) + 1]]
