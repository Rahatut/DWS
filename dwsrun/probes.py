"""A probe is one question asked about one story at one moment."""
from __future__ import annotations

from dataclasses import dataclass, field

from dwsrun.dataset import history, world_index


@dataclass(frozen=True)
class Probe:
    probe_id: str
    instance_id: str
    spec_id: str
    asked: str            # original item name
    upto: int | None      # body events shown (None = all)
    n_body: int
    gold: str             # original place name
    prefix_T: int         # body steps up to this point after which the asked item's place differs
    spec: dict = field(default_factory=dict, hash=False, compare=False)


def prefix_changes(row: dict, item: str, upto: int | None) -> int:
    hist = history(row, item, upto)
    start = len(row["setup"])  # first body index
    return sum(1 for i in range(start, len(hist)) if hist[i] != hist[i - 1])


def make_probe(row: dict, asked: str, upto: int | None, tag: str) -> Probe:
    k = len(row["body"]) if upto is None else upto
    return Probe(
        probe_id=f"{row['instance_id']}#{tag}", instance_id=row["instance_id"], spec_id=row["spec"]["spec_id"],
        asked=asked, upto=upto, n_body=len(row["body"]),
        gold=row["step_gold"][world_index(row, upto)][asked], prefix_T=prefix_changes(row, asked, k),
        spec=dict(row["spec"]),
    )


SCOPES = ("final_target", "final_all", "prefix_steps", "prefix_quarters")


def probes_for(row: dict, scope: str) -> list[Probe]:
    n = len(row["body"])
    if scope == "final_target":
        return [make_probe(row, row["target"], None, "final")]
    if scope == "final_all":
        return [make_probe(row, item, None, f"item:{item}") for item in row["universe"]["items"]]
    if scope == "prefix_steps":
        return [make_probe(row, row["target"], k, f"k{k:02d}") for k in range(n + 1)]
    if scope == "prefix_quarters":
        ks = sorted({round(n * q) for q in (0.0, 0.25, 0.5, 0.75, 1.0)})
        return [make_probe(row, row["target"], k, f"k{k:02d}") for k in ks]
    raise ValueError(f"unknown scope {scope!r}")
