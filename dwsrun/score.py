"""Score one answer and say what kind of mistake it was, using the simulator's record of every world."""
from __future__ import annotations

from dwsrun.dataset import history, world_index
from dwsrun.probes import Probe

CATEGORIES = ("correct", "unparseable", "initial", "ignored_history", "stale", "other_item", "unvisited_place")


def classify(row: dict, probe: Probe, answer_original: str | None) -> tuple[str, int | None]:
    """answer_original is in the dataset's own names (rename already undone). Returns (category, lag)."""
    if answer_original is None:
        return "unparseable", None
    gold = probe.gold
    if answer_original == gold:
        return "correct", None

    n_setup = len(row["setup"])
    idx = world_index(row, probe.upto)
    hist = history(row, probe.asked, probe.upto)

    if answer_original == hist[n_setup - 1]:
        return "initial", idx - (n_setup - 1)

    events = (row["setup"] + row["body"])[: idx + 1]
    if any(e["op"] in ("undo", "redo") for e in events):
        last_set = next((e["args"]["place"] for e in reversed(events)
                         if e["op"] in ("put", "move") and e["args"].get("item") == probe.asked), None)
        if last_set == answer_original:
            return "ignored_history", None   # answered where the item was last put, ignoring undo/redo

    for j in range(idx - 1, -1, -1):
        if hist[j] == answer_original:
            return "stale", idx - j

    here = row["step_gold"][idx]
    if any(p == answer_original for it, p in here.items() if it != probe.asked):
        return "other_item", None
    return "unvisited_place", None
