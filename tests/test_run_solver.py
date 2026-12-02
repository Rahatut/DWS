"""Independent check that the PROMPT TEXT alone determines the gold answer, under every wording, layout, renaming,
frame, padding and question phrasing.

The oracle policy used elsewhere reads the stored gold, so it cannot notice a view that drops, reorders or garbles
information. This solver reads only the story text the model would see: it recognises each sentence by the
templates, replays the events with its own small timeline, and must land on the gold the view claims.
It does not use dwsbench's simulator.
"""
import itertools
import json
import re

import pytest

from dwsbench.ops import REGISTRY
from dwsrun.probes import probes_for
from dwsrun.views import PACKS, View, render

RENAMES = ["none", "upper", "permute", "alt_vocab", "abstract", "nonce"]
PACK_NAMES = ["as_built", *PACKS]
LAYOUTS = ["inline", "lines", "numbered", "bulleted", "steps"]
FRAMES = ["none", "log", "diary", "report"]
HOLES = {"item": "item", "place": "place", "src": "place", "dst": "place"}


def _templates(pack: str, op: str):
    if pack not in ("as_built", "json") and op in PACKS[pack]:
        return PACKS[pack][op]
    return REGISTRY[op].templates


def _compile(template: str, items: list[str], places: list[str]):
    alt = {k: "(?:" + "|".join(re.escape(n) for n in sorted(v, key=len, reverse=True)) + ")"
           for k, v in (("item", items), ("place", places))}
    out = []
    for part in re.split(r"(\{[a-z]+\})", template):
        m = re.fullmatch(r"\{([a-z]+)\}", part)
        if m:
            out.append(f"(?<!\\w)(?P<{m.group(1)}>{alt[HOLES[m.group(1)]]})(?!\\w)")
        else:
            out.append(re.escape(part))
    return re.compile("".join(out))


def solve(story: str, pack: str, items: list[str], places: list[str], asked: str) -> str | None:
    events = []
    if pack == "json":
        for line in story.splitlines():
            line = line.strip()
            if line.startswith("{"):
                obj = json.loads(line)
                if obj["op"] != "narrate":
                    events.append((obj["op"], obj))
    else:
        pats = [(op, _compile(t, items, places)) for op in ("put", "move", "undo", "redo")
                for t in _templates(pack, op)]
        pos = 0
        while True:
            best = None
            for op, rx in pats:
                m = rx.search(story, pos)
                if m and (best is None or (m.start(), -(m.end() - m.start())) < (best[1].start(), -(best[1].end() - best[1].start()))):
                    best = (op, m)
            if best is None:
                break
            events.append((best[0], best[1].groupdict()))
            pos = best[1].end()

    worlds, ptr, floor, sealed = [{}], 0, 0, False
    for op, g in events:
        if op != "put" and not sealed:
            floor, sealed = ptr, True
        if op == "put":
            worlds = worlds[: ptr + 1] + [{**worlds[ptr], g["item"]: g["place"]}]
            ptr += 1
        elif op == "move":
            assert g.get("src") is None or worlds[ptr].get(g["item"]) == g["src"], "move names a wrong source"
            worlds = worlds[: ptr + 1] + [{**worlds[ptr], g["item"]: g.get("dst") or g["place"]}]
            ptr += 1
        elif op == "undo":
            ptr = max(floor, ptr - 1)
        elif op == "redo":
            ptr = min(len(worlds) - 1, ptr + 1)
    return worlds[ptr].get(asked)


def _views():
    for i, (pack, rename) in enumerate(itertools.product(PACK_NAMES, RENAMES)):
        yield View(pack=pack, rename=rename, layout=LAYOUTS[i % 5], frame=FRAMES[i % 4],
                   pad_words=[0, 60][i % 2], pad_pos=["before", "after", "spread"][i % 3],
                   q_phrasing=["where_now", "locate"][i % 2])


def test_the_prompt_text_alone_gives_the_gold_answer_in_every_view(rows):
    checked = 0
    for view in _views():
        for row in rows:
            for scope in ("final_all", "prefix_quarters"):
                for pr in probes_for(row, scope):
                    rd = render(row, view, pr.upto, pr.asked, seed=11)
                    got = solve(rd.story, view.pack, rd.items, rd.places, rd.asked)
                    assert got == rd.gold, (view, pr.probe_id, rd.story, got, rd.gold)
                    checked += 1
    assert checked > 5000


def test_the_solver_notices_a_broken_view(rows):
    """Guard against a solver that cannot fail: drop the last event from the text and it must disagree somewhere."""
    row = next(r for r in rows if r["spec"]["spec_id"].startswith("plain"))
    rd = render(row, View(), None, row["target"], seed=0)
    assert solve(rd.story, "as_built", rd.items, rd.places, rd.asked) == rd.gold
    cut = " ".join(row["sentences"][:-1])      # every body step of a "plain" story changes the target
    assert solve(cut, "as_built", rd.items, rd.places, rd.asked) != rd.gold
