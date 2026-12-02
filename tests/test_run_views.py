import json
import re

import pytest

from dwsbench.core import runner
from dwsbench.core.types import Event, Universe
from dwsbench.gen.wordlists import ITEMS, PLACES
from dwsrun import vocab
from dwsrun.config import AXES
from dwsrun.views import PACKS, View, apply_names, make_mapping, render


def test_as_built_reproduces_the_dataset(rows):
    for r in rows:
        x = render(r, View())
        assert x.story == r["story"] and x.question == r["question"] and x.gold == r["gold"]


@pytest.mark.parametrize("rename", AXES["view.rename"])
def test_rename_is_a_bijection_and_gold_follows(rows, rename):
    for r in rows[:20]:
        m = make_mapping(r["universe"], rename, "k")
        assert len(set(m.values())) == len(m)
        x = render(r, View(rename=rename))
        assert x.gold in x.places and x.asked in x.items
        assert x.inverse.get(x.gold, x.gold) == r["gold"]


@pytest.mark.parametrize("rename", AXES["view.rename"])
@pytest.mark.parametrize("pad", [0, 60])
def test_json_view_replays_to_the_same_gold(rows, rename, pad):
    """Read the story back from the json view, undo the renaming, replay it: the answer must match."""
    for r in rows:
        x = render(r, View(pack="json", rename=rename, pad_words=pad, pad_pos="spread"))
        events = []
        for line in x.story.splitlines():
            if not line.startswith("{"):
                continue   # padding sentence
            d = json.loads(line)
            if d["op"] == "narrate":
                continue
            args = {k: x.inverse.get(v, v) for k, v in d.items() if k != "op"}
            events.append(Event(d["op"], args))
        uni = Universe(tuple(r["universe"]["items"]), tuple(r["universe"]["places"]))
        n_setup = len(r["setup"])
        trace = runner.run(uni, tuple(events[:n_setup]), tuple(events[n_setup:]))
        assert trace.final.world.place_of[r["target"]] == r["gold"]


@pytest.mark.parametrize("pack", [p for p in AXES["view.pack"] if p != "as_built"])
def test_every_pack_names_every_event(rows, pack):
    for r in rows:
        x = render(r, View(pack=pack))
        for step in runner.run(Universe(tuple(r["universe"]["items"]), tuple(r["universe"]["places"])),
                               tuple(Event(e["op"], e["args"]) for e in r["setup"]),
                               tuple(Event(e["op"], e["args"]) for e in r["body"])).steps:
            if step.event.op in ("put", "move"):
                assert step.event.args["item"] in x.story and step.event.args["place"] in x.story


def test_prefix_gold_and_length(rows):
    for r in rows[:12]:
        for k in range(len(r["body"]) + 1):
            x = render(r, View(), upto=k)
            assert x.gold == r["step_gold"][len(r["setup"]) - 1 + k][r["target"]]
            assert len(re.findall(r"\.", x.story)) == len(r["setup"]) + k


def test_padding_adds_words_but_no_names(rows):
    r = rows[0]
    base, padded = render(r, View()), render(r, View(pad_words=100, pad_pos="before"))
    assert len(padded.story.split()) >= len(base.story.split()) + 100
    names = set(ITEMS) | set(PLACES)
    for s in vocab.PAD_SENTENCES:
        assert not names & set(re.findall(r"[a-z]+", s.lower())), s


def test_fixed_texts_never_contain_a_name():
    """Renaming replaces whole words in finished text, so no template word may be a name."""
    names = set(ITEMS) | set(PLACES) | set(vocab.ALT_ITEMS) | set(vocab.ALT_PLACES) | set(vocab.NONCE) | {"object", "zone"}
    texts = []
    for pack in PACKS.values():
        texts += [t for tpls in pack.values() for t in tpls]
    for table in (vocab.FRAMES, vocab.QUESTIONS, vocab.SYSTEMS, vocab.INSTRUCTIONS, vocab.REASONING):
        texts += list(table.values())
    for pair in vocab.FORMATS.values():
        texts += list(pair)
    for t in texts:
        words = set(re.findall(r"[a-z]+", re.sub(r"\{[a-z]+\}", " ", t.lower())))
        assert not words & names, (t, words & names)


def test_pools_do_not_overlap():
    assert not set(vocab.ALT_ITEMS) & (set(ITEMS) | set(PLACES))
    assert not set(vocab.ALT_PLACES) & (set(ITEMS) | set(PLACES))
    assert not set(vocab.NONCE) & (set(ITEMS) | set(PLACES) | set(vocab.ALT_ITEMS) | set(vocab.ALT_PLACES))


def test_apply_names_is_simultaneous():
    assert apply_names("a b", {"a": "b", "b": "a"}) == "b a"
    assert apply_names("zone 10 zone 1", {"zone 1": "x"}) == "zone 10 x"
