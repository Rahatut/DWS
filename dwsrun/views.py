"""Views: change how a story is shown to the model without changing what is true.

Wording (pack), layout, renaming, framing, length padding and question phrasing are separate knobs.
Renaming is a bijection applied to the finished text, and the gold answer is mapped the same way.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field

from dwsbench.ops import REGISTRY

from dwsrun import vocab
from dwsrun.dataset import replay, stable_hash, world_index

PACKS: dict[str, dict[str, tuple[str, ...]]] = {
    "terse": {
        "put": ("{item}: {place}.",), "move": ("{item}: {src} -> {dst}.",),
        "undo": ("undo.",), "redo": ("redo.",), "narrate": ("note: {text}",),
    },
    "formal": {
        "put": ("Initially, the {item} was located in the {place}.", "At the outset, the {item} was situated in the {place}."),
        "move": ("The {item} was subsequently relocated from the {src} to the {dst}.",
                 "The {item} was thereafter transferred from the {src} to the {dst}."),
        "undo": ("The preceding modification was reversed.",),
        "redo": ("The reversed modification was reinstated.",),
        "narrate": ("{text}",),
    },
    "casual": {
        "put": ("So the {item}'s sitting in the {place}.", "To start, the {item} is just in the {place}."),
        "move": ("Then somebody carries the {item} from the {src} over to the {dst}.",
                 "After that the {item} gets shifted from the {src} to the {dst}."),
        "undo": ("Never mind, that last change did not happen after all.", "Scratch that, the latest change is cancelled."),
        "redo": ("Actually, the change that was just cancelled goes ahead after all.",),
        "narrate": ("{text}",),
    },
    # every ordinary pack names the destination LAST in a move sentence, so rewording never changes what a
    # "last place mentioned" shortcut would answer
    "alt_verbs": {
        "put": ("The {item} sits in the {place}.", "You will find the {item} in the {place}."),
        "move": ("Having come from the {src}, the {item} ends up in the {dst}.", "The {item} leaves the {src} and arrives in the {dst}."),
        "undo": ("The latest change is rolled back.",),
        "redo": ("The change that was rolled back is applied again.",),
        "narrate": ("{text}",),
    },
    # deliberate control, not a wording variant: the source comes last, so a "last place mentioned" shortcut
    # now answers wrongly. A model that drops on this pack but not on the others is leaning on that shortcut.
    "src_last_control": {
        "put": ("The {item} sits in the {place}.",),
        "move": ("The {item} ends up in the {dst}, having come from the {src}.",),
        "undo": ("The latest change is rolled back.",),
        "redo": ("The change that was rolled back is applied again.",),
        "narrate": ("{text}",),
    },
    # symbolic packs: one line per event, own numbering
    "log": {
        "put": ("PUT {item} {place}",), "move": ("MOVE {item} {src} {dst}",),
        "undo": ("UNDO",), "redo": ("REDO",), "narrate": ("NOTE {text}",),
    },
    "json": {},  # built with json.dumps, see _json_event
}
NATIVE_LAYOUT = {"log": "lines", "json": "lines"}


@dataclass(frozen=True)
class View:
    pack: str = "as_built"
    layout: str = "inline"
    rename: str = "none"
    frame: str = "none"
    pad_words: int = 0
    pad_pos: str = "before"
    q_phrasing: str = "where_now"


@dataclass
class Rendered:
    story: str
    question: str
    gold: str                 # in shown names
    asked: str                # in shown names
    places: list[str]         # shown names, shuffled
    items: list[str]          # shown names
    inverse: dict[str, str] = field(default_factory=dict)   # shown name -> original name
    mapping: dict[str, str] = field(default_factory=dict)   # original name -> shown name


# ------------------------------------------------------------------ renaming
def make_mapping(universe, mode: str, key: str) -> dict[str, str]:
    items, places = list(universe["items"]), list(universe["places"])
    rng = random.Random(stable_hash("rename", mode, key))
    if mode == "none":
        return {}
    if mode == "upper":
        return {n: n.upper() for n in items + places}
    if mode == "abstract":
        a = rng.sample(vocab.ABSTRACT_ITEMS, len(items))
        b = rng.sample(vocab.ABSTRACT_PLACES, len(places))
    elif mode == "alt_vocab":
        a = rng.sample(vocab.ALT_ITEMS, len(items))
        b = rng.sample(vocab.ALT_PLACES, len(places))
    elif mode == "nonce":
        pool = rng.sample(vocab.NONCE, len(items) + len(places))
        a, b = pool[: len(items)], pool[len(items):]
    elif mode == "permute":  # real words, wrong plausibility: swap names inside the original pools
        from dwsbench.gen.wordlists import ITEMS, PLACES
        a = rng.sample([w for w in ITEMS if w not in items], len(items))
        b = rng.sample([w for w in PLACES if w not in places], len(places))
    else:
        raise ValueError(f"unknown rename mode {mode!r}")
    return dict(zip(items, a)) | dict(zip(places, b))


def apply_names(text: str, mapping: dict[str, str]) -> str:
    """Replace whole words, all at once (so a new name is never replaced again)."""
    if not mapping:
        return text
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")\b")
    return pat.sub(lambda m: mapping[m.group(1)], text)


# ------------------------------------------------------------------ sentences
def _json_event(step, original: str) -> str:
    ev = step.event
    if ev.op == "narrate":
        return json.dumps({"op": "narrate", "text": original})
    return json.dumps({"op": ev.op, **dict(ev.args)})


def _pack_sentences(row: dict, pack: str, n_included: int, seed: int) -> list[str]:
    original = row["sentences"]
    if pack == "as_built":
        return list(original[:n_included])
    out = []
    for i, step in enumerate(replay(row).steps[:n_included]):
        op = step.event.op
        if pack == "json":
            out.append(_json_event(step, original[i]))
            continue
        templates = PACKS[pack].get(op)
        if templates is None:               # an op this pack has no wording for: keep the dataset's sentence
            out.append(original[i])
            continue
        tpl = templates[stable_hash(seed, row["instance_id"], i) % len(templates)]
        words = dict(REGISTRY[op].words(step))
        words["text"] = original[i]
        out.append(tpl.format(**words))
        if pack == "log":
            out[-1] = f"[{i + 1:02d}] {out[-1]}"
    return out


def _layout(sentences: list[str], layout: str) -> str:
    if layout == "inline":
        return " ".join(sentences)
    if layout == "lines":
        return "\n".join(sentences)
    if layout == "numbered":
        return "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
    if layout == "bulleted":
        return "\n".join(f"- {s}" for s in sentences)
    if layout == "steps":
        return "\n".join(f"Step {i}: {s}" for i, s in enumerate(sentences, 1))
    raise ValueError(f"unknown layout {layout!r}")


def _pad(sentences: list[str], view: View, key: str) -> list[str]:
    if view.pad_words <= 0:
        return sentences
    rng = random.Random(stable_hash("pad", key))
    pool = list(vocab.PAD_SENTENCES)
    rng.shuffle(pool)
    pad, words = [], 0
    for s in pool * 3:
        if words >= view.pad_words:
            break
        pad.append(s)
        words += len(s.split())
    if view.pad_pos == "before":
        return pad + sentences
    if view.pad_pos == "after":
        return sentences + pad
    if view.pad_pos == "spread":
        out, n, m = [], len(sentences), len(pad)
        slots: dict[int, list[str]] = {}
        for j, s in enumerate(pad):
            slots.setdefault(int((j + 1) * n / (m + 1)), []).append(s)
        for i, s in enumerate(sentences):
            out.append(s)
            out += slots.get(i + 1, [])
        return out
    raise ValueError(f"unknown pad_pos {view.pad_pos!r}")


# ------------------------------------------------------------------ main entry
def render(row: dict, view: View, upto: int | None = None, asked: str | None = None, seed: int = 0) -> Rendered:
    """Show the first `upto` body events (None = all) and ask where `asked` is (default: the target)."""
    asked = asked or row["target"]
    n_included = len(row["setup"]) + (len(row["body"]) if upto is None else upto)
    key = f"{seed}|{row['instance_id']}"
    mapping = make_mapping(row["universe"], view.rename, key)

    sentences = _pack_sentences(row, view.pack, n_included, seed)
    layout = NATIVE_LAYOUT.get(view.pack, view.layout)
    body = _layout(_pad(sentences, view, key), layout)
    frame = vocab.FRAMES[view.frame]
    story = apply_names(f"{frame}\n{body}" if frame else body, mapping)

    show = lambda n: mapping.get(n, n)
    question = apply_names(vocab.QUESTIONS[view.q_phrasing].format(asked=asked), mapping)
    gold_raw = row["step_gold"][world_index(row, upto)][asked]
    places = [show(p) for p in row["universe"]["places"]]
    random.Random(stable_hash("places", key)).shuffle(places)
    return Rendered(
        story=story, question=question, gold=show(gold_raw), asked=show(asked), places=places,
        items=[show(i) for i in row["universe"]["items"]],
        inverse={v: k for k, v in mapping.items()} if mapping else {},
        mapping=mapping,
    )
