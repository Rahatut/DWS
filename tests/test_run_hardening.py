"""Regression tests for the loopholes found in the harness review (each one failed before the fix)."""
import json
import re

import pytest

from dwsbench.gen.wordlists import ITEMS, PLACES
from dwsbench.ops import REGISTRY
from dwsrun import vocab
from dwsrun.analyze import analyze, cluster_ci, wilson
from dwsrun.backends.base import Decode, Gen
from dwsrun.backends.hf import check_spec
from dwsrun.config import build_plan
from dwsrun.parse import find_places, parse
from dwsrun.probes import probes_for
from dwsrun.prompts import PromptCfg, build_request
from dwsrun.runner import load_results, run_plan
from dwsrun.views import PACKS, View, _pack_sentences
from dwsrun.dataset import replay

PLACES_ = ["desk", "bin", "attic", "shelf"]


# ------------------------------------------------------------------ parser
@pytest.mark.parametrize("out", ["Answer: attic or bin", "Answer: not the desk, it is the attic",
                                 "Answer: bin / attic"])
def test_hedging_gets_no_credit(out):
    assert parse(out, PLACES_, "marker")[0] is None


def test_direct_reply_is_the_first_answer_not_a_made_up_continuation():
    out = "Answer: attic\n\nQuestion: Where is the cup now?\nAnswer: bin"
    assert parse(out, PLACES_, "marker", cot=False)[0] == "attic"
    assert parse(out, PLACES_, "marker", cot=True)[0] == "attic"   # the invented block is cut off either way
    assert parse("attic\n\nStory:\nThe cup is in the desk.", PLACES_, "bare", cot=False)[0] == "attic"


def test_cot_reply_uses_its_last_answer_line():
    assert parse("Answer: desk is my first guess.\nOn reflection:\nAnswer: shelf", PLACES_, "marker")[0] == "shelf"


def test_think_blocks_are_not_answers():
    assert parse("<think>maybe the desk, maybe the shelf</think>Answer: bin", PLACES_, "marker")[0] == "bin"
    assert parse("<think>maybe the desk, maybe the shelf", PLACES_, "marker")[0] is None


def test_truncated_reply_is_not_rescued_by_the_last_place_mentioned():
    ledger = "After sentence 1: key in desk.\nAfter sentence 2: key in bin.\nAfter sentence 3: key in attic."
    assert parse(ledger, PLACES_, "marker")[0] == "attic"                      # not flagged: old behaviour kept
    assert parse(ledger, PLACES_, "marker", truncated=True)[0] is None
    assert parse(ledger + "\nAnswer: shelf", PLACES_, "marker", truncated=True)[0] == "shelf"


@pytest.mark.parametrize("out", ["Answer: A man walks in", "Answer: a bin"])
def test_a_sentence_is_not_a_letter_label(out):
    letters = {"A": "desk", "B": "bin", "C": "attic", "D": "shelf"}
    got, method, _ = parse(out, PLACES_, "letter", letters)
    assert method != "letter"                      # never read the article "A"/"a" as option A
    assert got == ("bin" if "bin" in out else None)


def test_letter_labels_still_parse():
    letters = {"A": "desk", "B": "bin"}
    for out, want in (("Answer: B", "bin"), ("Answer: (B)", "bin"), ("answer: B.", "bin"), ("B", "bin"),
                      ("Reasoning.\nAnswer: A\n", "desk"), ("Answer: B) bin", "bin")):
        assert parse(out, PLACES_, "letter", letters)[0] == want, out


# ------------------------------------------------------------------ budgets, prompts
def test_reasoning_budget_grows_with_the_story_and_an_explicit_limit_wins():
    d = Decode()
    assert d.budget("ledger", "marker", 20, 3) > d.budget("ledger", "marker", 5, 3) >= 512
    assert d.budget("ledger", "marker", 40, 5) > 512
    assert d.budget("direct", "marker", 40, 5) == 24 and d.budget("brief", "marker", 40, 5) == 128
    assert Decode(max_new_tokens=77).budget("ledger", "marker", 40, 5) == 77


def test_a_fewshot_condition_never_runs_with_fewer_examples_than_asked(rows):
    r = rows[0]
    p = probes_for(r, "final_target")[0]
    with pytest.raises(ValueError, match="fewshot_k=999"):
        build_request(r, p, View(), PromptCfg(fewshot_k=999), rows, 0)
    rq = build_request(r, p, View(), PromptCfg(fewshot_k=2), rows, 0)
    assert rq.meta["n_demos"] == 2 and rq.meta["prompt_sha"]


# ------------------------------------------------------------------ vocabulary and wording packs
def _words(text):
    return set(re.findall(r"[a-z]+", re.sub(r"\{[a-z]+\}", " ", text.lower())))


def test_no_name_pool_collides_with_any_fixed_text_the_model_sees():
    fixed = set()
    for s in vocab.PAD_SENTENCES:
        fixed |= _words(s)
    for op in REGISTRY.values():
        for t in op.templates:
            fixed |= _words(t)
    for pk in PACKS.values():
        for ts in pk.values():
            for t in ts:
                fixed |= _words(t)
    for d in (vocab.INSTRUCTIONS, vocab.REASONING, vocab.SYSTEMS, vocab.QUESTIONS, vocab.FRAMES):
        for t in d.values():
            fixed |= _words(t)
    for pair in vocab.FORMATS.values():
        for t in pair:
            fixed |= _words(t)
    for name, pool in (("ITEMS", ITEMS), ("PLACES", PLACES), ("ALT_ITEMS", vocab.ALT_ITEMS),
                       ("ALT_PLACES", vocab.ALT_PLACES), ("NONCE", vocab.NONCE)):
        assert not set(pool) & fixed, (name, sorted(set(pool) & fixed))


def test_ordinary_packs_name_the_destination_last_and_only_the_control_does_not(rows):
    row = next(r for r in rows if r["spec"]["spec_id"].startswith("plain"))
    steps = replay(row).steps
    places = row["universe"]["places"]
    for pack in ["as_built", *PACKS]:
        out = _pack_sentences(row, pack, len(steps), 0)
        last_is_dst = []
        for i, st in enumerate(steps):
            if st.event.op == "move":
                hits = find_places(out[i], places)
                last_is_dst.append(hits[-1][1] == st.event.args["place"])
        assert last_is_dst
        assert (not any(last_is_dst)) if pack == "src_last_control" else all(last_is_dst), pack


# ------------------------------------------------------------------ resume safety, truncation, choice score
def cfg(dataset, models=None, **kw):
    base = {"name": "t", "dataset": str(dataset), "seed": 3, "select": {"per_spec": 2},
            "models": models or {"m": {"backend": "mock", "policy": "oracle"}}, "design": "oat"}
    base.update(kw)
    return base


def test_results_for_another_dataset_or_seed_are_refused_not_reused(dataset_path, tmp_path):
    out = str(tmp_path / "out")
    run_plan(build_plan(cfg(dataset_path)), out)
    other = tmp_path / "other.jsonl"
    other.write_text("".join(open(dataset_path).readlines()[1:]))          # a different file with the same ids
    with pytest.raises(RuntimeError, match="different dataset file or seed"):
        run_plan(build_plan(cfg(other)), out)
    with pytest.raises(RuntimeError, match="different dataset file or seed"):
        run_plan(build_plan(cfg(dataset_path, seed=4)), out)
    assert run_plan(build_plan(cfg(dataset_path)), out)["lines_written"] == 0     # same context still resumes


def test_condition_id_changes_when_the_model_behind_a_nickname_changes(dataset_path):
    def vid(spec):
        return build_plan(cfg(dataset_path, models={"m": spec})).variants[0].vid
    a = vid({"backend": "mock", "policy": "oracle"})
    assert a == vid({"backend": "mock", "policy": "oracle"})
    assert a != vid({"backend": "mock", "policy": "random"})
    assert vid({"backend": "mock", "policy": "oracle", "quant": "4bit"}) != a
    assert vid({"backend": "mock", "policy": "oracle", "api_key": "x"}) == a    # secrets never matter


def test_api_keys_are_not_written_to_the_manifest(dataset_path, tmp_path):
    out = str(tmp_path / "out")
    run_plan(build_plan(cfg(dataset_path, models={"m": {"backend": "mock", "policy": "oracle", "api_key": "SECRET"}})), out)
    assert "SECRET" not in open(f"{out}/manifest.shard0.json").read()


class FakeBackend:
    """Replies with fixed text and flags, to drive the runner through situations a mock policy cannot make."""
    def __init__(self, texts, truncated=None, scores=None, norm=None):
        self.texts, self.truncated, self.scores, self.norm = texts, truncated, scores, norm

    def generate(self, requests, decode, budgets):
        self.budgets = budgets
        return [Gen(list(self.texts), truncated=self.truncated) for _ in requests]

    def score_choices(self, requests):
        out = []
        for rq in requests:
            sc = {c: s for c, s in zip(rq.candidates, self.scores)}
            nm = {c: s for c, s in zip(rq.candidates, self.norm)}
            out.append(Gen([max(sc, key=sc.get)], scores=sc, scores_norm=nm))
        return out

    def close(self):
        pass


def test_a_cut_off_reply_is_recorded_and_not_scored_from_what_it_had_said_so_far(dataset_path, tmp_path, monkeypatch):
    fake = FakeBackend(["After sentence 1: x in desk.\nAfter sentence 2: x in bin."], truncated=[True])
    monkeypatch.setattr("dwsrun.runner.make_backend", lambda spec: fake)
    plan = build_plan(cfg(dataset_path, baseline={"prompt.reasoning": "ledger"}))
    out = str(tmp_path / "out")
    run_plan(plan, out)
    lines = list(load_results(out).values())
    assert lines and all(l["truncated"] and l["category"] == "unparseable" and l["method"] == "truncated" for l in lines)
    assert min(fake.budgets) >= 512
    assert "cut off %" in analyze(out)


def test_choice_decision_follows_the_configured_score(dataset_path, tmp_path, monkeypatch):
    # candidate 0 wins on the summed score, candidate 1 on the per-token score
    fake = FakeBackend([""], scores=[-1.0, -2.0, -9.0, -9.0], norm=[-1.0, -0.1, -9.0, -9.0])
    monkeypatch.setattr("dwsrun.runner.make_backend", lambda spec: fake)
    picked = {}
    for metric in ("sum", "mean"):
        plan = build_plan(cfg(dataset_path, select={"per_spec": 1}, baseline={
            "decode.mode": "choice_logprob", "decode.choice_score": metric, "prompt.answer_format": "bare"}))
        out = str(tmp_path / metric)
        run_plan(plan, out)
        lines = list(load_results(out).values())
        assert lines
        picked[metric] = {(l["probe_id"], l["parsed"]) for l in lines}
    assert picked["sum"] != picked["mean"]


def test_hf_model_entries_with_a_typo_are_refused_before_loading_anything():
    check_spec({"id": "x", "quant": "4bit", "dtype": "float16"})
    check_spec({"id": "x"})
    for bad in ({"quant": "4-bit"}, {"quant": "int4"}, {"dtype": "fp16"}, {"quant": "4bit", "bnb_quant_type": "nf8"}):
        with pytest.raises(ValueError):
            check_spec({"id": "x", **bad})


# ------------------------------------------------------------------ statistics
def test_interval_resamples_stories_not_probes():
    two_stories = {"a": [1.0] * 10, "b": [0.0] * 10}          # 20 probes, but only 2 independent stories
    mean, lo, hi, n = cluster_ci(two_stories, boots=500)
    assert mean == 0.5 and n == 20
    naive_lo, naive_hi = wilson(10, 20)
    assert (hi - lo) > (naive_hi - naive_lo) + 0.2


def test_report_flags_replies_that_needed_a_fallback_and_stale_results(dataset_path, tmp_path):
    out = str(tmp_path / "out")
    run_plan(build_plan(cfg(dataset_path)), out)
    with open(f"{out}/results.shard0.jsonl", "a") as f:
        f.write(json.dumps({"vid": "zz", "probe_id": "x#final", "sample": 0, "ctx": "other", "error": None}) + "\n")
    text = analyze(out)
    assert "clean format only" in text and "different dataset or seed" in text
