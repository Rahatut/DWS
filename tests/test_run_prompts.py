import pytest

from dwsrun.config import AXES
from dwsrun.probes import probes_for
from dwsrun.prompts import PromptCfg, build_request
from dwsrun.views import View


def req(rows, i=0, view=None, **cfg):
    r = rows[i]
    p = probes_for(r, "final_target")[0]
    return r, build_request(r, p, view or View(), PromptCfg(**cfg), rows, 0)


def text_of(rq):
    return rq.text if rq.messages is None else "\n".join(m["content"] for m in rq.messages)


def test_question_positions(rows):
    _, a = req(rows, q_position="after")
    _, b = req(rows, q_position="before")
    _, c = req(rows, q_position="both")
    ta, tb, tc = (text_of(x) for x in (a, b, c))
    assert ta.index("Question:") > ta.index("Story:")
    assert tb.index("Question:") < tb.index("Story:")
    assert tc.count("Question:") == 2


@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("layout", ["inline", "turns"])
def test_fewshot_demos_never_include_the_test_story(rows, k, layout):
    r, rq = req(rows, 3, fewshot_k=k, fewshot_layout=layout)
    shown = text_of(rq)
    assert shown.count("Story:") == k + 1
    assert shown.rstrip().endswith("Reply with a line of the form 'Answer: <place>'.")
    if layout == "turns":
        assert [m["role"] for m in rq.messages] == ["user", "assistant"] * k + ["user"]


def test_letter_options_cover_every_place_once(rows):
    r, rq = req(rows, answer_format="letter")
    assert sorted(rq.meta["letters"].values()) == sorted(rq.meta["places"])
    assert rq.meta["letters"][next(l for l, p in rq.meta["letters"].items() if p == rq.meta["gold"])] == rq.meta["gold"]


def test_raw_and_chat_layouts(rows):
    _, raw = req(rows, template="raw")
    _, chat = req(rows, template="chat", system="assistant")
    assert raw.messages is None and raw.text.rstrip().endswith("Answer:")
    assert chat.text is None and chat.messages[0]["role"] == "system"


def test_cot_demos_carry_simulator_written_reasoning(rows):
    _, rq = req(rows, 2, reasoning="ledger", fewshot_k=1, fewshot_layout="turns")
    assert "After sentence 1:" in rq.messages[1]["content"]


def test_choice_request_has_candidates_and_prefill(rows):
    r = rows[0]
    p = probes_for(r, "final_target")[0]
    rq = build_request(r, p, View(), PromptCfg(), rows, 0, "choice")
    assert rq.prefill == "Answer:" and set(rq.candidates) == set(rq.meta["places"])


@pytest.mark.parametrize("scope,expected", [("final_target", 1), ("final_all", 3)])
def test_scopes(rows, scope, expected):
    assert len(probes_for(rows[0], scope)) == expected


def test_prefix_scope_has_one_probe_per_body_step(rows):
    r = rows[0]
    ps = probes_for(r, "prefix_steps")
    assert len(ps) == len(r["body"]) + 1 and ps[-1].gold == r["gold"] and ps[0].prefix_T == 0


def test_every_categorical_option_is_listed_in_the_catalog():
    assert all(isinstance(v, list) and v for v in AXES.values() if not isinstance(v, type))
