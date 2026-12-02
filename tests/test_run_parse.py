import pytest

from dwsrun.parse import parse

PLACES = ["bin", "attic", "desk", "zone 1", "zone 10"]


@pytest.mark.parametrize("out,fmt,want,strict", [
    ("Answer: desk", "marker", "desk", True),
    ("answer:  the Desk.", "marker", "desk", True),
    ("desk", "bare", "desk", True),
    ("The desk.", "bare", "desk", True),
    ('{"answer": "attic"}', "json", "attic", True),
    ('Reasoning...\n{"answer": "bin"}', "json", "bin", True),
    ("The shoe is in the attic.", "sentence", "attic", True),
    ("First in the bin, then the attic, then the desk.\nAnswer: desk", "marker", "desk", True),
    ("First in the bin, then the attic. So it ends in the desk", "marker", "desk", False),
    ("zone 10", "bare", "zone 10", True),
    ("it is in zone 1 now", "bare", "zone 1", False),
    ("I am not sure", "marker", None, False),
    ("", "marker", None, False),
])
def test_parse(out, fmt, want, strict):
    got, method, s = parse(out, PLACES, fmt)
    assert (got, s) == (want, strict), method


def test_letter_format():
    letters = {"A": "bin", "B": "desk"}
    assert parse("B", PLACES, "letter", letters)[0] == "desk"
    assert parse("Answer: (A)", PLACES, "letter", letters)[0] == "bin"
    assert parse("Answer: C", PLACES, "letter", letters)[0] is None


def test_cot_replies_are_not_scored_by_mention():
    # the gold place appears, but the final answer is another place
    got, _, _ = parse("It might be the desk. Actually no.\nAnswer: attic", PLACES, "marker")
    assert got == "attic"
