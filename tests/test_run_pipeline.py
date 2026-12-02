import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dwsrun.analyze import analyze, wilson
from dwsrun.config import AXES, build_plan
from dwsrun.runner import load_results, run_plan


def cfg(dataset, models=None, **kw):
    base = {"name": "t", "dataset": str(dataset), "seed": 3, "select": {"per_spec": 3},
            "models": models or {"oracle": {"backend": "mock", "policy": "oracle"}}, "design": "oat"}
    base.update(kw)
    return base


def every_option(skip=()):
    return {k: list(v) for k, v in AXES.items() if isinstance(v, list) and k not in skip}


def run(plan, tmp_path):
    out = str(tmp_path / "out")
    run_plan(plan, out)
    return out


@pytest.mark.parametrize("fewshot", [0, 2])
def test_oracle_is_perfect_under_every_option_of_every_knob(dataset_path, tmp_path, fewshot):
    plan = build_plan(cfg(dataset_path, axes=every_option(), baseline={"prompt.fewshot_k": fewshot}))
    assert len(plan.variants) > 50
    out = run(plan, tmp_path)
    lines = list(load_results(out).values())
    assert lines and not [l for l in lines if l.get("error")]
    wrong = [(l["vid"], l["output"], l["gold"], l["parsed"]) for l in lines if not l["correct"]]
    assert not wrong, wrong[:3]
    assert all(l["strict"] for l in lines)


def test_resume_does_not_duplicate_and_finishes_a_partial_run(dataset_path, tmp_path):
    plan = build_plan(cfg(dataset_path, axes={"view.pack": ["terse", "json"]}))
    out = str(tmp_path / "out")
    first = run_plan(plan, out, max_prompts=10)["lines_written"]
    assert first == 10
    second = run_plan(plan, out)["lines_written"]
    total = sum(1 for n in ("results.shard0.jsonl",) for _ in open(f"{out}/{n}"))
    assert total == first + second and len(load_results(out)) == total
    assert run_plan(plan, out)["lines_written"] == 0


def test_shards_write_separate_files_and_cover_every_condition(dataset_path, tmp_path):
    plan = build_plan(cfg(dataset_path, axes={"view.pack": ["terse", "json", "log"]}))
    out = str(tmp_path / "out")
    for i in range(2):
        run_plan(plan, out, shard=(i, 2))
    assert {l["vid"] for l in load_results(out).values()} == {v.vid for v in plan.variants}


def test_invalid_combinations_are_skipped_with_a_reason(dataset_path):
    models = {"base": {"backend": "mock", "policy": "oracle", "chat": False},
              "api": {"backend": "openai", "id": "x"}}
    plan = build_plan(cfg(dataset_path, models=models, axes={"decode.mode": ["choice_logprob"],
                                                             "prompt.fewshot_source": ["any_cell"]}))
    reasons = " ".join(why for _, why in plan.skipped)
    assert "choice_logprob needs the hf or mock backend" in reasons
    assert "few-shot options without any examples" in reasons
    base = [v for v in plan.variants if v.model == "base"]
    assert base and all(v.settings["prompt"]["template"] == "raw" for v in base)


def test_unknown_knob_or_value_is_rejected(dataset_path):
    with pytest.raises(ValueError):
        build_plan(cfg(dataset_path, axes={"view.nope": [1]}))
    with pytest.raises(ValueError):
        build_plan(cfg(dataset_path, axes={"view.pack": ["nope"]}))


def test_reference_policies_and_report(dataset_path, tmp_path):
    models = {"oracle": {"backend": "mock", "policy": "oracle"},
              "random": {"backend": "mock", "policy": "random"},
              "garbage": {"backend": "mock", "policy": "garbage"},
              "cap2": {"backend": "mock", "policy": "capacity:2"}}
    plan = build_plan(cfg(dataset_path, models=models, select={"per_spec": 6}, axes={"scope": ["prefix_steps", "final_all"],
                                                                   "view.pack": ["terse"]}))
    out = run(plan, tmp_path)
    text = analyze(out)
    for section in ("Accuracy per condition", "Effect of each knob", "Mistake types", "Failure onset",
                    "Whole-world consistency"):
        assert section in text, section
    acc = {}
    for l in load_results(out).values():
        if l["k"] is None and l["probe_id"].endswith("#final"):
            acc.setdefault(l["vid"], []).append(l["correct"])
    labels = {v.vid: v.label for v in plan.variants}
    by_model = {labels[v].split(";")[0]: sum(a) / len(a) for v, a in acc.items() if "baseline" in labels[v]}
    assert by_model["model=oracle"] == 1.0 and by_model["model=garbage"] == 0.0
    assert 0.0 < by_model["model=random"] < 0.7
    garbage = [l for l in load_results(out).values() if l["category"] == "unparseable"]
    assert garbage


def test_capacity_policy_shows_a_failure_onset(dataset_path, tmp_path):
    models = {"cap2": {"backend": "mock", "policy": "capacity:2"}}
    plan = build_plan(cfg(dataset_path, models=models, select={"spec_regex": "mix/T06", "per_spec": 6},
                          baseline={"scope": "prefix_steps"}))
    out = run(plan, tmp_path)
    lines = [l for l in load_results(out).values()]
    assert all(l["correct"] for l in lines if l["prefix_T"] <= 2)
    assert any(not l["correct"] for l in lines if l["prefix_T"] > 2)


def test_wilson_interval():
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson(0, 0)[0] != wilson(0, 0)[0]   # nan


# ---- the OpenAI-compatible backend against a tiny local server
class Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append((self.path, body))
        n = body.get("n", 1)
        if self.path.endswith("/chat/completions"):
            choices = [{"message": {"content": "Answer: bin"}} for _ in range(n)]
        else:
            choices = [{"text": " bin"} for _ in range(n)]
        data = json.dumps({"choices": choices, "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_openai_compatible_backend(dataset_path, tmp_path):
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        models = {"srv": {"backend": "openai", "id": "tiny", "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                          "workers": 2}}
        plan = build_plan(cfg(dataset_path, models=models, axes={"prompt.template": ["raw"]},
                              extra_variants=[{"decode.mode": "sample", "decode.n": 3, "decode.temperature": 0.7}]))
        out = run(plan, tmp_path)
    finally:
        server.shutdown()
    paths = {p for p, _ in Handler.seen}
    assert paths == {"/v1/chat/completions", "/v1/completions"}
    lines = list(load_results(out).values())
    assert not [l for l in lines if l.get("error")]
    # the server always says "bin"; stories whose world has no bin cannot parse it
    assert {l["parsed"] for l in lines} == {"bin", None}
    assert all(l["category"] == "unparseable" for l in lines if l["parsed"] is None)
    assert max(l["sample"] for l in lines) == 2          # three samples for the sampling condition
    assert any(b.get("seed") is not None and b["n"] == 3 for _, b in Handler.seen)


def test_unreachable_server_is_recorded_not_fatal(dataset_path, tmp_path):
    models = {"dead": {"backend": "openai", "id": "x", "base_url": "http://127.0.0.1:9/v1", "retries": 1}}
    plan = build_plan(cfg(dataset_path, models=models, select={"per_spec": 1}))
    out = run(plan, tmp_path)
    lines = list(load_results(out).values())
    assert lines and all(l["error"] and l["category"] == "error" for l in lines)
    assert "0 scored replies" in analyze(out)
