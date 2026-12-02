"""python -m dwsrun axes | plan CONFIG | show CONFIG | run CONFIG --out DIR | analyze DIR"""
from __future__ import annotations

import argparse
import json
import sys

from dwsrun import dataset
from dwsrun.analyze import analyze
from dwsrun.config import build_plan, catalog, load_config
from dwsrun.runner import build_requests, estimate, run_plan


def _setup(path: str):
    cfg = load_config(path)
    plan = build_plan(cfg)
    all_rows = dataset.load_rows(cfg["dataset"])
    sel = cfg.get("select", {})
    seed = int(cfg.get("seed", 0))
    rows = dataset.select(all_rows, sel.get("spec_regex"), sel.get("per_spec"), sel.get("seed", seed), sel.get("instance_ids"))
    return cfg, plan, all_rows, rows, seed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dwsrun")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("axes", help="list every knob and its options")
    p = sub.add_parser("plan", help="list the conditions a config expands to, with prompt counts")
    p.add_argument("config")
    s = sub.add_parser("show", help="print one exact prompt")
    s.add_argument("config")
    s.add_argument("--variant", type=int, default=0, help="index in the plan")
    s.add_argument("--probe", type=int, default=0)
    r = sub.add_parser("run", help="run the sweep (resumes if the output folder already has results)")
    r.add_argument("config")
    r.add_argument("--out", required=True)
    r.add_argument("--shard", default="0/1", help="i/n: run every n-th condition, starting at i")
    r.add_argument("--max-prompts", type=int)
    r.add_argument("--chunk", type=int, default=32)
    a = sub.add_parser("analyze", help="write the report and CSVs for an output folder")
    a.add_argument("out")
    args = ap.parse_args(argv)

    if args.cmd == "axes":
        print(catalog())
    elif args.cmd == "plan":
        cfg, plan, all_rows, rows, seed = _setup(args.config)
        est = estimate(plan, all_rows, rows, seed)
        for i, e in enumerate(est):
            print(f"{i:4d}  {e['prompts']:6d} prompts  ~{e['approx_input_tokens']:>9,d} input tokens  {e['label']}")
        print(f"\n{len(plan.variants)} conditions, {sum(e['prompts'] for e in est):,} prompts, "
              f"{sum(e['samples'] for e in est):,} replies; {len(plan.skipped)} combinations skipped as invalid")
        for label, why in plan.skipped[:10]:
            print(f"  skipped: {label}  ({why})")
    elif args.cmd == "show":
        cfg, plan, all_rows, rows, seed = _setup(args.config)
        v = plan.variants[args.variant]
        items = build_requests(v, rows, all_rows, seed)
        row, probe, req = items[args.probe]
        print(f"# {v.label}\n# probe {probe.probe_id}  gold={req.meta['gold']}\n")
        if req.messages is not None:
            for m in req.messages:
                print(f"[{m['role']}]\n{m['content']}\n")
            if req.prefill:
                print(f"[assistant prefill]\n{req.prefill}\n")
        else:
            print(req.text)
    elif args.cmd == "run":
        cfg, plan, *_ = _setup(args.config)
        i, n = (int(x) for x in args.shard.split("/"))
        print(json.dumps(run_plan(plan, args.out, (i, n), args.max_prompts, args.chunk)))
    elif args.cmd == "analyze":
        print(analyze(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
