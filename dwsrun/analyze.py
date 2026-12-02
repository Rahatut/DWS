"""Summaries from results*.jsonl: accuracy with confidence intervals, paired effects of each knob,
mistake types, failure onset, and cross-question consistency. Pure Python (no pandas)."""
from __future__ import annotations

import csv
import json
import math
import os
import random
from collections import Counter, defaultdict

from dwsrun.config import flatten
from dwsrun.runner import load_results
from dwsrun.score import CATEGORIES


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}"


def _per_probe(lines: list[dict], aggregate: str) -> dict[tuple[str, str], dict]:
    """(vid, probe_id) -> {'acc': 0..1, 'row': first line}. Several samples are combined as set by `aggregate`."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in lines:
        if not r.get("error"):
            groups[(r["vid"], r["probe_id"])].append(r)
    out = {}
    for key, rs in groups.items():
        if len(rs) == 1 or aggregate == "first":
            acc = float(rs[0]["correct"]) if aggregate == "first" else float(sum(x["correct"] for x in rs) / len(rs))
        else:
            votes = Counter(x["parsed"] for x in rs if x["parsed"] is not None)
            acc = float(bool(votes) and votes.most_common(1)[0][0] == rs[0]["gold"])
        out[key] = {"acc": acc, "row": rs[0], "n_samples": len(rs),
                    "any": float(any(x["correct"] for x in rs)), "mean": sum(x["correct"] for x in rs) / len(rs)}
    return out


def story_of(probe_id: str) -> str:
    return probe_id.split("#")[0]


def cluster_ci(by_story: dict[str, list[float]], boots: int = 1000, seed: int = 0) -> tuple[float, float, float, int]:
    """Mean over all values with a 95% bootstrap interval that resamples whole STORIES, because the probes of one
    story (prefix steps, every item) are not independent. Returns (mean, lo, hi, n values)."""
    keys = [k for k, v in by_story.items() if v]
    tot = sum(sum(by_story[k]) for k in keys)
    cnt = sum(len(by_story[k]) for k in keys)
    if not cnt:
        return (float("nan"),) * 3 + (0,)
    sums = [sum(by_story[k]) for k in keys]
    sizes = [len(by_story[k]) for k in keys]
    rng = random.Random(seed)
    ms = []
    for _ in range(boots):
        idx = [rng.randrange(len(keys)) for _ in keys]
        ms.append(sum(sums[i] for i in idx) / sum(sizes[i] for i in idx))
    ms.sort()
    return tot / cnt, ms[int(0.025 * boots)], ms[int(0.975 * boots) - 1], cnt


def paired_delta(a: dict, b: dict, boots: int = 1000, seed: int = 0) -> tuple[float, float, float, int]:
    """mean(b - a) over probes both have, with a story-level bootstrap 95% interval."""
    return pooled_delta([(a, b)], boots, seed)


def pooled_delta(pairs: list[tuple[dict, dict]], boots: int = 1000, seed: int = 0) -> tuple[float, float, float, int]:
    """One interval for several (a, b) pairs of conditions pooled together (same stories resampled as a unit)."""
    by_story: dict[str, list[float]] = defaultdict(list)
    for a, b in pairs:
        for k in sorted(set(a) & set(b)):
            by_story[story_of(k)].append(b[k] - a[k])
    return cluster_ci(by_story, boots, seed)


def analyze(out_dir: str, write: bool = True) -> str:
    results = load_results(out_dir)
    ctxs = set()
    for name in os.listdir(out_dir):
        if name.startswith("manifest") and name.endswith(".json"):
            with open(os.path.join(out_dir, name), encoding="utf-8") as f:
                ctxs.add(json.load(f).get("ctx"))
    dropped = 0
    if ctxs - {None}:
        kept = {k: r for k, r in results.items() if r.get("ctx") in ctxs}
        dropped, results = len(results) - len(kept), kept
    with open(os.path.join(out_dir, "variants.json"), encoding="utf-8") as f:
        meta = json.load(f)
    variants = {v["vid"]: v for v in meta["variants"]}
    flat = {vid: {"model": v["model"], **flatten(v["settings"])} for vid, v in variants.items()}
    lines = list(results.values())
    errors = sum(1 for r in lines if r.get("error"))
    good = [r for r in lines if not r.get("error")]
    md = [f"# Results for `{os.path.basename(os.path.abspath(out_dir))}`", "",
          f"{len(good)} scored replies, {errors} request errors, {len(variants)} planned conditions, "
          f"{len(meta.get('skipped', []))} skipped as invalid.", ""]
    if dropped:
        md += [f"**Warning:** {dropped} stored replies belong to a different dataset or seed and were left out.", ""]
    if errors:
        md += [f"**Warning:** {errors} requests failed and are NOT in any accuracy below; "
               "see the error column per condition. Rerun to fill them in.", ""]
    csv_dir = os.path.join(out_dir, "analysis")
    if write:
        os.makedirs(csv_dir, exist_ok=True)

    # ---- 1. per condition
    by_vid: dict[str, list[dict]] = defaultdict(list)
    for r in good:
        by_vid[r["vid"]].append(r)
    per = {vid: {pid: p for (_, pid), p in _per_probe(rs, flat[vid].get("decode.aggregate", "majority")).items()}
           for vid, rs in by_vid.items()}
    rows1 = []
    all_by_vid: dict[str, list[dict]] = defaultdict(list)
    for r in lines:
        all_by_vid[r["vid"]].append(r)
    for vid, probes in per.items():
        by_story: dict[str, list[float]] = defaultdict(list)
        for pid, p in probes.items():
            by_story[story_of(pid)].append(p["acc"])
        acc, lo, hi, n = cluster_ci(by_story)
        rs = by_vid[vid]
        rows1.append({"vid": vid, "label": variants[vid]["label"], "n": n, "stories": len(by_story), "acc": acc,
                      "lo": lo, "hi": hi,
                      "acc_strict": sum(1 for r in rs if r["correct"] and r["strict"]) / len(rs),
                      "strict": sum(1 for r in rs if r["strict"]) / len(rs),
                      "unparseable": sum(1 for r in rs if r["category"] == "unparseable") / len(rs),
                      "truncated": sum(1 for r in rs if r.get("truncated")) / len(rs),
                      "errors": sum(1 for r in all_by_vid[vid] if r.get("error")) / len(all_by_vid[vid])})
    rows1.sort(key=lambda r: (flat[r["vid"]]["model"], -r["acc"]))
    md += ["## Accuracy per condition", "",
           "acc counts every parsed reply; acc (clean format only) counts a reply only if it followed the requested "
           "format, so it excludes answers rescued by fallbacks. The interval resamples whole stories.", "",
           "| condition | probes | stories | acc % | 95% CI | acc, clean format only % | followed format % | unparseable % | cut off % | errors % |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows1:
        md.append(f"| {r['label']} | {r['n']} | {r['stories']} | {pct(r['acc'])} | {pct(r['lo'])}-{pct(r['hi'])} | "
                  f"{pct(r['acc_strict'])} | {pct(r['strict'])} | {pct(r['unparseable'])} | {pct(r['truncated'])} | "
                  f"{pct(r['errors'])} |")
    md.append("")

    # ---- 2. paired effect of each knob (conditions that differ in exactly one knob)
    effects: dict[tuple, list] = defaultdict(list)
    vids = list(per)
    for i, a in enumerate(vids):
        for b in vids[i + 1:]:
            diff = [k for k in flat[a] if flat[a][k] != flat[b].get(k)]
            if len(diff) == 1:
                knob = diff[0]
                lo, hi = sorted((flat[a][knob], flat[b][knob]), key=str)
                x, y = (a, b) if flat[a][knob] == lo else (b, a)
                effects[(knob, str(lo), str(hi), flat[a]["model"] if knob != "model" else "*")].append(
                    ({k: v["acc"] for k, v in per[x].items()}, {k: v["acc"] for k, v in per[y].items()}))
    rows2 = []
    for (knob, lo, hi, model), prs in sorted(effects.items()):
        mean, ci_lo, ci_hi, n = pooled_delta(prs)
        if n:
            rows2.append({"knob": knob, "from": lo, "to": hi, "model": model, "delta_pp": 100 * mean,
                          "ci_lo": 100 * ci_lo, "ci_hi": 100 * ci_hi, "pairs": len(prs)})
    if rows2:
        md += ["## Effect of each knob (accuracy change in points, same questions, one knob changed)", "",
               "| knob | from | to | model | change (pp) | interval | pairs |", "|---|---|---|---|---|---|---|"]
        for r in rows2:
            md.append(f"| {r['knob']} | {r['from']} | {r['to']} | {r['model']} | {r['delta_pp']:+.1f} | "
                      f"{r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | {r['pairs']} |")
        md += ["", "The interval is a 95% bootstrap that resamples whole stories, pooled over the condition pairs in a row."
               " Many rows are many comparisons: treat rows with few stories as hints, not findings.", ""]

    # ---- 3. benchmark view: accuracy by order cell for the baseline condition of each model
    base_flat = flatten(meta["baseline"])
    rows3 = []
    for vid, probes in per.items():
        if all(flat[vid].get(k) == v for k, v in base_flat.items() if k != "prompt.template") \
                and (flat[vid]["prompt.template"] == base_flat["prompt.template"] or not variants[vid].get("model_chat", True)):
            cells: dict[str, list[float]] = defaultdict(list)
            for p in probes.values():
                if p["row"]["k"] is None:
                    cells[p["row"]["spec_id"]].append(p["acc"])
            for sid, accs in sorted(cells.items()):
                rows3.append({"model": flat[vid]["model"], "spec_id": sid, "n": len(accs), "acc": sum(accs) / len(accs)})
    if rows3:
        md += ["## Baseline condition by benchmark cell", "", "| model | cell | n | acc % |", "|---|---|---|---|"]
        md += [f"| {r['model']} | {r['spec_id']} | {r['n']} | {pct(r['acc'])} |" for r in rows3]
        md.append("")

    # ---- 4. mistake types
    md += ["## Mistake types (share of replies)", "", "| condition | " + " | ".join(CATEGORIES[1:]) + " |",
           "|---|" + "---|" * (len(CATEGORIES) - 1)]
    for r in rows1:
        rs = by_vid[r["vid"]]
        c = Counter(x["category"] for x in rs)
        md.append(f"| {r['label']} | " + " | ".join(pct(c[k] / len(rs)) for k in CATEGORIES[1:]) + " |")
    md += ["", "initial = answered the starting place; ignored_history = answered where the item was last placed, "
           "skipping an undo/redo; stale = an earlier place the item had (lag = how many events back).", ""]

    # ---- 5. failure onset (prefix scopes)
    onset_rows = []
    for vid, probes in per.items():
        if flat[vid]["scope"] not in ("prefix_steps", "prefix_quarters"):
            continue
        by_inst: dict[str, list[tuple[int, float, int]]] = defaultdict(list)
        for p in probes.values():
            r = p["row"]
            by_inst[r["instance_id"]].append((r["k"], p["acc"], r["prefix_T"]))
        onsets, curve = [], defaultdict(list)
        for pts in by_inst.values():
            pts.sort()
            for _, acc, t in pts:
                curve[t].append(acc)
            wrong = [t for _, acc, t in pts if acc < 0.5]
            onsets.append(wrong[0] if wrong else None)
        seen = [o for o in onsets if o is not None]
        onset_rows.append({"label": variants[vid]["label"], "stories": len(onsets), "never_failed": len(onsets) - len(seen),
                           "mean_onset_T": sum(seen) / len(seen) if seen else float("nan"),
                           "curve": {t: sum(a) / len(a) for t, a in sorted(curve.items())}})
    if onset_rows:
        md += ["## Failure onset", "", "Onset = number of target-changing steps shown when the first wrong answer appears.", ""]
        for r in onset_rows:
            md += [f"- **{r['label']}**: {r['stories']} stories, {r['never_failed']} never failed, "
                   f"mean onset at T = {r['mean_onset_T']:.2f}. Accuracy by T: "
                   + ", ".join(f"{t}: {pct(a)}" for t, a in r["curve"].items())]
        md.append("")

    # ---- 6. consistency across questions about one final world (final_all)
    cons = []
    for vid, probes in per.items():
        if flat[vid]["scope"] != "final_all":
            continue
        by_inst = defaultdict(list)
        for p in probes.values():
            by_inst[p["row"]["instance_id"]].append(p["acc"])
        full = sum(1 for a in by_inst.values() if all(x >= 0.5 for x in a)) / len(by_inst)
        item_acc = sum(sum(a) / len(a) for a in by_inst.values()) / len(by_inst)
        expect = sum(item_acc ** len(a) for a in by_inst.values()) / len(by_inst)
        cons.append((variants[vid]["label"], len(by_inst), item_acc, full, expect))
    if cons:
        md += ["## Whole-world consistency", "", "| condition | stories | per-item acc % | all items right % | expected if independent % |",
               "|---|---|---|---|---|"]
        md += [f"| {l} | {n} | {pct(a)} | {pct(f)} | {pct(e)} |" for l, n, a, f, e in cons]
        md.append("")

    text = "\n".join(md)
    if write:
        with open(os.path.join(csv_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write(text)
        for name, rows in (("conditions.csv", rows1), ("knob_effects.csv", rows2), ("baseline_cells.csv", rows3)):
            if rows:
                with open(os.path.join(csv_dir, name), "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    return text
