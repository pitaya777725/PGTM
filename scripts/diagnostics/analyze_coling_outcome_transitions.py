"""Reproduce strict paired outcome accounting from saved outputs; no inference.

Each seed and benchmark has equal weight in macro percentage-point accounting.
Counts pool seed-example pairs. Source metrics are kept separate from strict
post-hoc labels. All IDs and questions must match before any pairing is used.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data/remote_eval_results"
OUT = ROOT / "paper/supporting"
BENCHMARKS = ("gsm8k", "math", "minerva_math", "gaokao2023en", "college_math", "olympiadbench")
STATES = ("correct", "parsed_wrong", "unparseable")
SEEDS = (43, 44, 45)


def load(run, benchmark):
    folder = EVAL / run
    raw_path = folder / f"{benchmark}_final_results.json"
    label_path = folder / f"{benchmark}_paired_labels.json"
    records = json.loads(raw_path.read_text(encoding="utf-8"))
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    samples = {int(r["idx"]): r for r in records}
    scores = {int(r["idx"]): int(bool(r["score"])) for r in labels}
    assert len(samples) == len(records) == len(scores) == len(labels)
    assert samples.keys() == scores.keys()
    metric = json.loads((folder / f"{benchmark}_metrics.json").read_text(encoding="utf-8"))
    provenance = {"outputs": str(raw_path.relative_to(ROOT)), "labels": str(label_path.relative_to(ROOT)),
                  "labels_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest()}
    return samples, scores, metric, provenance


def state(sample, score):
    pred = sample.get("pred", "")
    if isinstance(pred, list):
        pred = pred[-1] if pred else ""
    if not isinstance(pred, str) or not pred.strip():
        return "unparseable"
    return "correct" if score else "parsed_wrong"


def main():
    pooled = Counter()
    macro = Counter()
    rows, sources, original_deltas = [], [], []
    case = None
    for seed in SEEDS:
        for benchmark in BENCHMARKS:
            dense, ds, dm, dp = load(f"ablation_baseline_jsd_seed{seed}", benchmark)
            pgtm, ps, pm, pp = load(f"ablation_pgtm_weighted_seed{seed}", benchmark)
            assert dense.keys() == pgtm.keys()
            counts = Counter()
            for idx in dense:
                assert dense[idx]["question"] == pgtm[idx]["question"], (seed, benchmark, idx)
                counts[state(dense[idx], ds[idx]), state(pgtm[idx], ps[idx])] += 1
                if seed == 43 and benchmark == "gsm8k" and "glass" in dense[idx]["question"].lower() and "16" in dense[idx]["question"]:
                    case = {"seed": seed, "benchmark": benchmark, "idx": idx,
                            "dense": dense[idx], "pgtm": pgtm[idx],
                            "dense_state": state(dense[idx], ds[idx]), "pgtm_state": state(pgtm[idx], ps[idx])}
            n = len(dense)
            assert sum(counts.values()) == n
            pooled.update(counts)
            dense_correct = sum(v for (a, b), v in counts.items() if a == "correct")
            pgtm_correct = sum(v for (a, b), v in counts.items() if b == "correct")
            net_extraction = counts["unparseable", "correct"] - counts["correct", "unparseable"]
            net_parsed = counts["parsed_wrong", "correct"] - counts["correct", "parsed_wrong"]
            assert pgtm_correct - dense_correct == net_extraction + net_parsed
            for key, val in counts.items():
                macro[key] += 100 * val / n / len(SEEDS) / len(BENCHMARKS)
            rows.append({"seed": seed, "benchmark": benchmark, "n": n,
                         "matrix": [[counts[a, b] for b in STATES] for a in STATES],
                         "strict_delta_pp": 100 * (pgtm_correct - dense_correct) / n,
                         "extraction_transition_net_pp": 100 * net_extraction / n,
                         "parsed_correctness_transition_net_pp": 100 * net_parsed / n,
                         "original_metric_delta_pp": pm["acc"] - dm["acc"]})
            sources.extend((dp, pp))
            original_deltas.append(pm["acc"] - dm["acc"])
    extraction = macro["unparseable", "correct"] - macro["correct", "unparseable"]
    parsed = macro["parsed_wrong", "correct"] - macro["correct", "parsed_wrong"]
    strict_delta = mean(r["strict_delta_pp"] for r in rows)
    assert abs(extraction + parsed - strict_delta) < 1e-10
    assert sum(pooled.values()) == 31407
    longer = []
    for seed in (42, 43, 44, 45):
        vals = {}
        for method, pattern in (("dense", "baseline_jsd_seed{}_matched600"),
                                ("scheduled", "pgtm_floor10_to_jsd_decay_seed{}_matched600")):
            metrics = [json.loads((EVAL / pattern.format(seed) / f"{b}_metrics.json").read_text(encoding="utf-8")) for b in BENCHMARKS]
            vals[method] = mean(m["acc"] for m in metrics)
        longer.append({"seed": seed, **vals, "delta_pp": vals["scheduled"] - vals["dense"]})
    original600_metrics = [json.loads((EVAL / "pgtm_v2_600steps" / f"{b}_metrics.json").read_text(encoding="utf-8")) for b in BENCHMARKS]
    original600 = {"seed": 42, "run": "pgtm_v2_600steps", "updates": 600, "rollout_cap": 512,
                   "macro_accuracy": mean(m["acc"] for m in original600_metrics),
                   "dense_macro_accuracy": longer[0]["dense"]}
    net_correct = sum(v for (a, b), v in pooled.items() if b == "correct") - sum(v for (a, b), v in pooled.items() if a == "correct")
    payload = {"states": STATES, "seeds": SEEDS, "n_pairs": sum(pooled.values()),
               "pooled_matrix": [[pooled[a, b] for b in STATES] for a in STATES],
               "macro_transition_percentages": [[macro[a, b] for b in STATES] for a in STATES],
               "strict_macro_delta_pp": strict_delta, "original_macro_delta_pp": mean(original_deltas),
               "extraction_transition_net_pp": extraction, "parsed_correctness_transition_net_pp": parsed,
               "per_seed_benchmark": rows, "original600": original600, "scheduled600": longer, "sources": sources}
    OUT.mkdir(exist_ok=True)
    (OUT / "coling_outcome_transitions_20260929.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = ["# Paired outcome accounting", "", "Recomputed from saved outputs and paired labels. No new training or generation.", "",
             "Rows: Dense JSD; columns: PGTM. C = correct and parseable; W = parsed but wrong; U = unparseable.", "",
             "| Dense / PGTM | C | W | U |", "|---|---:|---:|---:|"]
    for a, label in zip(STATES, ("C", "W", "U")):
        lines.append("| " + label + " | " + " | ".join(str(pooled[a, b]) for b in STATES) + " |")
    lines += ["", f"Pairs: {sum(pooled.values()):,}; net correct: {pooled['unparseable','correct'] - pooled['correct','unparseable']} + {pooled['parsed_wrong','correct'] - pooled['correct','parsed_wrong']} = {net_correct}.",
              f"Strict task-macro gain: {strict_delta:.6f} pp = {extraction:.6f} pp from U/C transitions + {parsed:.6f} pp from W/C transitions.",
              f"Original task-macro gain on the same three seeds: {mean(original_deltas):.6f} pp. Strict labels are a separate audit convention.", "",
              "## Per-seed, per-benchmark accounting", "", "| Seed | Task | n | Strict gain | U/C net | W/C net | Original gain |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['seed']} | {r['benchmark']} | {r['n']} | {r['strict_delta_pp']:.4f} | {r['extraction_transition_net_pp']:.4f} | {r['parsed_correctness_transition_net_pp']:.4f} | {r['original_metric_delta_pp']:.4f} |")
    lines += ["", "## Existing original PGTM at 600 updates", "",
              f"Seed 42, 512-token rollout cap: PGTM {original600['macro_accuracy']:.4f}, Dense JSD {original600['dense_macro_accuracy']:.4f}. These are separate 600-update training runs.",
              "", "## Existing scheduled 600-update comparison", "", "| Seed | Dense | Scheduled variant | Delta |", "|---|---:|---:|---:|"]
    for r in longer:
        lines.append(f"| {r['seed']} | {r['dense']:.4f} | {r['scheduled']:.4f} | {r['delta_pp']:.4f} |")
    lines += [f"| Mean | {mean(r['dense'] for r in longer):.4f} | {mean(r['scheduled'] for r in longer):.4f} | {mean(r['delta_pp'] for r in longer):.4f} |", ""]
    (OUT / "coling_outcome_transitions_20260929.md").write_text("\n".join(lines), encoding="utf-8")
    if case:
        (ROOT / "tmp/pdfs/review_main_short_20260929/paired_glasses_source.json").write_text(json.dumps(case, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in ("sources", "per_seed_benchmark")}, indent=2))
    if case:
        print("CASE", case["idx"], case["dense_state"], case["pgtm_state"])


if __name__ == "__main__":
    main()
