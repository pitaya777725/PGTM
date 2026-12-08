"""Read-only checks for the COLING PGTM manuscript's local evidence."""

from __future__ import annotations

import collections
import json
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/numina_hint/selfdistill_hint_prompts_train.jsonl"
EVAL = ROOT / "data/remote_eval_results"
BENCHMARKS = (
    "college_math", "gaokao2023en", "gsm8k", "math",
    "minerva_math", "olympiadbench",
)


def normalized_question(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def outcome(sample: dict, score: int) -> str:
    prediction = sample.get("pred", "")
    if isinstance(prediction, list):
        prediction = prediction[-1] if prediction else ""
    if not isinstance(prediction, str) or not prediction.strip():
        return "unparseable"
    return "correct" if score else "parsed_wrong"


def load_run(run: str, benchmark: str) -> tuple[dict, dict, float]:
    directory = EVAL / run
    stem = benchmark
    samples = json.loads((directory / f"{stem}_final_results.json").read_text(encoding="utf-8"))
    labels = json.loads((directory / f"{stem}_paired_labels.json").read_text(encoding="utf-8"))
    metric = json.loads((directory / f"{stem}_metrics.json").read_text(encoding="utf-8"))
    by_idx = {int(row["idx"]): row for row in samples}
    scores = {int(row["idx"]): int(bool(row["score"])) for row in labels}
    assert set(by_idx) == set(scores), (run, benchmark, "unaligned IDs")
    return by_idx, scores, float(metric["acc"])


def main() -> None:
    train = [json.loads(line) for line in TRAIN.open(encoding="utf-8")]
    train_questions = collections.Counter(normalized_question(row["question"]) for row in train)
    print("TRAIN", len(train), "unique_questions", len(train_questions),
          "missing_ground_truth", sum(not str(row.get("ground_truth", "")).strip() for row in train),
          "source_counts", dict(collections.Counter(row.get("source") for row in train)))

    transition = collections.Counter()
    mismatch = []
    scored_without_prediction = collections.Counter()
    by_benchmark = collections.Counter()
    benchmark_overlap = {}
    for benchmark in BENCHMARKS:
        baseline, _, _ = load_run("ablation_baseline_jsd_seed43", benchmark)
        overlap = [idx for idx, row in baseline.items()
                   if normalized_question(row["question"]) in train_questions]
        benchmark_overlap[benchmark] = len(overlap)
        for seed in (43, 44, 45):
            runs = (f"ablation_baseline_jsd_seed{seed}", f"ablation_pgtm_weighted_seed{seed}")
            first, first_scores, first_acc = load_run(runs[0], benchmark)
            second, second_scores, second_acc = load_run(runs[1], benchmark)
            assert set(first) == set(second), (seed, benchmark, "run IDs differ")
            for idx in first:
                first_outcome = outcome(first[idx], first_scores[idx])
                second_outcome = outcome(second[idx], second_scores[idx])
                transition[(first_outcome, second_outcome)] += 1
                by_benchmark[(benchmark, "dense", first_outcome)] += 1
                by_benchmark[(benchmark, "pgtm", second_outcome)] += 1
                if first_scores[idx] and first_outcome == "unparseable":
                    scored_without_prediction[(benchmark, seed, "dense")] += 1
                if second_scores[idx] and second_outcome == "unparseable":
                    scored_without_prediction[(benchmark, seed, "pgtm")] += 1
            mismatch.append((benchmark, seed, "dense", first_acc,
                             100 * sum(first_scores.values()) / len(first_scores)))
            mismatch.append((benchmark, seed, "pgtm", second_acc,
                             100 * sum(second_scores.values()) / len(second_scores)))

    print("EXACT_EVAL_OVERLAP", benchmark_overlap)
    print("PAIRED_TRANSITIONS", dict(sorted((f"{a}->{b}", n) for (a, b), n in transition.items())))
    print("SCORED_CORRECT_BUT_EMPTY_PREDICTION", dict(scored_without_prediction),
          "total", sum(scored_without_prediction.values()))
    for benchmark in BENCHMARKS:
        row = [benchmark]
        for method in ("dense", "pgtm"):
            correct = by_benchmark[(benchmark, method, "correct")]
            parsed_wrong = by_benchmark[(benchmark, method, "parsed_wrong")]
            total = sum(by_benchmark[(benchmark, method, state)] for state in
                        ("correct", "parsed_wrong", "unparseable"))
            row.extend((round(100 * (correct + parsed_wrong) / total, 2),
                        round(100 * correct / (correct + parsed_wrong), 2)))
        print("BENCHMARK_VALIDITY", *row)
    validity_component = 0.0
    conditional_component = 0.0
    for benchmark in BENCHMARKS:
        counts = {}
        for method in ("dense", "pgtm"):
            correct = by_benchmark[(benchmark, method, "correct")]
            parsed = correct + by_benchmark[(benchmark, method, "parsed_wrong")]
            total = parsed + by_benchmark[(benchmark, method, "unparseable")]
            counts[method] = (parsed / total, correct / parsed)
        dense_valid, dense_cond = counts["dense"]
        pgtm_valid, pgtm_cond = counts["pgtm"]
        validity_component += (pgtm_valid - dense_valid) * dense_cond / len(BENCHMARKS)
        conditional_component += pgtm_valid * (pgtm_cond - dense_cond) / len(BENCHMARKS)
    print("MACRO_GAIN_DECOMPOSITION_PP", round(100 * validity_component, 4),
          round(100 * conditional_component, 4),
          round(100 * (validity_component + conditional_component), 4))
    print("LARGEST_ACC_DISCREPANCIES", sorted(mismatch, key=lambda row: abs(row[3] - row[4]), reverse=True)[:10])


if __name__ == "__main__":
    main()
