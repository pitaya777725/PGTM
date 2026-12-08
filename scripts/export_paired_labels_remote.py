#!/usr/bin/env python3
"""Export per-sample correctness labels from the remote eval harness.

Run this on the GPU server inside the math_evaluation environment. For every
requested run/benchmark it re-grades the saved *_final_results.json with the
same harness grader used to produce *_metrics.json, then writes a compact
<benchmark>_paired_labels.json next to it:

    [{"idx": <dataset index>, "score": 0|1}, ...]

The idx field is the original dataset index, so samples align across runs and
paired comparisons are valid. Existing label files are skipped, so the script
is safe to re-run as more evaluation runs finish.
"""

import argparse
import json
import os
import sys

MATH_EVAL_DIR = "/home/gwj_sdc/zyh/GFT/DFT/math_evaluation"
PROJECT_DIR = "/home/gwj_sdc/zyh/z_guided"

BENCHMARKS = [
    "gsm8k",
    "math",
    "minerva_math",
    "gaokao2023en",
    "college_math",
    "olympiadbench",
]

DEFAULT_RUNS = [
    "ablation_baseline_jsd_seed43",
    "ablation_baseline_jsd_seed44",
    "ablation_baseline_jsd_seed45",
    "ablation_pgtm_weighted_seed43",
    "ablation_pgtm_weighted_seed44",
    "ablation_pgtm_weighted_seed45",
    "baseline_fire_opd_seed43_matched200",
    "baseline_fire_opd_seed44_matched200",
    "baseline_fire_opd_seed45_matched200",
    "purified_opsd_seed43_matched200",
    "purified_opsd_seed44_matched200",
    "purified_opsd_seed45_matched200",
    "paced_seed43_matched200",
    "paced_seed44_matched200",
    "paced_seed45_matched200",
]

sys.path.insert(0, MATH_EVAL_DIR)
os.chdir(MATH_EVAL_DIR)
from evaluate import evaluate  # noqa: E402


def export_run(run_name, force=False):
    out_dir = os.path.join(PROJECT_DIR, "eval_results", run_name)
    for benchmark in BENCHMARKS:
        src = os.path.join(out_dir, benchmark + "_final_results.json")
        dst = os.path.join(out_dir, benchmark + "_paired_labels.json")
        if not os.path.exists(src):
            print("MISSING " + src, flush=True)
            continue
        if os.path.exists(dst) and not force:
            print("SKIP " + dst, flush=True)
            continue
        with open(src, encoding="utf8") as handle:
            samples = json.load(handle)
        samples, result_json = evaluate(
            samples=samples,
            data_name=benchmark,
            prompt_type="qwen-boxed",
            execute=True,
        )
        labels = [
            {"idx": int(sample["idx"]), "score": int(bool(sample["score"][0]))}
            for sample in samples
        ]
        with open(dst, "w", encoding="utf8") as handle:
            json.dump(labels, handle)
        print(
            "WROTE " + dst + " n=" + str(len(labels)) + " acc=" + str(result_json.get("acc")),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for run_name in args.runs:
        print("=== " + run_name + " ===", flush=True)
        export_run(run_name, force=args.force)


if __name__ == "__main__":
    main()
