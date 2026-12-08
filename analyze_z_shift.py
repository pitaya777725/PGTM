"""
Compare Z-score distributions between two scorer models (e.g. base vs round-1 GRPO).

Outputs:
  - Summary statistics (mean / median / quantiles / bucket counts) for both
  - 3x3 bucket transition matrix (base bucket -> round1 bucket)
  - Per-dataset Z statistics (e.g. gsm8k vs MATH)
  - Optional CSV of per-sample Z_before / Z_after / bucket_before / bucket_after

Buckets are computed with the **same percentile thresholds** on each distribution
(default P30 / P70) so that row sums of the transition matrix are each ~30/40/30%
by construction. The interesting signal is the off-diagonal movement.

Usage (defaults pointed at this project):
    python analyze_z_shift.py \
        --z_before data/z_scores.parquet \
        --z_after  data/round2/z_scores_r2.parquet \
        --data     data/train_all.parquet \
        --out_csv  data/round2/z_shift.csv

You can override --p_easy / --p_hard to use different percentile cutoffs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BUCKETS = ("Easy", "Learnable", "Hard")


def bucketize(z: np.ndarray, p_easy: float, p_hard: float):
    """Return (bucket_labels, thr_easy, thr_hard)."""
    thr_easy = float(np.percentile(z, p_easy))
    thr_hard = float(np.percentile(z, p_hard))
    labels = np.where(
        z < thr_easy,
        "Easy",
        np.where(z > thr_hard, "Hard", "Learnable"),
    )
    return labels, thr_easy, thr_hard


def describe(z: np.ndarray) -> dict:
    return {
        "count": int(len(z)),
        "mean": float(np.mean(z)),
        "std": float(np.std(z)),
        "min": float(np.min(z)),
        "p10": float(np.percentile(z, 10)),
        "p30": float(np.percentile(z, 30)),
        "p50": float(np.percentile(z, 50)),
        "p70": float(np.percentile(z, 70)),
        "p90": float(np.percentile(z, 90)),
        "max": float(np.max(z)),
    }


def fmt_stats(d: dict) -> str:
    keys = ["count", "mean", "std", "min", "p10", "p30", "p50", "p70", "p90", "max"]
    parts = []
    for k in keys:
        v = d[k]
        if k == "count":
            parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}={v:,.2f}")
    return "  ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--z_before", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/z_scores.parquet")
    parser.add_argument("--z_after", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/round2/z_scores_r2.parquet")
    parser.add_argument("--data", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/train_all.parquet")
    parser.add_argument("--p_easy", type=float, default=30)
    parser.add_argument("--p_hard", type=float, default=70)
    parser.add_argument("--out_csv", type=str, default=None,
                        help="Optional per-sample CSV of Z_before/Z_after/bucket transitions.")
    args = parser.parse_args()

    df_before = pd.read_parquet(args.z_before).set_index("row_idx")
    df_after = pd.read_parquet(args.z_after).set_index("row_idx")
    df_data = pd.read_parquet(args.data)

    # Align on row_idx. Only keep rows scored in both.
    common = df_before.index.intersection(df_after.index)
    print(f"[INFO] Rows scored by both: {len(common)} / before={len(df_before)} / after={len(df_after)}")
    zb = df_before.loc[common, "Z"].to_numpy()
    za = df_after.loc[common, "Z"].to_numpy()

    # Attach data_source if available
    if "data_source" in df_data.columns and len(df_data) >= int(common.max()) + 1:
        ds = df_data.loc[common.values, "data_source"].to_numpy()
    else:
        ds = np.array(["<unknown>"] * len(common))

    print("\n=== Z distribution (before, Round-1 scorer = base) ===")
    print(fmt_stats(describe(zb)))
    print("\n=== Z distribution (after,  Round-2 scorer = round-1 ckpt) ===")
    print(fmt_stats(describe(za)))

    # Bucketize with same percentiles on each
    bb, eb, hb = bucketize(zb, args.p_easy, args.p_hard)
    ba, ea, ha = bucketize(za, args.p_easy, args.p_hard)
    print(f"\n[Thresholds] before: P{args.p_easy}={eb:.2f}, P{args.p_hard}={hb:.2f}")
    print(f"[Thresholds] after : P{args.p_easy}={ea:.2f}, P{args.p_hard}={ha:.2f}")

    # Bucket counts
    def counts(labels):
        return {b: int(np.sum(labels == b)) for b in BUCKETS}
    cb, ca = counts(bb), counts(ba)
    print(f"\n[Bucket counts] before: {cb}")
    print(f"[Bucket counts] after : {ca}")

    # 3x3 transition matrix (rows = before bucket, cols = after bucket)
    mat = np.zeros((3, 3), dtype=int)
    idx = {b: i for i, b in enumerate(BUCKETS)}
    for x, y in zip(bb, ba):
        mat[idx[x], idx[y]] += 1

    print("\n=== Bucket transition matrix (rows=before, cols=after) ===")
    header = "            " + "  ".join(f"{b:>11}" for b in BUCKETS) + "   row_total"
    print(header)
    for i, b in enumerate(BUCKETS):
        row = mat[i]
        row_total = row.sum()
        cells = "  ".join(
            f"{row[j]:>5} ({row[j] / max(row_total, 1) * 100:>4.1f}%)"
            for j in range(3)
        )
        print(f"  {b:<10}  {cells}   {row_total:>6}")
    col_total = mat.sum(axis=0)
    print("  " + "col_total ".ljust(12) + "  ".join(f"{c:>11}" for c in col_total))

    # Movement summary
    stayed = np.trace(mat)
    moved_down = mat[idx["Hard"], idx["Learnable"]] + mat[idx["Hard"], idx["Easy"]] + \
                 mat[idx["Learnable"], idx["Easy"]]
    moved_up = mat[idx["Easy"], idx["Learnable"]] + mat[idx["Easy"], idx["Hard"]] + \
               mat[idx["Learnable"], idx["Hard"]]
    total = mat.sum()
    print(f"\n[Movement] stayed={stayed} ({stayed / total * 100:.1f}%)  "
          f"got_easier={moved_down} ({moved_down / total * 100:.1f}%)  "
          f"got_harder={moved_up} ({moved_up / total * 100:.1f}%)")

    # Per-dataset stats
    print("\n=== Z mean per data_source ===")
    print(f"  {'data_source':<25} {'n':>6}  {'Z_before_mean':>14}  {'Z_after_mean':>14}  "
          f"{'ratio_after/before':>18}")
    for source in pd.unique(ds):
        mask = ds == source
        zb_s = zb[mask]
        za_s = za[mask]
        mb, ma = np.mean(zb_s), np.mean(za_s)
        ratio = ma / mb if mb > 0 else float("nan")
        print(f"  {str(source):<25} {mask.sum():>6}  {mb:>14,.2f}  {ma:>14,.2f}  {ratio:>18.3f}")

    # Optional per-sample CSV
    if args.out_csv:
        out = pd.DataFrame({
            "row_idx": common.values,
            "data_source": ds,
            "Z_before": zb,
            "Z_after": za,
            "bucket_before": bb,
            "bucket_after": ba,
        })
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out_csv, index=False)
        print(f"\n[INFO] Per-sample CSV saved to {args.out_csv} ({len(out)} rows)")


if __name__ == "__main__":
    main()
