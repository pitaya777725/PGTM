"""
Step 3: Split data into Easy / Learnable / Hard buckets based on Z scores.

Saves separate parquet files for:
  - SFT training (Learnable bucket, optionally with Easy at low weight)
  - GRPO training (Hard bucket)
  - Validation set (held out from each bucket)
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="/home/gwj_sdc/zyh/z_guided/data/train_all.parquet")
    parser.add_argument("--z_scores_path", type=str, default="/home/gwj_sdc/zyh/z_guided/data/z_scores.parquet")
    parser.add_argument("--output_dir", type=str, default="/home/gwj_sdc/zyh/z_guided/data")
    parser.add_argument("--p_easy", type=float, default=30, help="Percentile threshold for Easy (below this)")
    parser.add_argument("--p_hard", type=float, default=70, help="Percentile threshold for Hard (above this)")
    parser.add_argument("--val_ratio", type=float, default=0.05, help="Fraction for validation set")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df_raw = pd.read_parquet(args.data_path)
    df_z = pd.read_parquet(args.z_scores_path)

    print(f"[INFO] Raw data: {len(df_raw)} samples")
    print(f"[INFO] Z scores: {len(df_z)} samples")

    # Join Z scores to raw data
    df_z = df_z.set_index("row_idx")
    df = df_raw.copy()
    df["Z"] = df_z["Z"]
    df["Z_diff"] = df_z["Z_diff"]
    df["Z_ratio"] = df_z["Z_ratio"]

    # Drop rows without Z scores
    df = df.dropna(subset=["Z"])
    print(f"[INFO] After joining: {len(df)} samples with Z scores")

    # Compute percentile thresholds
    z_p_easy = np.percentile(df["Z"].values, args.p_easy)
    z_p_hard = np.percentile(df["Z"].values, args.p_hard)

    print(f"[INFO] Z percentiles: P{args.p_easy}={z_p_easy:.4f}, P{args.p_hard}={z_p_hard:.4f}")
    print(f"[INFO] Z statistics:")
    print(df["Z"].describe(percentiles=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95]))

    # Split into buckets
    mask_easy = df["Z"] < z_p_easy
    mask_learnable = (df["Z"] >= z_p_easy) & (df["Z"] <= z_p_hard)
    mask_hard = df["Z"] > z_p_hard

    df_easy = df[mask_easy].copy()
    df_learnable = df[mask_learnable].copy()
    df_hard = df[mask_hard].copy()

    print(f"\n[INFO] Bucket sizes:")
    print(f"  Easy:      {len(df_easy)} ({len(df_easy)/len(df)*100:.1f}%)")
    print(f"  Learnable: {len(df_learnable)} ({len(df_learnable)/len(df)*100:.1f}%)")
    print(f"  Hard:      {len(df_hard)} ({len(df_hard)/len(df)*100:.1f}%)")

    # Split validation from each bucket
    rng = np.random.default_rng(args.seed)

    def train_val_split(df_bucket, name):
        n_val = max(1, int(len(df_bucket) * args.val_ratio))
        indices = rng.permutation(len(df_bucket))
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        df_train = df_bucket.iloc[train_idx].reset_index(drop=True)
        df_val = df_bucket.iloc[val_idx].reset_index(drop=True)
        print(f"  {name}: train={len(df_train)}, val={len(df_val)}")
        return df_train, df_val

    print(f"\n[INFO] Train/val split (val_ratio={args.val_ratio}):")
    easy_train, easy_val = train_val_split(df_easy, "Easy")
    learn_train, learn_val = train_val_split(df_learnable, "Learnable")
    hard_train, hard_val = train_val_split(df_hard, "Hard")

    # Drop Z columns before saving (verl doesn't need them)
    z_cols = ["Z", "Z_diff", "Z_ratio"]

    def drop_z_and_save(df_part, path):
        df_out = df_part.drop(columns=z_cols, errors="ignore")
        df_out.to_parquet(path, index=False)
        print(f"  Saved {len(df_out)} samples to {path}")

    print(f"\n[INFO] Saving files:")

    # SFT data: learnable (main) + easy (optional supplement)
    drop_z_and_save(learn_train, out_dir / "sft_learnable_train.parquet")
    drop_z_and_save(learn_val, out_dir / "sft_learnable_val.parquet")

    # Easy data (for optional low-weight mixing)
    drop_z_and_save(easy_train, out_dir / "sft_easy_train.parquet")

    # SFT combined: learnable + easy
    sft_combined = pd.concat([learn_train, easy_train], ignore_index=True)
    sft_combined = sft_combined.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    drop_z_and_save(sft_combined, out_dir / "sft_combined_train.parquet")

    # GRPO data: hard bucket
    drop_z_and_save(hard_train, out_dir / "grpo_hard_train.parquet")
    drop_z_and_save(hard_val, out_dir / "grpo_hard_val.parquet")

    # Full validation set
    val_all = pd.concat([easy_val, learn_val, hard_val], ignore_index=True)
    drop_z_and_save(val_all, out_dir / "val_all.parquet")

    # Save bucket info
    info = {
        "p_easy": args.p_easy,
        "p_hard": args.p_hard,
        "z_threshold_easy": float(z_p_easy),
        "z_threshold_hard": float(z_p_hard),
        "n_easy": len(df_easy),
        "n_learnable": len(df_learnable),
        "n_hard": len(df_hard),
        "n_total": len(df),
    }
    import json
    with open(out_dir / "bucket_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"\n[INFO] Bucket info saved to {out_dir / 'bucket_info.json'}")
    print("[DONE]")


if __name__ == "__main__":
    main()
