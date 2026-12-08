# PGTM Checkpoint Trajectory Follow-up

- eval_root: `D:\PGTM\data\remote_eval_results`
- figure: `D:\PGTM\to_human\figures\pgtm_checkpoint_trajectory_followup.pdf` / `D:\PGTM\to_human\figures\pgtm_checkpoint_trajectory_followup.svg` / `D:\PGTM\to_human\figures\pgtm_checkpoint_trajectory_followup.png`
- figure_status: generated
- missing runs: 0

| Series | Step | Run | Mean Acc | Metric-empty/unparseable | Rate | Source |
|---|---:|---|---:|---:|---:|---|
| floor10 | 50 | `pgtm_floor10_logging_seed42_step50` | 33.15 | 2681 | 25.61% | logging seed42 |
| floor10 | 100 | `pgtm_floor10_logging_seed42_step100` | 34.23 | 2639 | 25.21% | logging seed42 |
| floor10 | 200 | `pgtm_jsd_floor10_seed42_matched600_step200` | 26.57 | 4151 | 39.65% | matched600 ckpt |
| floor10 | 400 | `pgtm_jsd_floor10_seed42_matched600_step400` | 13.63 | 7172 | 68.51% | matched600 ckpt |
| floor10 | 600 | `pgtm_jsd_floor10_seed42_matched600` | 12.80 | 7266 | 69.40% | matched600 final |
| floor10_to_jsd_decay | 200 | `pgtm_floor10_to_jsd_decay_seed42_matched600_step200` | 22.15 | 5223 | 49.89% | decay ckpt |
| floor10_to_jsd_decay | 400 | `pgtm_floor10_to_jsd_decay_seed42_matched600_step400` | 20.68 | 5603 | 53.52% | decay ckpt |
| floor10_to_jsd_decay | 600 | `pgtm_floor10_to_jsd_decay_seed42_matched600` | 20.87 | 5600 | 53.49% | decay final |

## Missing

- None.

这里的 `Metric-empty/unparseable` 沿用评测器的历史字段 `empty_samples`，表示未能得到有效分数或答案解析失败，不等同于生成文本字面为空。
