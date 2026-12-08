# Evaluation Metrics

This directory contains paper-ready aggregate evaluation metrics copied from
`data/remote_eval_results`.

- `*_metrics.json`: aggregate accuracy, sample counts, empty counts, and
  benchmark-specific breakdowns where available.
- `olympiadbench_results_rank_0.json`: the only additional non-metrics result
  file retained because it is small and may be useful for checking one result.

The large per-sample `*_final_results.json` files are intentionally excluded
from this lightweight writing package. They remain in the original project
under `data/remote_eval_results` if a later audit needs them.
