# Effective-update batch-mean scale control

This experiment tests whether PGTM's short-horizon gain is explained by the
raw weighted loss having a smaller aggregate scale. The control uses
`per_device_train_batch_size=8` and `gradient_accumulation_steps=1`, so
`--pgtm_weight_norm batch_mean` is computed over the complete optimizer update.
The same 200-step protocol and seeds 43/44/45 are used for the raw PGTM and
Dense JSD controls.

## Existing batch-mean runs

The batch-mean PGTM runs completed for seeds 43/44/45. Their three-seed mean is
23.88 macro accuracy and 4,353 empty/unparseable outputs per seed-level
aggregate. The six benchmark metric files are stored under `seed43/`,
`seed44/`, and `seed45/`.

## Matched controls

The Dense JSD and raw PGTM queues were launched remotely on 2026-09-19:

- GPU 0: `matched_eff8_dense`, Dense JSD, seeds 43/44/45.
- GPU 1: `matched_eff8_raw`, raw PGTM, seeds 43/44/45.

Each completed evaluation must contain six `*_metrics.json` files before the
queue advances to the next seed.

## Matched-control results

All three variants use the same seeds, 200-step budget, physical batch size,
and optimizer-update protocol:

| Variant | Mean macro accuracy | Mean empty/unparseable | Mean empty rate |
|---|---:|---:|---:|
| Dense JSD | 26.20 | 3985.7 | 38.07% |
| Raw PGTM | 28.79 | 3260.0 | 31.14% |
| Batch-mean PGTM | 23.88 | 4353.0 | 41.58% |

The strict batch-mean control is therefore negative relative to raw PGTM
(-4.91 points), while raw PGTM remains above Dense JSD (+2.59 points) under
the same effective-batch protocol. This rejects the narrow claim that PGTM's
gain is explained solely by a smaller aggregate loss scale. It does not show
that update-level normalization is harmless: in this implementation it changes
the optimization behavior substantially and should be reported as a negative
mechanism control rather than as another competitive variant.
