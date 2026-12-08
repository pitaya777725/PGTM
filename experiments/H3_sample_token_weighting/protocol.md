# H3 Protocol: Sample-Token Weighting

Status: running  
Type: training ablation  
Priority: P1  
Created: 2026-07-06
Updated: 2026-07-28

## Hypothesis

Sample difficulty is still useful, but discrete curriculum stages are harmful. Continuous pass-rate frontier weighting combined with PGTM token weighting should keep data distribution broad while prioritizing learnable examples.

## Proposed Loss

```text
p = pass@k
w_sample = (p + eps)^alpha * (1 - p + eps)^beta
w_token = PGTM gap weight
loss = w_sample * sum_t w_token_t * JSD_t
```

Initial values:

- `eps = 0.05`
- `alpha = 0.5`
- `beta = 0.5`

## Minimal Experiment

Add sample weights to the batch loss without changing the sampler. Run 200-step ablation against uniform PGTM and baseline JSD.

## Implementation

Implemented on 2026-07-28:

- `train_opsd.py`
  - collator now carries per-sample `pass_rates`;
  - `--pgtm_sample_weighting paced` enables PACED sample weighting;
  - `--pgtm_sample_alpha`, `--pgtm_sample_beta`, `--pgtm_sample_eps` control the formula;
  - `--pgtm_sample_missing error` is used for experiments to guarantee the difficulty table is actually joined;
  - defaults keep old PGTM behavior unchanged.
- `ecsd/pgtm_v2.py`
  - added optional `sample_weights`;
  - sample weights multiply only the PGTM weighted token loss branch, not the plain JSD branch in `combined`.
- `ecsd/test_pgtm.py`
  - smoke test covers PGTM v2 args and verifies all-zero sample weights zero the PGTM branch.

Local and remote smoke tests passed:

```text
python ecsd/test_pgtm.py
python -m py_compile train_opsd.py ecsd/pgtm_v2.py ecsd/test_pgtm.py
```

## First Run

Queued on 221 server at 2026-07-28 11:00 CST:

```text
screen: pgtm_paced_200_queue
script: scripts/launch_pgtm_paced_200_queue_gpu2.sh
queue log: logs/pgtm_paced_200_queue.log
waits for: pgtm_weighted_multiseed_eval_queue
GPU: 2, only after memory <= 1000 MiB
smoke run: smoke_pgtm_paced_seed42, max_steps=2
main run: ablation_pgtm_paced_seed42, max_steps=200
difficulty: data/numina_hint/selfdistill_nohint_difficulty_train.parquet
args: --pgtm_v2 --pgtm_loss_type pgtm --pgtm_sample_weighting paced --pgtm_sample_alpha 0.5 --pgtm_sample_beta 0.5 --pgtm_sample_eps 0.05 --pgtm_sample_missing error
```

## Decision Rule

Promote only if it improves validation/artifact diagnostics without reducing data diversity or increasing empty responses.
