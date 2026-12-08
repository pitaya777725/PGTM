# PGTM 投稿前实验跟踪

| Run ID | 里程碑 | 目的 | 系统/变体 | Seeds | 优先级 | 状态 | 通过标准 |
|---|---|---|---|---|---|---|---|
| R001 | M0 | 验证归一化单位 | physical batch 8 + accumulation 1 | 43,44,45 | MUST | RUNNING | 每次 optimizer update 的 `batch_mean` 覆盖完整有效 batch |
| R002 | M1 | 实现/日志 smoke | PGTM effective-update batch_mean | 43,44,45 | MUST | RUNNING | loss、weight、grad、clip 日志完备 |
| R003 | M2 | 排除总尺度 | existing Dense/raw vs. batch_mean | 43,44,45 | MUST | RUNNING | normalized PGTM 对同 seed Dense/raw 的结果齐全 |
| R004 | M3 | 验证 token 位置价值 | original vs within-completion permuted PGTM | 43,44,45 | MUST | TODO | original 和 permuted 同权重分布、同 budget |
| R005 | M4 | 排除 clipping confound | clip(w·d) vs w·clip(d) | 43 | MUST | TODO | clip activation 与结果可比 |
| R006 | M5 | 泛化或长程决策 | 选定最终变体 | 由决策决定 | CONDITIONAL | TODO | 不使用事后挑选的单一 best cell |
