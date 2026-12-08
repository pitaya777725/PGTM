# COLING 引用核验记录 v2

核验日期：2026-09-09

本记录区分三类信息：

- `已核验`：在论文官方 arXiv 摘要页核对了题名、首位作者、提交日期和 arXiv 编号。
- `可引用但需补 BibTeX`：元数据足够进入中文草稿，但正式投稿前仍应导出 BibTeX 并核对版本。
- `待核验`：项目中的数据版本、split 或文献来源尚未能由当前材料唯一确定。

## 方法论文

| 状态 | 引用 | 核验结果 |
|---|---|---|
| 已核验 | Zhao et al. (2026) | *Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models*, arXiv:2601.18734, v3 revised 2026-03-20. |
| 已核验 | Wang et al. (2026) | *TRACE: Distilling Where It Matters via Token-Routed Self On-Policy Alignment*, arXiv:2605.10194, submitted 2026-05-11. |
| 已核验 | Li et al. (2026) | *Filter, Then Reweight: Rethinking Optimization Granularity in On-Policy Distillation*, arXiv:2606.02684, v2 revised 2026-06-04. |
| 已核验 | Xu et al. (2026) | *PACED: Distillation and On-Policy Self-Distillation at the Frontier of Student Competence*, arXiv:2603.11178, v3 revised 2026-04-09. |
| 已核验 | Guobin Shen et al. (2026) | *Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information*, arXiv:2605.11609, submitted 2026-05-12. |
| 已核验 | Zhanming Shen et al. (2026) | *Purified OPSD: On-Policy Self-Distillation Without Losing How to Think*, arXiv:2607.02234, submitted 2026-07-02. |
| 已核验 | Liu et al. (2026) | *Self-Distilled Policy Gradient*, arXiv:2606.04036, submitted 2026-06-02. |
| 已核验 | Yang et al. (2026) | *OPRD: On-Policy Representation Distillation*, arXiv:2606.06021, v4 revised 2026-06-20. |
| 已核验 | Meng Wang et al. (2026) | *Denser != Better: Limits of On-Policy Self-Distillation for Continual Post-Training*, arXiv:2607.01763, submitted 2026-07-02. |

## 经典方法

| 状态 | 引用 | 核验结果 |
|---|---|---|
| 已核验 | Hinton et al. (2015) | *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531；arXiv 页面列出 Geoffrey Hinton、Oriol Vinyals、Jeff Dean，提交日期 2015-03-09。 |
| 待补 | Lin (1991) | Jensen-Shannon divergence 经典文献。应核对 IEEE 期刊版本的作者格式、页码和 DOI。 |

## 数据集

| 状态 | 数据集 | 备注 |
|---|---|---|
| 待补 | GSM8K | 需要在最终稿中加入数据集原始论文与实际评估版本。 |
| 待补 | MATH | 需要核对使用的是完整 MATH、MATH-500 还是项目自定义子集。 |
| 待补 | Minerva Math | 需要确认项目目录中的 benchmark 名称对应原始 Minerva 评测还是后续整理版本。 |
| 待补 | Gaokao 2023 EN | 需要确认英文翻译版本、题目数量和引用来源。 |
| 待补 | College Math | 当前名称不足以唯一确定公开数据来源和 split，不能凭名称补引用。 |
| 待补 | OlympiadBench | 需要核对实际使用的版本、语言和题目子集。 |

## 当前正文中的论断边界

1. TRACE 在其 arXiv 摘要中明确描述了 critical-span routing、GRPO remainder 和 KL annealing；正文只将其作为 hard/routed selective OPD 的相邻工作。
2. FiRe-OPD 在其 arXiv 摘要中明确描述了 trajectory filtering 与 retained-trajectory soft reweighting；正文不把它写成与 PGTM 完全相同的方法。
3. AntiSD 的 arXiv 摘要明确描述了 PMI 分析、signed reversal 和 entropy-triggered gate；正文将其用于解释 signed/unsigned 设计差异。
4. Purified OPSD 的 arXiv 摘要明确描述了 reference-only teacher 与 reference-induced component 分解；正文据此将其作为 PGTM 最重要的相邻工作之一。
5. “Denser != Better” 的摘要明确讨论了 dense self-distillation 的 drift、forgetting 与 formatting artifacts；正文只将其用于支持稳定性问题的背景，不声称其结论等同于 PGTM 的实验。
