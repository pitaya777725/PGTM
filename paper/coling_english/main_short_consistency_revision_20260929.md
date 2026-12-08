# 文稿一致性修订与实现核对（2026-09-29）

本轮按用户确认的七项意见修改 main_short.tex 和 references.bib，重新生成 main_short.pdf。没有修改训练、评估代码、实验配置、原始输出或表格数据，没有运行训练、推理或重新判分。只用既有输出及标签重新汇总核对数字。

## 评估长度：原始代码与六份历史日志

只读访问实验服务器 zyh@10.82.1.221:8864。

- 启动脚本：本地 scripts/eval_model.sh，未覆盖 max_tokens_per_call。
- 远端 /home/gwj_sdc/zyh/GFT/DFT/math_evaluation/math_eval.py：第 39 行默认 max_tokens_per_call=4096；SamplingParams 接收该值。没有设置 truncate_prompt_tokens。
- 远端 /home/gwj_sdc/zyh/z_guided/logs/eval_ablation_{baseline_jsd,pgtm_weighted}_seed{43,44,45}.log：六份日志均记录 V1 LLM engine v0.8.5.post1、max_seq_len=4096。
- 对应环境 /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/lib/python3.10/site-packages/vllm/_version.py 确认为 0.8.5.post1。
- vllm/v1/core/sched/utils.py:5–9：当 request.num_tokens >= max_model_len 或 request.num_output_tokens >= request.max_tokens 时，状态设为 FINISHED_LENGTH_CAPPED。
- 因而，对于 L 个模型 token 的提示词，最多生成 4096-L 个新 token；EOS、停止 token/string 可提前结束。正文引用附录，附录明确生成上限与总上下文约束。

## 重评分与严格标签：代码链和数值

- 原评估 math_eval.py 在提取预测后保存 *_final_results.json，再调用 evaluate() 写 *_metrics.json。
- 原评估 evaluate.py 使用保存的 sample['pred']，重新解析 ground truth，调用 math_equal_process。报告准确率按百分数保留一位小数。
- scripts/export_paired_labels_remote.py 调用同一 evaluate() 对保存的预测重评分，输出 idx/score 到 *_paired_labels.json；不生成回答，也不重新提取预测答案。
- scripts/diagnostics/analyze_coling_outcome_transitions.py 的 state() 先检查保存的 pred（列表取最后一项；空白字符串也视为空）：空则 U；非空再按重评分 score 分 C/W。通过例题 ID 和 question 文本对齐。
- scripts/diagnostics/audit_coling_manuscript.py 已只读运行，确认表 4 的全部 31,407 对计数与原稿一致；另直接汇总保存结果、原始指标和 paired labels，得到下表。

| 口径：六任务与三个种子等权 | Dense | PGTM | PGTM−Dense（百分点） |
|---|---:|---:|---:|
| 原始保存的任务指标 | 23.9944444444 | 28.6388888889 | 4.6444444444 |
| 保存预测的重评分 | 23.9988880588 | 28.6041596123 | 4.6052715536 |
| 严格 C/W/U 标签 | 23.8623512622 | 28.4676228158 | 4.6052715536 |

每个方法、每个种子都是相同五条“空预测、正重评分”：MATH idx 349/4685，Gaokao idx 83/167/192；保存的 gt 也为空。严格标签将这些记录归为 U，等量降低两方法准确率，不改变配对增益。4.64 与 4.61 的差别发生在原始保存指标和重评分汇总之间，不能归因于这五条记录的 U 重分类。没有将重评分差异进一步无依据地归因于某种运行时原因。

## 其余修订

1. 摘要、引言、结论明确：配对分析的收益解释限于 seeds 43–45 的严格标签增益；四种子主结果仍为 +3.90。
2. Related Work 分开说明 PW-OPSD 的位置权重与 IW-OPD 的累计前缀师生差异权重。
3. Method 按 ecsd/pgtm_v2.py 的 clamp(max=token_clip) 实现，说明权重是裁剪前系数，阈值之上的项梯度为零，不能推断 gap 越大实际监督越强。
4. §5.3 首次说明 saved-prediction regrading 与严格标签规则，附录解释原始指标、重评分、严格标签三种口径。
5. scripts/launch_pgtm_batchmean_effective8_multiseed_200.sh 使用 batch_mean、microbatch=8、accumulation=1；ecsd/pgtm_v2.py:131–157 的 batch_mean 分母跨整个 microbatch 的有效 token 计算，并以 1e-6 为下限。附录按此明确归一化范围及顺序。
6. references.bib 将 Huangjie Yuan 更正为 Hangjie Yuan，并修正 MATH 的 Datasets and Benchmarks 论文集名称及卷号。

## 文件与验证

- 原稿、原 PDF、原 references.bib 备份在 revisions/20260929_consistency_revision/。
- 使用项目已有 tools/tectonic/tectonic.exe 构建，日志为 compile_short_consistency_revision.log；该论文依赖外部图片、acl.sty 和 BibTeX，按已有多文件工程编译。
- 用正则逐一比较修订前后六个 tabular 块，全部完全一致。
- 修改新增的审计说明已压缩重复措辞，以控制篇幅；图表及相关数值保留。
- 最终编译成功，正文仍为 4 页，总计 6 页；已逐页检查渲染。无 Overfull、未定义引用或缺字警告，常规 Underfull 提示仍存在。
