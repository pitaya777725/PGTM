# 2026-09-29 论文定向修订记录

## 按用户五点要求处理

1. **裁剪对照暂不补。** 保留真实损失定义和“先加权、后按位置裁剪”的实现顺序；删除方法、结果、局限中重复讨论裁剪耦合的段落。正文仅依据现有匹配对照说明逐 token 分配的价值，没有声称已隔离裁剪作用。
2. **核对并补入已有600步结果。** 从221服务器下载 `pgtm_v2_600steps` 的六个 metrics 文件，原版PGTM seed42的宏平均为26.6167，Dense JSD为18.1333。日志及启动脚本显示512-token rollout、microbatch 1、accumulation 8、30步warmup、峰值学习率5e-6。二者为各自600步训练的终点，未画成同一条连续训练轨迹。另在附录独立列出四种子的调度变体：26.3042对23.8042，净增2.50点。未启动新训练或中间检查点评测。
3. **完成配对转移分析，无需GPU。** 本地保存输出及paired labels齐全，核对每个文件的唯一ID、两方法ID集合及题目文本一致性，覆盖31,407个seed-example配对。正文表4改为完整3×3转移矩阵。净增正确答案为(2055-417)+(686-650)=1674；六任务、三种子等权宏平均增益为4.509389+0.095882=4.605272点。原评测指标同三种子的增益为4.644444点，附录分别说明两个口径。保留四种子主结果+3.90点。
4. **PW-OPSD保留相关引用。** 用一句说明位置加权与参考敏感度加权的区别，不增加对照实验，不把PGTM描述成受PW-OPSD启发，也未增加无法证明的时间优先权主张。
5. **术语、叙述与图表。** 统一使用privileged teacher、reference-free teacher；图1的Blind teacher改为Reference-free teacher，no context改为no reference。图2改为GSM8K seed43、idx5的原始输出摘录，明确省略标记。删去对展示行为的空泛说明、重复条件正确率以及重复的长训练限定。结论围绕方法、匹配对照和配对转移证据收束。

## 评测长度回溯

- 服务器：`zyh@10.82.1.221:8864`，全程只读查询及下载已有metrics。
- 原评测代码：`/home/gwj_sdc/zyh/GFT/DFT/math_evaluation/math_eval.py`。
- 参数声明：第39行 `--max_tokens_per_call` 默认4096；第339行传给vLLM SamplingParams的max_tokens。
- 该文件mtime：2026-06-04 23:32:07 +0800，早于此次三种子的原评测日志。
- SHA256：`a8ddca72c5d3a752ac3b9e6b382d085773ea449d3c5db7cfedb1333a3f49e225`。
- 六份 `logs/eval_ablation_{baseline_jsd,pgtm_weighted}_seed{43,44,45}.log` 均记录vLLM `max_seq_len=4096`。
- 附录分别写明harness的生成参数默认值、历史日志记录的总上下文上限；未将4096误写成每条输出实际生成长度。

## 复现与文件

- 分析脚本：`scripts/diagnostics/analyze_coling_outcome_transitions.py`。
- 分析报告：`paper/supporting/coling_outcome_transitions_20260929.md`。
- 完整计数、逐seed逐任务分解和来源：`paper/supporting/coling_outcome_transitions_20260929.json`。
- 原稿备份：`paper/coling_english/revisions/20260929_evidence_revision/main_short_before.tex` 及同名PDF。
- 新图1：`paper/figures/pgtm_method_framework_v3.png`，原图保留。
- 修订源文件：`paper/coling_english/main_short.tex`；PDF仍写回`main_short.pdf`。

## 术语表

| 对象 | 固定写法 |
|---|---|
| 方法 | Privileged-Gap Token Modulation (PGTM) |
| 带参考教师 | privileged teacher |
| 无参考教师 | reference-free teacher |
| 差值 | privileged gap，g_t |
| 权重 | token weight，w_t |
| 无权重基线 | Dense JSD |
| 配对状态 | C: correct and parseable; W: parsed but wrong; U: unparseable |
| 跨任务指标 | six-task macro accuracy |

## 验证

配对计数的逐任务、逐seed及总量恒等式均通过断言。Tectonic已成功编译，正文4页、总计6页；已逐页检查图表和公式。无Overfull、未定义引用或缺字警告。常规双栏Underfull提示仍存在。
