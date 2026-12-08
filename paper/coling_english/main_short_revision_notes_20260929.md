# 短稿写作修改说明

本轮直接修改 `main_short.tex` 并重新生成 `main_short.pdf`。修改前的 TeX 和 PDF 保存在 `revisions/20260929_before_style_edit/`。实验代码、长稿、原有插图资产和双语 Word 文件未修改；双语 Word 尚未同步本轮英文改动。

**叙事与措辞**

- 标题改为 “Reference-Sensitive Token Weighting for On-Policy Self-Distillation”。实验范围在摘要、设置及结果中说明。
- 保留 PGTM 缩写，全称统一为 “Privileged-Gap Token Modulation”；主方法统一称 PGTM。
- 引言三段分别负责：定义研究设置及预算问题；区分 full-vocabulary JSD 与 sampled-token sensitivity 并提出假设；介绍方法与主要证据。
- 删除重复的 narrower、rather than、raw 等自我限定，减少抽象名词和实验文件存储细节。
- 结果按主结果、token 权重控制、答案可提取性排列；长程负结果仍在正文可见。
- 表面文本诊断移至附录，并恢复 answer marker、code block、Repeat-8、WS tokens 的定义。

**技术表述**

- 区分无固定上界的 gap 与有界 weight。
- 明确 uniform 匹配平均权重系数；加权发生在 clipping 前，可能恢复原先被截平的 token 梯度。
- 分开 batch-8 的 uniform 对比与 batch-1 的 shuffled 对比，避免将两者写成 3.90-point 增益的加法分解。
- 明确条件准确率来自各方法不同的可解析子集；不再推断“每个答案更准确”或收益完全来自格式。
- 删除生成过程的漂移时序推断，只报告可提取性、长度与重复率的伴随变化。
- 长程结果同时改变训练步数和 rollout cap，改为报告该设置下优势未保持，不再断言需要某种 schedule/objective。
- 方法图使用内嵌 LaTeX 矢量图，完整展示 Weight → Clip → Average；不再使用 “no context” 标签。

**主张与证据核对**

| 主张 | 证据 | 处理 |
|---|---|---|
| 200 updates 时优于 Dense JSD | 四 seed 主结果 | 保留 3.90 percentage points、全部 seed 分数。 |
| 六任务均有提升 | 三 seed 分任务表 | 移至主结果附近，保留所有均值和标准差。 |
| 优于 uniform/shuffled | 分别匹配的两种 microbatch 设置 | 保留数值，仅作块内比较。 |
| 更多输出含可提取答案 | 严格三 seed 标签和配对计数 | 保留 55.76%、65.48% 及转移计数。 |
| 条件正确率相似 | 各方法可解析子集上的 task-macro 指标 | 明确子集不同，不作完整因果归因。 |
| 长程优势未保持 | seed 42、1,030 updates、1024-token cap | 正文保留 Dense 34.07、PGTM 30.15；附录保留 scheduled 28.48。 |

原主表中的四 seed 答案提取失败计数移到附录，与严格三 seed 统计区分。摘要改用起止比例呈现可解析率变化；uniform 结果也直接报告端点，原先的派生差值仍可由对应值理解。所有原表实验测量值均保留在正文或附录，没有新增实验或重跑训练。

**编译与版面核对**

- 内置编辑器已请求打开同一 TeX；内置编译器返回环境错误 `Unable to find standard directories for platform`。
- 使用项目已有 `tools/tectonic/tectonic.exe` 和缓存资源成功编译，无需安装 LaTeX。
- 生成 PDF 共 5 页；Conclusion、Limitations 和 References 均从第 4 页开始，附录在第 5 页。这是版面检查结果，未据此宣称满足尚未核验的 COLING 2027 官方规定。
- 无未定义引用/文献、无 `??`、无 overfull box；14 种 PDF 字体均嵌入。
- 已渲染检查所有页面，修正了图框高度和表格位置。
- 日志保留非阻断警告：underfull 排版提示、XeTeX 忽略 inputenc，以及缓存 lineno 编码/Fontconfig 环境提示。PDF 已成功生成并检查。
- 编译日志：`compile_short_style.log`。

**自检**

贡献表述已具体化；段落顺序已调整；术语和指标平均方式已统一；原始实验数据已保留。未知评估生成上限、未知上游数据 revision、近重复污染未查、长程缺少同 cap 对比仍是证据边界，本轮保留披露，没有用润色替代实验补充。
