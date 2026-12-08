# PGTM 本地文件备份

备份日期：2026-12-08（Asia/Shanghai）。来源：`D:\PGTM`。
目标仓库：<https://github.com/pitaya777725/PGTM>。

代码、配置、论文源文件、论文 PDF/Word、图片、实验汇总和模型配置文件直接保存在仓库原有目录中。原有 Git 提交历史一并保留。

`data/`、`archive/`、`tmp/` 和被忽略的日志以 gzip 对象保存在 `backup/objects/`。同内容文件只保存一份，原路径、大小、SHA-256 和修改时间记录在 `manifest.json`。这部分包括逐样本评测结果、诊断数据、中间数据、旧版本代码与文稿，以及本地临时产物。压缩文件名是内容哈希，恢复时会还原原文件名和目录。

## 下载、核验和恢复

需要 Git 和 Python 3.8 或以上版本，无需安装额外 Python 包。

```bash
git clone https://github.com/pitaya777725/PGTM.git
cd PGTM
python scripts/restore_local_backup.py --verify
python scripts/restore_local_backup.py --output .
```

第一条 Python 命令解压校验每一个独立对象，并核对直接保存的文件。第二条命令恢复压缩保存的原始文件；为避免覆盖已有工作，只要目标文件已存在就会停止。也可以用 `--output ../PGTM-restored-data` 恢复到一个新的目录。直接保存在 Git 中的文件由 `git clone` 取得。

`summary.json` 记录文件数和体积。`manifest.json` 中的 `files` 是完整的已备份文件清单，`excluded` 是逐文件的未备份清单，`junctions` 记录原来的 Windows 目录联接。目录联接本身未打包，不影响联接目标目录中的文件备份。需要兼容旧路径时，可在 Windows 的仓库目录中创建：

```powershell
New-Item -ItemType Junction -Path eval_results -Target data/eval_results
New-Item -ItemType Junction -Path intermediate -Target data/intermediate
```

## 未备份内容

- 模型权重（`.safetensors`、`.onnx` 等），约 7.4 GiB；模型配置和 tokenizer 已保留。
- Hugging Face 下载缓存及未完成的下载，约 0.8 GiB。
- `tools/tectonic/` 中可重新下载的第三方程序和压缩包。
- Python 字节码缓存，以及生成此次备份的临时辅助脚本。
- Git 的本机配置、认证信息和缓存；仓库提交历史通过 Git 上传。

具体文件和精确大小以 `manifest.json` 的 `excluded` 为准。此备份不包含远程训练服务器上的文件，也不包含原本未下载到本地的模型或数据。

重新下载本地模型时可使用原模型仓库：

- <https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct>
- <https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct>

删除本地目录前，应确认 GitHub 上已存在本次备份提交，并在新克隆的目录运行上面的核验命令。被排除的文件将无法从此 Git 仓库恢复。
