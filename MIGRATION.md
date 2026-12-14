# 在另一台服务器继续运行

仓库包括全部代码、6 个原始数据文件、任务清单、测试、报告，以及原服务器停止后的运行记录。模型权重和整个虚拟环境位于原项目之外，没有打包进仓库；其版本和哈希保存在 `environment/`。

原服务器的等待流程已正常停止，停止前没有发起生成或验证调用。历史目录 `runs/user_pilot_v1/` 保留供核对，不会在克隆后自动启动。

## 1. 下载和复用环境

```bash
git clone https://github.com/VinylLee/Freeform-NLI.git
cd Freeform-NLI

# 指向新服务器已有的 Python 3.10 环境，无需新建环境。
PY=/path/to/existing/env/bin/python
$PY --version
```

源环境使用 Python 3.10.20、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、Transformers 4.52.4。完整观测版本表在 `environment/observed-packages.txt`，它用于审计；本项目的安装依赖是 `requirements.txt`。

已有兼容依赖时可直接使用。需要安装时，针对 CUDA 12.4 的官方 PyTorch wheel 命令为：

```bash
$PY -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
$PY -m pip install -r requirements-dev.txt
```

PyTorch 命令来源：[官方历史版本安装说明](https://docs.pytorch.org/get-started/previous-versions/)。如果服务器需要其他 CUDA wheel，按该说明选择对应源。当前代码使用 Linux/POSIX 的文件锁和 NVIDIA `nvidia-smi`；真实推理还需要支持 BF16 的 GPU。

## 2. 准备相同的 Gemma 模型

使用本地完整 Hugging Face 模型快照，不能只提供 LoRA adapter 或 GGUF 文件。

- 模型：`google/gemma-3-4b-it`
- 原快照 revision：`093f9f388b31de276ce2de164bdc2081324b9767`
- 两个权重分片合计约 8.6 GB。
- 源模型各文件 SHA-256：`environment/source_model_identity.json`。

优先复用新服务器上已有的同一模型。也可在 Hugging Face 账号已获得模型访问权限的环境中下载固定 revision：

```bash
$PY - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download(
    repo_id="google/gemma-3-4b-it",
    revision="093f9f388b31de276ce2de164bdc2081324b9767",
))
PY
```

将打印出来的本地快照目录用于后续 `--model`：

```bash
MODEL_DIR=/absolute/path/to/gemma-3-4b-it/snapshot
```

工具本身只进行离线本地加载。`--model` 覆盖原服务器的默认缓存路径；不用修改代码中的路径。`--gpu`/`--gpus` 使用新服务器的物理 GPU 编号。

## 3. 先做 CPU 检查和小样本试跑

```bash
$PY -B generate_nli.py prepare --jobs configs/datasets.json --dry-run
PYTHONDONTWRITEBYTECODE=1 $PY -B -m pytest -q -p no:cacheprovider

# 选择全新目录，避免覆盖仓库中保存的历史记录。
$PY -B scripts/build_data_pilot.py --output runs/server_pilot_inputs_v1
$PY -B scripts/run_pilot.py \
  --jobs runs/server_pilot_inputs_v1/jobs.json \
  --output runs/server_pilot_v1 \
  --model "$MODEL_DIR" --gpu 0
```

该脚本仅等待指定 GPU，执行小样本生成和验证，并实际发送 SIGINT 后恢复。SNLI 有 2 条有标签原始记录＋1 条模拟无标签原始记录，RTE 有 3 条有标签原始记录；每 premise 每类目标 2 条，共目标 30 条合成＋6 条原始记录，最多 90 次生成调用。没有空闲 GPU 时会保持等待。

检查 `runs/server_pilot_v1/verification.json` 的工程核验、目标达成情况，并检查 `pilot_verification.json` 的中断恢复结果。真实 GPU/多 GPU 验证不能用 CPU 测试结果替代。

## 4. 正式数据生成

编辑或另存 `configs/datasets.json`。目前的默认配额是每个去重 premise、每类 10 条，合计 371,610 条合成目标；按需要改成各数据集的 `target_total`，同时移除该任务的 `per_label` 字段。

`target_total` 的含义为：去重后保留的 labeled 原始记录＋unlabeled 原始记录＋通过验证的合成记录。无标签原始记录的占位字段保持原值。合成目标为最终目标减去保留原始记录数，生成预算是合成目标的 3 倍，验证调用另计。

```bash
$PY -B generate_nli.py prepare --jobs configs/datasets.json \
  --model "$MODEL_DIR" --output runs/server_full_v1

$PY -B generate_nli.py run --output runs/server_full_v1 \
  --gpus 0 --parallel serial --wait-for-idle

$PY -B generate_nli.py status --output runs/server_full_v1
$PY -B generate_nli.py verify --output runs/server_full_v1
```

同一服务器上中断后，使用同一输出目录并加 `--resume`。多卡可用 `--gpus 0 1 --parallel files`，或用 `--parallel premises` 分片单个/多个任务。

## 历史文件与上传范围

原运行清单记录了原服务器的绝对输入路径、模型路径和当时的代码哈希。新服务器应从仓库中的相对路径任务清单重新 `prepare`，使用新输出目录；不要直接对历史 `runs/user_pilot_v1/` 执行 `--resume`。

本次会强制纳入 `.gitignore` 原本排除的现有稳定 `runs/` 文件。今后新生成的运行目录依然默认被忽略。SQLite 在正常停止后检查完整性并完成 WAL checkpoint；临时 `-wal`、`-shm` 和缓存文件不作为迁移数据上传。上传文件清单和哈希见 `reports/upload_manifest.json`。
