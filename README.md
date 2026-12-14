# Freeform NLI：Gemma-3-4B 生成与独立验证

在另一台服务器上运行请先阅读 [迁移说明](MIGRATION.md)。模型路径和小样本试跑 GPU 均可通过命令行指定；依赖版本见 `requirements.txt`。

复用 `/home/ubuntu/.conda/envs/llmtrain310/bin/python` 和现有 Gemma-3-4B-IT BF16 快照。工具不微调模型，不下载权重，不创建环境。所有模型调用均在明确指定的 GPU 上执行。

## 当前数据与最终产物

`configs/datasets.json` 已按 `data/` 下四个数据集配置。一个数据集目录对应一个任务；该目录的 labeled/unlabeled 文件共同组成 premise 池。

| 数据集 | 原始 labeled 行数 | 原始 unlabeled 行数 | 去重后 premise 数 | 保留原始行数 |
|---|---:|---:|---:|---:|
| MNLI | 2,003 | 2,003 | 3,952 | 3,991 |
| RTE | 2,001 | 0 | 1,929 | 2,000 |
| SICK | 4,439 | 0 | 3,134 | 4,439 |
| SNLI | 2,033 | 2,033 | 4,015 | 4,057 |

输入原文件不修改。原始记录按 `(文件角色, 规范化 premise, 规范化 hypothesis, label语义或占位值)` 去重，保留第一条，来源与重复情况写入 `source_rows.jsonl`。原始字段和值保持不变，包括 unlabeled 中的 `label=0`、`hypothesis=premise`、`weight=0.01`。这些占位标签不参与金标统计或生成目标选择。

每个任务最终导出 **`combined.jsonl = originals.jsonl + accepted.jsonl`**：前一部分包括有标签、无标签两种原始记录；后一部分只包括通过独立验证的合成记录。`combined.jsonl` 中合成标签采用该数据集原有的编码，`accepted.jsonl` 中 `label`、`target_label`、`pred_label` 使用语义字符串。原始字段编码不变，逐行角色可从来源文件和 `source_rows.jsonl` 查回。

已配置三分类 `0=entailment, 1=neutral, 2=contradiction`，RTE `0=entailment, 1=not_entailment`。映射参考本机相邻项目的 `verifymatch/examples/labels_nli.json`、`labels_rte.json`，并核对本次上传数据的各类样例；SICK 原始数据文档也明确列出该映射。任意其他数字标签输入都必须显式提供映射。

## 使用方法

在本目录运行，下文的 `python` 均指现有环境中的解释器：

```bash
PY=/home/ubuntu/.conda/envs/llmtrain310/bin/python

# 只读检查所有数据、配额和生成提示词；不创建输出、不加载模型。
$PY -B generate_nli.py prepare --jobs configs/datasets.json --dry-run

# 固定输入、参考文件、模型文件及代码哈希；只用 CPU。
$PY -B generate_nli.py prepare --jobs configs/datasets.json --output runs/my_run

# 仅在 GPU1 空闲后执行，多个数据集依次处理，复用同一模型实例。
$PY -B generate_nli.py run --output runs/my_run --gpus 1 --parallel serial --wait-for-idle

# 中断后恢复。已落盘结果复用，剩余预算从已有尝试累计。
$PY -B generate_nli.py run --output runs/my_run --gpus 1 --parallel serial --wait-for-idle --resume

$PY -B generate_nli.py status --output runs/my_run
$PY -B generate_nli.py verify --output runs/my_run
```

原服务器等待 GPU1 的试跑流程已按迁移要求停止，尚未发起真实模型调用。上面的完整数据命令是使用示例，并未自动启动全量生成。新服务器的用卡与模型路径参见 [迁移说明](MIGRATION.md)。

单文件可直接使用：

```bash
$PY -B generate_nli.py prepare --input examples/pilot_three_way.jsonl \
  --mode three_way --target-total 100 --output runs/example
```

premise-only 输入使用 `--role unlabeled`；数值金标输入加 `--label-map mapping.json`。`--input` 后可列多个文件，分别输出；需要将 labeled/unlabeled 合为一个任务、每个任务使用不同分类方式或参考文件时，用任务清单：

```json
{
  "jobs": [{
    "id": "snli",
    "mode": "three_way",
    "inputs": [
      {"path": "../data/snli/labeled_data.json", "role": "labeled"},
      {"path": "../data/snli/unlabeled_data.json", "role": "unlabeled"}
    ],
    "label_map": {"0":"entailment","1":"neutral","2":"contradiction"},
    "reference_files": [],
    "target_total": 32000,
    "seed": 42
  }]
}
```

路径相对于清单所在目录。`input` 是单文件简写，不能与 `inputs` 同时出现。`target_total` 与显式 `per_label` 互斥；每个任务的类别模式必须明确指定。

### 总量与尝试预算

- `target_total=T` 表示 **最终合计数**，包括去重后实际保留的有标签和无标签原始记录。
- 若保留原始记录数为 `B`，合成目标为 `S=T-B`，最多 `3S` 次生成调用，验证调用另计。`T<B` 直接报错，`T=B` 无需模型调用。
- 类别目标在合成部分尽量均衡，差不超过 1；不强制原始加合成之后的整体类别均衡。
- 合成配额先在唯一 premise 之间均分，余数由 seed 固定。一个初始名额最多生成 3 次；初始名额处理完后，在同一类别内有限补齐，仍共享 `3S` 预算。补齐按轮次遍历 premise，同轮优先当前接受数较少者，避免一直在无法生成的 premise 上消耗预算。
- 未设置总量时，默认每个唯一 premise、每类目标 10 条，不转移缺额，也不超过每 premise 的固定上限。
- 预算耗尽后输出已接受数据，显式报告缺额，不无限补生成。

当前完整数据的默认配置对应 371,610 条合成目标、386,097 条最终记录和最多 1,114,830 次生成调用；准确逐数据集数字以 `prepare --dry-run` 的统计为准。正式运行前应按实际需要设置各数据集的 `target_total`。

### 多 GPU

工具支持 `--parallel files`（按任务分配 GPU）和 `--parallel premises`（按 premise 均匀分片，单个或多个数据集均可）。例如在另行获准使用这些卡后：

```bash
$PY -B generate_nli.py run --output runs/my_run --gpus 0 1 --parallel files --wait-for-idle
$PY -B generate_nli.py run --output runs/my_run --gpus 0 1 --parallel premises --wait-for-idle
```

同一任务的同一 premise 固定归一个 worker，跨类别串行处理。每卡一份模型，启动时依次加载以降低 CPU 内存峰值；生成和验证复用该实例。协调器独占 SQLite 写入，避免重复提交。运行目录同一时刻只允许一个协调器、导出器或核验器。

选定卡需连续两次无计算进程、GPU 利用率低于 5%、空闲显存至少 16,000 MiB，默认每 30 秒检查一次。不会自动改用未指定的 GPU。真实多卡推理尚未验证；CPU 测试覆盖分片与并发调度。

## 生成与验证协议

完整提示词见 `freeform_nli/prompts.py`，版本 `freeform_nli_v1`。生成只读取 premise，不暴露原始 hypothesis 或金标标签；使用固定通用示例、指定目标关系，以及最近最多 10 条已接受假设来避免重复。

默认生成：`do_sample=true, temperature=0.75, top_p=0.9, top_k=0, max_new_tokens=128`。每次请求独立记录随机种子。验证：`do_sample=false, max_new_tokens=512`，使用新的零样本对话，只输入 premise、合成 hypothesis 和当前类别定义。生成目标、示例和已接受历史不进入验证对话。模型保持 BF16、eval、参数冻结、inference_mode。

二分类的 `not_entailment` 同时涵盖未知与矛盾，不限定二者比例。验证不能把 neutral/contradiction 自动映射为二分类答案；必须解析到当前模式合法标签。

前置检查拒绝空文本、多行内容、解释前缀、纯标签、明显重复退化、复制 premise、超过 80 个英文词、长度截断、金标 hypothesis 精确重复，以及同一 premise 之前已生成过的 hypothesis。去重规范是 NFC、空白归一、casefold 后的字符串相等，不做语义或模糊去重。金标黑名单只来自本任务 labeled 文件和显式参考文件，采集发生在 premise 去重之前。

上下文上限 8,192 tokens，超限记录拒绝，不截断 premise。验证输出若异常截断直接拒绝。其余解析依次为：

1. 不区分大小写地完整匹配独立行 `Answer: <label>`，有多行时取最后一次。对应正则为 `^[ \t]*Answer:[ \t]*(not[_ ]entailment|entailment|neutral|contradiction)[ \t]*$`，启用 multiline。
2. 第一阶段未命中，先检测并屏蔽 `not entailment`/`not_entailment`，再按词边界扫描其他标签；仅接受唯一一种、且在当前任务模式中合法的标签。

只有解析标签等于目标标签才接受；不解析则拒绝，不把验证标签用作重新标注。所有拒绝结果保留。

## 产物、恢复与核验

| 文件 | 内容 |
|---|---|
| `originals.jsonl` | 去重后原始记录，字段和值保持不变 |
| `accepted.jsonl` | 验证通过的合成数据，语义字符串标签 |
| `combined.jsonl` | 最终数据：全部保留原始记录＋接受的合成记录；合成标签遵循原数据编码 |
| `rejected.jsonl` | 拒绝、错误和中断尝试，包括原始响应、请求、原因 |
| `source_rows.jsonl` | 每条原始记录、角色、premise 对应关系及保留/重复/无效状态 |
| `premises.jsonl` / `gold_hypotheses.jsonl` | 冻结的生成来源与金标黑名单 |
| `state.sqlite` | 全部生成/验证请求、原始响应、尝试、槽位和运行状态 |
| `stats.json` | 目标、最终数量、各阶段拒绝、调用数、接受率、token 量、耗时与缺额 |
| `verification.json` | 离线重放、预算、去重、导出和哈希核验收据 |

根目录还有模型/代码/输入身份清单、GPU worker 证据、`progress.json` 与 `runtime.json`。原始响应在 SQLite 中完整保存，接受样本可通过 attempt_id 查回请求和验证记录。

SIGINT/SIGTERM 请求暂停后，当前候选会完成验证并导出。若进程意外退出，已提交生成响应会直接重放前置检查；丢失验证调用时复用原候选，不重新生成。已发出但未落盘的生成调用记作 interrupted，仍消耗预算。同一候选的验证最多累计 3 次。模型运行错误会暂停，保留现场，使用 `--resume` 继续。

`verification.json.complete=true` 需要工程核验通过、执行终止且数量达标。预算耗尽但不足会显示 `execution_complete=true, target_met=false, complete=false`。同模型验证通过仅表示冻结模型一致性，不代表人工质量审查。多 GPU 或不同软硬件上的采样结果不承诺逐字一致；以持久化响应、种子及配置为复核依据。

## 测试与小样本试跑

```bash
PYTHONDONTWRITEBYTECODE=1 $PY -B -m pytest -q -p no:cacheprovider

# 从用户数据冻结一个小型来源可追溯的 SNLI/RTE 试跑集。
$PY -B scripts/build_data_pilot.py --output runs/user_pilot_inputs_v1

# 选择新输出目录、服务器模型路径和物理 GPU；实际发送 SIGINT 后恢复。
$PY -B scripts/run_pilot.py --jobs runs/user_pilot_inputs_v1/jobs.json \
  --output runs/server_pilot_v1 --model /path/to/local/gemma-snapshot --gpu 0
```

该试跑使用 SNLI 前 2 条 labeled 和前 1 条 unlabeled、RTE 前 3 条 labeled，每 premise 每类目标 2 条，共目标 30 条合成＋6 条原始记录，最多 90 次生成调用。抽样清单保存原文件、行号及源/输出哈希。真实质量和断点恢复证据以运行后的 `pilot_verification.json` 为准；等待 GPU 时不标记为完成。
