# PI0.5 · UR10e 青菜入篮与黄块入槽

本仓库基于 OpenPI `215abfb2`，在 `devel/pi05-finetune` 主线上为 UR10e 增加双相机数据适配、π₀.₅ 动作专家微调、PyTorch VLM LoRA 和实时动作分块（RTC）。[上游 OpenPI 原文](#openpi)保留在下方，其中的 PyTorch 功能限制描述的是上游版本。

## 从任务选入口

| 任务 | 训练预设 | 数据与实验 | 仿真与回放 |
| --- | --- | --- | --- |
| 青菜入篮 | [vegetable](src/openpi/training/configs/ur10e/vegetable/) | [训练流程和分阶段实验](experiments/ur10e_vegetable/README.md) · [数据导出](examples/ur10e_vegetable/README.md) | [篮筐场景](examples/ur10e_basket/README.md) · [部署](examples/ur10e_basket/start_tmux.sh) |
| 黄块入槽 | [yellow_block](src/openpi/training/configs/ur10e/yellow_block/) | [训练流程和历史实验](experiments/ur10e_yellow_block/README.md) · [52/12/12 数据导出](examples/ur10e_yellow_block/prepare_rtc.py) | [插槽场景与工位回放](examples/ur10e_slot/README.md) · [部署](examples/ur10e_slot/start_tmux.sh) |

两类预设共用 [RTC 与 LoRA 构造函数](src/openpi/training/configs/ur10e/common.py)和[双相机输入变换](src/openpi/policies/ur10e_vegetable_policy.py)。[配置注册表](src/openpi/training/config.py)保留 `TrainConfig`、`get_config(name)` 和 `cli()`，供[归一化](scripts/compute_norm_stats.py)、[训练](scripts/train_pytorch.py)和[策略服务](scripts/serve_policy.py)按同一名称查询。[采集与遥操作](examples/ur10e_capture/README.md)还依赖外部驱动，离线训练无需连接机械臂。

## 仓库结构

| 位置 | 从这里开始 |
| --- | --- |
| [experiments](experiments/) | [共用入口](experiments/ur10e.py)按任务查询配置，`stats` 和 `train` 调用原有训练工具。早期青菜 [LoRA / Full](experiments/ur10e_vegetable/train.py) 保留独立训练流程 |
| [examples](examples/) | 两项任务共用[图像处理](src/openpi/shared/ur10e_cameras.py)、[LeRobot 写入器](src/openpi/training/ur10e_export.py)和 [tmux 会话管理](examples/ur10e_common/tmux.sh)。回合筛选和划分由各任务负责 |
| [scripts](scripts/) | 共用命令行入口，包含 [JAX 训练](scripts/train.py)、[PyTorch 训练](scripts/train_pytorch.py)、归一化、服务和 [Docker](scripts/docker/) |
| [src/openpi](src/openpi/) | [模型](src/openpi/models/)、[PyTorch 实现](src/openpi/models_pytorch/)、[数据与训练](src/openpi/training/)、[策略](src/openpi/policies/)、[服务端](src/openpi/serving/)和[公共工具](src/openpi/shared/) |
| [packages/openpi-client](packages/openpi-client/) | 独立客户端与运行时，配合[远程推理说明](docs/remote_inference.md)使用 |
| [docs](docs/) | [归一化](docs/norm_stats.md)、[容器](docs/docker.md)和[移动存储环境](docs/portable-zh.md)的补充说明 |
| [third_party](.gitmodules) | ALOHA 和 LIBERO 的 Git 子模块 |

上游示例包括 [ALOHA 仿真](examples/aloha_sim/README.md)和[真机](examples/aloha_real/README.md)、[DROID 推理](examples/droid/README.md)和[训练](examples/droid/README_train.md)、[LIBERO](examples/libero/README.md)、[UR5](examples/ur5/README.md)与[最小客户端](examples/simple_client/README.md)。

打包篮筐仿真时同时保留相邻的 `ur10e_slot/` 目录。两场景共享这里的机械臂模型、[夹爪及其许可](examples/ur10e_slot/robotiq_2f85/)和[指尖网格](examples/ur10e_slot/gripper_tips/)。

## 安装与检查

在当前检出的仓库根目录使用 Python 3.11 和 uv。为本仓库新建独立的 `.venv`，使用复制模式，避免 Transformers 补丁影响共享缓存。锁文件固定了带 `lerobot.common` 的 LeRobot 提交 `0cf86487`。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=copy uv sync --python 3.11 --locked
source .venv/bin/activate
python -c 'import transformers; assert transformers.__version__ == "4.53.2"'
cp -R src/openpi/models_pytorch/transformers_replace/. .venv/lib/python3.11/site-packages/transformers/
python -m experiments.ur10e_vegetable list
python -m experiments.ur10e_yellow_block list
python -m pytest -q src/openpi/training/ur10e_config_test.py scripts/ur10e_*_test.py
python scripts/train_pytorch.py pi05_ur10e_vegetable_v3_finetune_from_cbr --help
python scripts/train_pytorch.py pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base --help
```

`list` 每行显示完整预设名、训练数据集和默认步数，无需模型或硬件。新增预设时修改 [configs/ur10e](src/openpi/training/configs/ur10e/) 中对应的构造函数，并更新[回归用例](src/openpi/training/ur10e_config_test.py)。

## 统一推理与权重检查

青菜和黄块都使用 [scripts/serve_policy.py](scripts/serve_policy.py)。将 `CKPT` 指向某一步或 `best` 的完整目录。只换同格式权重时，改这一处路径即可。先离线检查，不启动服务或连接机器人。

```bash
CKPT=/path/to/checkpoints/config/experiment/best
python scripts/serve_policy.py --rtc --check-only policy:checkpoint --policy.dir "$CKPT"
```

输出依次列出训练名、RTC 模式、LoRA rank（0 表示稠密权重）、动作块长度和数据集。确认任务、训练版本及归一化来源后，再启动 WebSocket 模型服务。该命令本身不启动机械臂或相机。

```bash
python scripts/serve_policy.py --rtc --port 8765 policy:checkpoint --policy.dir "$CKPT"
```

| 输入 | 如何匹配 |
| --- | --- |
| `metadata.pt` | 读取保存的训练配置。缺少该文件时，在 `--policy.dir "$CKPT"` 后追加 `--policy.config 原训练名`。配置冲突或元数据无法安全读取时停止 |
| `model.safetensors` | 按注册配置构建无权重的模型结构，核对参数名、形状、浮点类型与 LoRA。仅含适配器的文件无法直接替代完整检查点 |
| `assets/<数据集>/train/norm_stats.json` | 校验权重自带的 7 维状态和动作统计。数值与结构校验无法证明文件确实来自该次训练 |
| `--rtc` | 未做前缀训练的青菜 Stage 1 和黄块单槽动作专家使用 V1，其余主线 UR10e 预设使用 V2。可在 `policy:checkpoint` 前加 `--rtc-version v1` 显式选引导模式。省略 `--rtc` 则关闭 RTC |

可在 `policy:checkpoint` 前加 `--ur10e-task vegetable` 或 `--ur10e-task yellow_block` 限定任务。两个 tmux 启动器复用此检查，切换时重新读取新目录，检查失败保留原模型窗格。它们会调用外部设备服务，仅查看参数时用 `--help`。旧式 `policy:checkpoint --policy.config NAME --policy.dir DIR` 命令继续可用。

上述自动匹配限于主线登记的 13 个本地 UR10e PyTorch 预设。旧三阶段的 10 步导出走[原评估入口](examples/ur10e_basket/README.md#测试微调权重)，V4、V5、RECAP 和 full76 等使用[对应历史版本](#按版本复现实验)。文件头检查不读取完整张量内容，也不验证实际推理效果。

## 从 π₀.₅ 基座启动训练

下面两个示例都需要可用的训练设备、已转换的[稠密 PyTorch 权重](#converting-jax-models-to-pytorch)和任务数据。将示例路径换成实际目录。`PI05_BASE` 下应有 `model.safetensors`。首次构造数据变换还需要可访问或已缓存的 PaliGemma 分词器。

- 青菜 V3 使用 `vegetable_v21_h10/{train,val,test}`，[历史划分](experiments/ur10e_vegetable/README.md#v3-finetune-from-cbr)为 109 / 24 / 24 条轨迹。当前训练从逐帧数据取 50 步动作，旧三阶段 `lora_qv`、`full` 的 10 步采样流程见[历史实验](experiments/ur10e_vegetable/README.md#旧三阶段-lora--full)。
- 黄块 RTC 使用 `ur10e_yellow_block_slot_20261210_rtc_52_12_12/{train,val,test}`，[归档划分](https://github.com/ZJY-Joey/PI0.5/blob/b6f4c984c833a2bfceaed46f36d6fc259e005404/examples/ur10e_capture/README.md#黄块第一槽-π05-微调-v2)为 52 / 12 / 12 条轨迹。

每个划分都是独立的 LeRobot 数据集。训练从 `meta/tasks.jsonl` 按 `task_index` 读取指令，请核对导出后的任务文本。两个示例都需要 `val/meta/episodes.jsonl` 和 `val/meta/full_windows.json` 供[离线验证](src/openpi/training/ur10e_rtc_validation.py)读取。

```bash
export HF_LEROBOT_HOME=/path/to/lerobot
export PI05_BASE=/path/to/pi05_base_torch
cfg=pi05_ur10e_vegetable_v3_finetune_from_cbr
# 训练黄块时改用下一行
# cfg=pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base

python scripts/compute_norm_stats.py --config-name "$cfg"
python scripts/train_pytorch.py "$cfg" --exp-name run-01 \
  --pytorch-weight-path "$PI05_BASE" --no-wandb-enabled
```

两个示例都用全部训练帧计算 q01/q99，统计量写入 `assets/<配置名>/<数据集>/train/norm_stats.json`。每 500 步和训练结束时验证，按最低 `val_loss_rtc` 选出 `best/`。用新的实验名区分运行，续训时保留原始权重路径和实验名，加 `--resume` 从 `checkpoints/<配置名>/<实验名>/` 的数字步数目录恢复。

## 主线预设速查

下表省略统一前缀 `pi05_ur10e_` 和数据集后缀 `/train`。全局 batch 默认 32，动作块长 50。启用训练时 RTC 的预设最大延迟为 15 步，零延迟概率为 0.2，损失使用 7 个动作维度。VLM LoRA 和动作专家联合训练，默认 rank 16、α 32、dropout 0.05。权重目录由 `--pytorch-weight-path` 显式指定。

| 配置名后半段 | 数据集 | 默认步数 | 训练时 RTC | 验证间隔 |
| --- | --- | ---: | --- | ---: |
| `vegetable_stage1_action_expert` | `vegetable_stage1_50` | 2,000（上限 4,000） | 关 | — |
| `vegetable_all157_action_expert_rtc` | `vegetable_all157_h50` | 20,000 | 开 | — |
| `vegetable_v3_finetune_from_cbr` | `vegetable_v21_h10` | 6,000 | 开 | 500 |
| `vegetable_v3_vlm_lora` | `vegetable_v21_h10` | 2,000 | 开 | 500 |
| `vegetable_v3_vlm_lora_from_base` | `vegetable_v21_h10` | 4,000 | 开 | 500 |
| `yellow_block_slot1_action_expert` | `ur10e_yellow_block_slot_20261210` | 6,000 | 关 | — |
| `yellow_block_slot1_vlm_lora` | `ur10e_yellow_block_slot_20261210_all` | 2,000 | 开 | — |
| `yellow_block_slot1_vlm_lora_from_base` | `ur10e_yellow_block_slot_20261210` | 4,000 | 开 | 500 |
| `yellow_block_slot1_rtc_52_12_12_action_expert` | `ur10e_yellow_block_slot_20261210_rtc_52_12_12` | 4,000 | 开 | 500 |
| `yellow_block_slot1_rtc_52_12_12_vlm_lora` | `ur10e_yellow_block_slot_20261210_rtc_52_12_12` | 2,000 | 开 | 500 |
| `yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base` | `ur10e_yellow_block_slot_20261210_rtc_52_12_12` | 4,000 | 开 | 500 |
| `yellow_v3_sim` | `yellow_v3_sim` | 11,000 | 开 | 500 |
| `yellow_v3_mix` | `yellow_v3_mix` | 11,000 | 开 | 500 |

复现两阶段训练时，`*_vlm_lora` 接续动作专家的稠密权重，`*_vlm_lora_from_base` 直接从基座训练。单槽 `yellow_block_slot1_vlm_lora_from_base` 保留历史字段 `pytorch_save_best_on_validation=False`。当前主线训练脚本只根据验证间隔和指标改善决定是否更新 `best/`，没有读取这个字段。

## 按版本复现实验

下面的计数对应固定提交。三个分支按名称去重共有 22 个 UR10e 预设。

| 分支 | 快照 | UR10e 预设 | 适用范围 |
| --- | --- | ---: | --- |
| `devel/pi05-finetune` | `5c97bff` | 13 | 主线青菜 5 个、黄块 8 个 |
| `devel/recap` | `b6f4c98` | 22 | [真机 RECAP](https://github.com/ZJY-Joey/PI0.5/blob/b6f4c984c833a2bfceaed46f36d6fc259e005404/examples/ur10e_recap/REAL.md)与[黄块混训](https://github.com/ZJY-Joey/PI0.5/blob/b6f4c984c833a2bfceaed46f36d6fc259e005404/src/openpi/training/yellow_v3.py)归档 |
| `devel/sim_HGDAgger_recap` | `90483e8` | 21 | [仿真 DAgger 与 RECAP 失败实验归档](https://github.com/ZJY-Joey/PI0.5/blob/90483e8ddc63c2bc9a6603beb5cac4938cf5a1c3/experiments/yellow_v5/README.md) |

- **V3 Mix 同名，采样和损失不同。** 主线 `pi05_ur10e_yellow_v3_mix` 走[通用加载器](src/openpi/training/data_loader.py)，打乱样本后对损失取均值。两个实验分支走 `yellow_v3.make_loader` 和 `weighted_rtc`，全局 batch 32 中有 8 个真机窗口，真机域损失权重为 25%。主线没有这项配额。
- **V2 的名称无法区分数据版本。** 本地 RECAP 快照 `f2a71b1` 比表中的真机分支多 3 个 `rtc_full76` 兼容预设。另存的 V2 训练记录中，`full76` 和 `full200` 都使用 `pi05_ur10e_yellow_block_slot1_rtc_full76_vlm_lora_from_base`。前者为 76 条轨迹、5,000 步，后者新增 124 条，共 200 条、6,000 步。复现时按各自的 `config.json`、`inputs.json`、训练脚本和补丁核对。
- 保存提交号、未提交补丁、父权重、完整启动参数、数据划分、归一化文件哈希、采样规则和训练步数。复查 V5 时还要核对训练入口要求的父权重类型，即使注册字段相同，启动检查也可能不同。

---

# openpi

openpi holds open-source models and packages for robotics, published by the [Physical Intelligence team](https://www.physicalintelligence.company/).

Currently, this repo contains three types of models:
- the [π₀ model](https://www.physicalintelligence.company/blog/pi0), a flow-based vision-language-action model (VLA).
- the [π₀-FAST model](https://www.physicalintelligence.company/research/fast), an autoregressive VLA, based on the FAST action tokenizer.
- the [π₀.₅ model](https://www.physicalintelligence.company/blog/pi05), an upgraded version of π₀ with better open-world generalization trained with [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation). Note that, in this repository, we currently only support the flow matching head for both $\pi_{0.5}$ training and inference.

For all models, we provide _base model_ checkpoints, pre-trained on 10k+ hours of robot data, and examples for using them out of the box or fine-tuning them to your own datasets.

This is an experiment: $\pi_0$ was developed for our own robots, which differ from the widely used platforms such as [ALOHA](https://tonyzhaozh.github.io/aloha/) and [DROID](https://droid-dataset.github.io/), and though we are optimistic that researchers and practitioners will be able to run creative new experiments adapting $\pi_0$ to their own platforms, we do not expect every such attempt to be successful. All this is to say: $\pi_0$ may or may not work for you, but you are welcome to try it and see!

## Updates

- [Sept 2025] We released PyTorch support in openpi.
- [Sept 2025] We released pi05, an upgraded version of pi0 with better open-world generalization.
- [Sept 2025]: We have added an [improved idle filter](examples/droid/README_train.md#data-filtering) for DROID training.
- [Jun 2025]: We have added [instructions](examples/droid/README_train.md) for using `openpi` to train VLAs on the full [DROID dataset](https://droid-dataset.github.io/). This is an approximate open-source implementation of the training pipeline used to train pi0-FAST-DROID. 


## Requirements

To run the models in this repository, you will need an NVIDIA GPU with at least the following specifications. These estimations assume a single GPU, but you can also use multiple GPUs with model parallelism to reduce per-GPU memory requirements by configuring `fsdp_devices` in the training config. Please also note that the current training script does not yet support multi-node training.

| Mode               | Memory Required | Example GPU        |
| ------------------ | --------------- | ------------------ |
| Inference          | > 8 GB          | RTX 4090           |
| Fine-Tuning (LoRA) | > 22.5 GB       | RTX 4090           |
| Fine-Tuning (Full) | > 70 GB         | A100 (80GB) / H100 |

The repo has been tested with Ubuntu 22.04, we do not currently support other operating systems.

## Installation

When cloning this repo, make sure to update submodules:

```bash
git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git

# Or if you already cloned the repo:
git submodule update --init --recursive
```

We use [uv](https://docs.astral.sh/uv/) to manage Python dependencies. See the [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/) to set it up. Once uv is installed, run the following to set up the environment:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

NOTE: `GIT_LFS_SKIP_SMUDGE=1` is needed to pull LeRobot as a dependency.

**Docker**: As an alternative to uv installation, we provide instructions for installing openpi using Docker. If you encounter issues with your system setup, consider using Docker to simplify installation. See [Docker Setup](docs/docker.md) for more details.




## Model Checkpoints

### Base Models
We provide multiple base VLA model checkpoints. These checkpoints have been pre-trained on 10k+ hours of robot data, and can be used for fine-tuning.

| Model        | Use Case    | Description                                                                                                 | Checkpoint Path                                |
| ------------ | ----------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| $\pi_0$      | Fine-Tuning | Base [π₀ model](https://www.physicalintelligence.company/blog/pi0) for fine-tuning                | `gs://openpi-assets/checkpoints/pi0_base`      |
| $\pi_0$-FAST | Fine-Tuning | Base autoregressive [π₀-FAST model](https://www.physicalintelligence.company/research/fast) for fine-tuning | `gs://openpi-assets/checkpoints/pi0_fast_base` |
| $\pi_{0.5}$    | Fine-Tuning | Base [π₀.₅ model](https://www.physicalintelligence.company/blog/pi05) for fine-tuning    | `gs://openpi-assets/checkpoints/pi05_base`      |

### Fine-Tuned Models
We also provide "expert" checkpoints for various robot platforms and tasks. These models are fine-tuned from the base models above and intended to run directly on the target robot. These may or may not work on your particular robot. Since these checkpoints were fine-tuned on relatively small datasets collected with more widely available robots, such as ALOHA and the DROID Franka setup, they might not generalize to your particular setup, though we found some of these, especially the DROID checkpoint, to generalize quite broadly in practice.

| Model                    | Use Case    | Description                                                                                                                                                                                              | Checkpoint Path                                       |
| ------------------------ | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| $\pi_0$-FAST-DROID       | Inference   | $\pi_0$-FAST model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/): can perform a wide range of simple table-top manipulation tasks 0-shot in new scenes on the DROID robot platform | `gs://openpi-assets/checkpoints/pi0_fast_droid`       |
| $\pi_0$-DROID            | Fine-Tuning | $\pi_0$ model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/): faster inference than $\pi_0$-FAST-DROID, but may not follow language commands as well                                | `gs://openpi-assets/checkpoints/pi0_droid`            |
| $\pi_0$-ALOHA-towel      | Inference   | $\pi_0$ model fine-tuned on internal [ALOHA](https://tonyzhaozh.github.io/aloha/) data: can fold diverse towels 0-shot on ALOHA robot platforms                                                          | `gs://openpi-assets/checkpoints/pi0_aloha_towel`      |
| $\pi_0$-ALOHA-tupperware | Inference   | $\pi_0$ model fine-tuned on internal [ALOHA](https://tonyzhaozh.github.io/aloha/) data: can unpack food from a tupperware container                                                                                                             | `gs://openpi-assets/checkpoints/pi0_aloha_tupperware` |
| $\pi_0$-ALOHA-pen-uncap  | Inference   | $\pi_0$ model fine-tuned on public [ALOHA](https://dit-policy.github.io/) data: can uncap a pen                                                                                                          | `gs://openpi-assets/checkpoints/pi0_aloha_pen_uncap`  |
| $\pi_{0.5}$-LIBERO      | Inference   | $\pi_{0.5}$ model fine-tuned for the [LIBERO](https://libero-project.github.io/datasets) benchmark: gets state-of-the-art performance (see [LIBERO README](examples/libero/README.md)) | `gs://openpi-assets/checkpoints/pi05_libero`      |
| $\pi_{0.5}$-DROID      | Inference / Fine-Tuning | $\pi_{0.5}$ model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/) with [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation): fast inference and good language-following | `gs://openpi-assets/checkpoints/pi05_droid`      |


By default, checkpoints are automatically downloaded from `gs://openpi-assets` and are cached in `~/.cache/openpi` when needed. You can overwrite the download path by setting the `OPENPI_DATA_HOME` environment variable.




## Running Inference for a Pre-Trained Model

Our pre-trained model checkpoints can be run with a few lines of code (here our $\pi_0$-FAST-DROID model):
```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")

# Create a trained policy.
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference on a dummy example.
example = {
    "observation/exterior_image_1_left": ...,
    "observation/wrist_image_left": ...,
    ...
    "prompt": "pick up the fork"
}
action_chunk = policy.infer(example)["actions"]
```
You can also test this out in the [example notebook](examples/inference.ipynb).

We provide detailed step-by-step examples for running inference of our pre-trained checkpoints on [DROID](examples/droid/README.md) and [ALOHA](examples/aloha_real/README.md) robots.

**Remote Inference**: We provide [examples and code](docs/remote_inference.md) for running inference of our models **remotely**: the model can run on a different server and stream actions to the robot via a websocket connection. This makes it easy to use more powerful GPUs off-robot and keep robot and policy environments separate.

**Test inference without a robot**: We provide a [script](examples/simple_client/README.md) for testing inference without a robot. This script will generate a random observation and run inference with the model. See [here](examples/simple_client/README.md) for more details.





## Fine-Tuning Base Models on Your Own Data

We will fine-tune the $\pi_{0.5}$ model on the [LIBERO dataset](https://libero-project.github.io/datasets) as a running example for how to fine-tune a base model on your own data. We will explain three steps:
1. Convert your data to a LeRobot dataset (which we use for training)
2. Defining training configs and running training
3. Spinning up a policy server and running inference

### 1. Convert your data to a LeRobot dataset

We provide a minimal example script for converting LIBERO data to a LeRobot dataset in [`examples/libero/convert_libero_data_to_lerobot.py`](examples/libero/convert_libero_data_to_lerobot.py). You can easily modify it to convert your own data! You can download the raw LIBERO dataset from [here](https://huggingface.co/datasets/openvla/modified_libero_rlds), and run the script with:

```bash
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/libero/data
```

**Note:** If you just want to fine-tune on LIBERO, you can skip this step, because our LIBERO fine-tuning configs point to a pre-converted LIBERO dataset. This step is merely an example that you can adapt to your own data.

### 2. Defining training configs and running training

To fine-tune a base model on your own data, you need to define configs for data processing and training. We provide example configs with detailed comments for LIBERO below, which you can modify for your own dataset:

- [`LiberoInputs` and `LiberoOutputs`](src/openpi/policies/libero_policy.py): Defines the data mapping from the LIBERO environment to the model and vice versa. Will be used for both, training and inference.
- [`LeRobotLiberoDataConfig`](src/openpi/training/config.py): Defines how to process raw LIBERO data from LeRobot dataset for training.
- [`TrainConfig`](src/openpi/training/config.py): Defines fine-tuning hyperparameters, data config, and weight loader.

We provide example fine-tuning configs for [π₀](src/openpi/training/config.py), [π₀-FAST](src/openpi/training/config.py), and [π₀.₅](src/openpi/training/config.py) on LIBERO data.

Before we can run training, we need to compute the normalization statistics for the training data. Run the script below with the name of your training config:

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

Now we can kick off training with the following command (the `--overwrite` flag is used to overwrite existing checkpoints if you rerun fine-tuning with the same config):

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite
```

The command will log training progress to the console and save checkpoints to the `checkpoints` directory. You can also monitor training progress on the Weights & Biases dashboard. For maximally using the GPU memory, set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` before running training -- this enables JAX to use up to 90% of the GPU memory (vs. the default of 75%).

**Note:** We provide functionality for *reloading* normalization statistics for state / action normalization from pre-training. This can be beneficial if you are fine-tuning to a new task on a robot that was part of our pre-training mixture. For more details on how to reload normalization statistics, see the [norm_stats.md](docs/norm_stats.md) file.

### 3. Spinning up a policy server and running inference

Once training is complete, we can run inference by spinning up a policy server and then querying it from a LIBERO evaluation script. Launching a model server is easy (we use the checkpoint for iteration 20,000 for this example, modify as needed):

```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero/my_experiment/20000
```

This will spin up a server that listens on port 8000 and waits for observations to be sent to it. We can then run an evaluation script (or robot runtime) that queries the server.

For running the LIBERO eval in particular, we provide (and recommend using) a Dockerized workflow that handles both the policy server and the evaluation script together. See the [LIBERO README](examples/libero/README.md) for more details.

If you want to embed a policy server call in your own robot runtime, we have a minimal example of how to do so in the [remote inference docs](docs/remote_inference.md).



### More Examples

We provide more examples for how to fine-tune and run inference with our models on the ALOHA platform in the following READMEs:
- [ALOHA Simulator](examples/aloha_sim)
- [ALOHA Real](examples/aloha_real)
- [UR5](examples/ur5)

## PyTorch Support

openpi now provides PyTorch implementations of π₀ and π₀.₅ models alongside the original JAX versions! The PyTorch implementation has been validated on the LIBERO benchmark (both inference and finetuning). A few features are currently not supported (this may change in the future):

- The π₀-FAST model
- Mixed precision training
- FSDP (fully-sharded data parallelism) training
- LoRA (low-rank adaptation) training
- EMA (exponential moving average) weights during training

### Setup
1. Make sure that you have the latest version of all dependencies installed: `uv sync`

2. Double check that you have transformers 4.53.2 installed: `uv pip show transformers`

3. Apply the transformers library patches:
   ```bash
   cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
   ```

This overwrites several files in the transformers library with necessary model changes: 1) supporting AdaRMS, 2) correctly controlling the precision of activations, and 3) allowing the KV cache to be used without being updated.

**WARNING**: With the default uv link mode (hardlink), this will permanently affect the transformers library in your uv cache, meaning the changes will survive reinstallations of transformers and could even propagate to other projects that use transformers. To fully undo this operation, you must run `uv cache clean transformers`.

### Converting JAX Models to PyTorch

To convert a JAX model checkpoint to PyTorch format:

```bash
uv run examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/jax/checkpoint \
    --config_name <config name> \
    --output_path /path/to/converted/pytorch/checkpoint
```

### Running Inference with PyTorch

The PyTorch implementation uses the same API as the JAX version - you only need to change the checkpoint path to point to the converted PyTorch model:

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = "/path/to/converted/pytorch/checkpoint"

# Create a trained policy (automatically detects PyTorch format)
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference (same API as JAX)
action_chunk = policy.infer(example)["actions"]
```

### Policy Server with PyTorch

The policy server works identically with PyTorch models - just point to the converted checkpoint directory:

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_droid \
    --policy.dir=/path/to/converted/pytorch/checkpoint
```

### Finetuning with PyTorch

To finetune a model in PyTorch:

1. Convert the JAX base model to PyTorch format:
   ```bash
   uv run examples/convert_jax_model_to_pytorch.py \
       --config_name <config name> \
       --checkpoint_dir /path/to/jax/base/model \
       --output_path /path/to/pytorch/base/model
   ```

2. Specify the converted PyTorch model path in your config using `pytorch_weight_path`

3. Launch training using one of these modes:

```bash
# Single GPU training:
uv run scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>

# Example:
uv run scripts/train_pytorch.py debug --exp_name pytorch_test
uv run scripts/train_pytorch.py debug --exp_name pytorch_test --resume  # Resume from latest checkpoint

# Multi-GPU training (single node):
uv run torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>

# Example:
uv run torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
uv run torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume

# Multi-Node Training:
uv run torchrun \
    --nnodes=<num_nodes> \
    --nproc_per_node=<gpus_per_node> \
    --node_rank=<rank_of_node> \
    --master_addr=<master_ip> \
    --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>
```

### Precision Settings

JAX and PyTorch implementations handle precision as follows:

**JAX:**
1. Inference: most weights and computations in bfloat16, with a few computations in float32 for stability
2. Training: defaults to mixed precision: weights and gradients in float32, (most) activations and computations in bfloat16. You can change to full float32 training by setting `dtype` to float32 in the config.

**PyTorch:**
1. Inference: matches JAX -- most weights and computations in bfloat16, with a few weights converted to float32 for stability
2. Training: supports either full bfloat16 (default) or full float32. You can change it by setting `pytorch_training_precision` in the config. bfloat16 uses less memory but exhibits higher losses compared to float32. Mixed precision is not yet supported.

With torch.compile, inference speed is comparable between JAX and PyTorch.

## Troubleshooting

We will collect common issues and their solutions here. If you encounter an issue, please check here first. If you can't find a solution, please file an issue on the repo (see [here](CONTRIBUTING.md) for guidelines).

| Issue                                     | Resolution                                                                                                                                                                                   |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `uv sync` fails with dependency conflicts | Try removing the virtual environment directory (`rm -rf .venv`) and running `uv sync` again. If issues persist, check that you have the latest version of `uv` installed (`uv self update`). |
| Training runs out of GPU memory           | Make sure you set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` (or higher) before running training to allow JAX to use more GPU memory. You can also use `--fsdp-devices <n>` where `<n>` is your number of GPUs, to enable [fully-sharded data parallelism](https://engineering.fb.com/2021/07/15/open-source/fsdp/), which reduces memory usage in exchange for slower training (the amount of slowdown depends on your particular setup). If you are still running out of memory, you may want to consider disabling EMA.        |
| Policy server connection errors           | Check that the server is running and listening on the expected port. Verify network connectivity and firewall settings between client and server.                                            |
| Missing norm stats error when training    | Run `scripts/compute_norm_stats.py` with your config name before starting training.                                                                                                          |
| Dataset download fails                    | Check your internet connection. For HuggingFace datasets, ensure you're logged in (`huggingface-cli login`).                                                                                 |
| CUDA/GPU errors                           | Verify NVIDIA drivers are installed correctly. For Docker, ensure nvidia-container-toolkit is installed. Check GPU compatibility. You do NOT need CUDA libraries installed at a system level --- they will be installed via uv. You may even want to try *uninstalling* system CUDA libraries if you run into CUDA issues, since system libraries can sometimes cause conflicts. |
| Import errors when running examples       | Make sure you've installed all dependencies with `uv sync`. Some examples may have additional requirements listed in their READMEs.                    |
| Action dimensions mismatch                | Verify your data processing transforms match the expected input/output dimensions of your robot. Check the action space definitions in your policy classes.                                  |
| Diverging training loss                            | Check the `q01`, `q99`, and `std` values in `norm_stats.json` for your dataset. Certain dimensions that are rarely used can end up with very small `q01`, `q99`, or `std` values, leading to huge states and actions after normalization. You can manually adjust the norm stats as a workaround. |
