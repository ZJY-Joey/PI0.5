# UR10e 实验入口

| 任务 | 预设 | 选择依据 |
| --- | ---: | --- |
| [青菜入篮](ur10e_vegetable/README.md) | 5 | 固定布局 Stage 1、全量 All157、带留出集的 V3 |
| [黄块入槽](ur10e_yellow_block/README.md) | 8 | 单槽、固定划分 RTC、V3 仿真或混合数据 |

先按[根目录说明](../README.md#安装与检查)安装环境。在仓库根目录运行 `list`，每行依次显示完整配置名、训练数据集和默认步数。它只查注册表，不需要数据、模型权重或硬件。

```bash
python -m experiments.ur10e_vegetable list
python -m experiments.ur10e_yellow_block list
```

## 选择配置后

以青菜 V3 为例。设置好 `HF_LEROBOT_HOME` 和 `PI05_BASE`，并确认新实验目录可用。以下命令会写入归一化文件并启动训练。

```bash
cfg=pi05_ur10e_vegetable_v3_finetune_from_cbr
python -m experiments.ur10e_vegetable stats "$cfg"
python -m experiments.ur10e_vegetable train "$cfg" --exp-name vegetable-v3-01 \
  --pytorch-weight-path "$PI05_BASE" --no-wandb-enabled
```

[共用入口](ur10e.py)从[同一注册表](../src/openpi/training/config.py)解析本任务允许的名称。`stats` 转交给 [compute_norm_stats.py](../scripts/compute_norm_stats.py)，`train` 将配置名后的参数原样交给 [train_pytorch.py](../scripts/train_pytorch.py)。在 `train` 的配置名后加 `--help` 可检查选项。已有的 `python scripts/...` 和 `torchrun` 命令仍可直接使用。

## 复现实验

- 先按提交和数据划分确认所选预设，再核对父权重、归一化、采样、验证集和步数。跨版本差异见[主线与归档对照](../README.md#按版本复现实验)。
- 青菜的早期 `lora_qv` 和 `full` 走[旧训练程序](ur10e_vegetable/train.py)。它们有专用的窗口、参数策略、续训状态和导出逻辑，保留在原目录。
- 新增任务预设时修改 [configs/ur10e](../src/openpi/training/configs/ur10e/) 下对应的构造函数并更新[回归用例](../src/openpi/training/ur10e_config_test.py)。实验目录不再维护第二份主线参数表。
