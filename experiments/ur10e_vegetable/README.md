# π0.5 · UR10e 蔬菜入篮

在仓库根目录完成[环境安装](../../README.md#安装与检查)后，可以按任务列出 5 个预设。下面的帮助命令不会启动训练。

```bash
python -m experiments.ur10e_vegetable list
python -m experiments.ur10e_vegetable train pi05_ur10e_vegetable_v3_finetune_from_cbr --help
```

[青菜预设](../../src/openpi/training/configs/ur10e/vegetable/)使用主线的 50 步动作块。本目录的 `train.py` 和 `configs.py` 仍供[旧三阶段实验](#旧三阶段-lora--full)使用。数据选择见[青菜导出说明](../../examples/ur10e_vegetable/README.md)，部署示例见[篮筐场景](../../examples/ur10e_basket/README.md)。

## V3 finetune from CBR

`pi05_ur10e_vegetable_v3_finetune_from_cbr` 从 π0.5 Base 初始化。使用
`vegetable_v21_h10` 的 109/24/24 轨迹划分，由 OpenPI LeRobot loader 取 50 步动作窗口。
训练集使用逐帧 q01/q99 和双相机弱颜色增强，保留 OpenPI 的按帧分布式 shuffle。
全局 batch 32，1,000 步 warmup 到 `5e-5`，余弦衰减到第 6,000 步的 `2.5e-6`，
AdamW weight decay `0.01`。训练保留 all157 的 Action Expert 冻结范围和 RTC loss。

```bash
# HF_LEROBOT_HOME 下包含 vegetable_v21_h10/{train,val,test}。
cfg=pi05_ur10e_vegetable_v3_finetune_from_cbr
python -m experiments.ur10e_vegetable stats "$cfg"
python -m experiments.ur10e_vegetable train "$cfg" --exp-name vegetable-v3-01 \
  --pytorch-weight-path "$PI05_BASE" --no-wandb-enabled
```

也可按原有四卡方式启动。两种启动方式任选一种。

```bash
cfg=pi05_ur10e_vegetable_v3_finetune_from_cbr
python scripts/compute_norm_stats.py --config-name "$cfg"
torchrun --standalone --nproc_per_node=4 scripts/train_pytorch.py "$cfg" \
  --exp-name ur10e-v3 --pytorch-weight-path "$PI05_BASE" --no-wandb-enabled
```

每 500 步在固定验证窗口上评估 flow loss 和离线换块。最低 `val_loss_rtc` 的模型保存到
`best/`，第 3k、4k、5k、6k 步各保存一个可恢复的训练 checkpoint。

### V3 Action Expert + VLM LoRA

- PPU 04 的[第 4,000 步接力脚本](launch_lora_after_4000.sh)用 `baseline_cfg=pi05_ur10e_vegetable_v3_finetune_from_cbr` 定位父权重，继承对应的归一化统计，联合训练 2,000 步。该脚本会等待并停止匹配的基线训练进程，仅用于复现原调度流程。
- PPU 05 用 `launch_lora_from_base.sh` 从 π0.5 Base 直接联合训练 4,000 步，保留 2k 和 4k。
  使用 `vegetable_v21_h10` 的 109/24/24 划分，仅用训练集计算归一化。验证集用于选 `best`。
- 两边全局 batch 都为 32，VLM LoRA 的 rank/alpha/dropout 为 16/32/0.05。
  Expert 和 LoRA 的峰值 LR 在 PPU 04 分别为 `2.5e-5` 和 `5e-5`，在 PPU 05 均为 `5e-5`。

已启动的 V3 任务可以用 `tensorboard_from_logs.py --logdir "$PI05_CODE/tensorboard/ur10e_vegetable/v3" <run-dir> ...`
补写并持续更新 TensorBoard。每个任务单独记录每步 loss、学习率、梯度范数和验证指标。

## 全量 157 条轨迹 Action Expert + 训练时 RTC

`pi05_ur10e_vegetable_all157_action_expert_rtc` 沿用 Stage 1 Action Expert 的架构、30 Hz 50 步动作块、全局 batch 32、AdamW 与仅微调动作专家策略，并将数据扩展到三个阶段的全部 157 条合格轨迹（Stage 1: 51、Stage 2: 54、Stage 3: 52），同时启用训练时 RTC（arXiv:2512.05964）：

- 延迟采样：20% 概率 $d=0$，80% 概率 $d \sim \mathrm{Uniform}\{1, \dots, 15\}$；前 $d$ 步固定为干净前缀动作且 per-token 时间步 $t_i=0$，后缀 $i \ge d$ 正常加噪并仅在有效 7 维动作上计算 Masked MSE 损失。
- 训练预算：20,000 步余弦衰减（warmup 1,000、peak lr `2.5e-5`、end lr `2.5e-6`），每 5,000 步保存检查点，归档 **10,000 / 15,000 / 20,000** 三份权重与归一化统计。
- 部署默认约定：50 步预测、20 步执行、提前 10 步触发异步推理、6 步去噪（`sample_actions(..., num_steps=6, prefix_actions=..., prefix_delay=d)`）。

```bash
export HF_LEROBOT_HOME="$PI05_STORAGE/data/pi_recording/lerobot"
cfg=pi05_ur10e_vegetable_all157_action_expert_rtc
base_weights="$PI05_STORAGE/cache/openpi/openpi-assets/checkpoints/pi05_base_torch"

python examples/ur10e_vegetable/prepare_all157.py \
  --raw "$PI05_STORAGE/data/pi_recording/training_raw" \
  --output "$HF_LEROBOT_HOME/vegetable_all157_h50"
python scripts/compute_norm_stats.py --config-name "$cfg"
torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_pytorch.py "$cfg" \
  --exp-name all157-rtc --pytorch-weight-path "$base_weights" --no-wandb-enabled
```

## 第一阶段固定布局 Action Expert

`pi05_ur10e_vegetable_stage1_action_expert` 使用第一阶段场景组 0、1、2 的 50 条合格轨迹。录制频率由 LeRobot 元信息提供。使用 OpenPI 默认的 50 步动作窗口、图像增强、全局 batch 32 和 AdamW，仅训练动作专家、动作投影和时间 MLP。首轮 2,000 次更新，确认闭环效果后可续训到总计 4,000 步，学习率沿用同一条默认曲线。执行端自行决定每次使用多少步。

后续新训练统一使用 OpenPI 的官方 LeRobot 加载器。

在 myk 激活已有环境后，从 OpenPI 仓库根目录运行：

```bash
export HF_LEROBOT_HOME="$PI05_STORAGE/data/pi_recording/lerobot"
stage1_config=pi05_ur10e_vegetable_stage1_action_expert
stage1_weights="$PI05_STORAGE/cache/openpi/openpi-assets/checkpoints/pi05_base_torch"
stage1_checkpoints="$PI05_STORAGE/outputs/ur10e_vegetable/stage1_checkpoints"

python examples/ur10e_vegetable/prepare_stage1.py \
  --raw "$PI05_STORAGE/data/pi_recording/training_raw" \
  --output "$HF_LEROBOT_HOME/vegetable_stage1_50"
python scripts/compute_norm_stats.py --config-name "$stage1_config"
python scripts/train_pytorch.py "$stage1_config" --exp-name stage1-50 \
  --pytorch-weight-path "$stage1_weights" --checkpoint-base-dir "$stage1_checkpoints"
```

若需要续训，沿用同一运行目录和归一化统计：

```bash
python scripts/train_pytorch.py "$stage1_config" --exp-name stage1-50 \
  --pytorch-weight-path "$stage1_weights" --checkpoint-base-dir "$stage1_checkpoints" \
  --resume --num-train-steps 4000
```

第一阶段的新训练集合并了部分旧验证和测试轨迹。闭环验证使用新采的固定布局回合。该配置的推理接口接收固定相机 `image`、腕部相机 `wrist_image` 和未归一化的 7 维 `state`。输入 TCP 旋转向量先用 `contract.pose_on_home_branch` 对齐训练集的姿态分支。策略输出反归一化后的 7 维绝对 TCP 与夹爪动作。

## 旧三阶段 LoRA / Full

下文是此前真机测试中未能抓住目标物体的 LoRA / Full 权重所用的旧训练入口。旧数据准备脚本 `prepare_on_myk.sh` 生成 `vegetable_v21_h10`。新训练使用上面的 Stage 1 流程。

这两组实验共用 `examples/ur10e_vegetable/samples.py` 的训练窗口和状态编码，从三个阶段等概率抽取有效窗口。验证和测试轨迹留出。每个样本包含 10 个绝对动作。

| 配置 | 可训练部分 | 峰值学习率 |
| --- | --- | --- |
| `lora_qv` | 两个文本/动作 Transformer 的 Q/V 适配器，动作投影、时间 MLP。rank 16、α 16、dropout 0 | 1e-4 |
| `full` | 全参 | 2e-5 |

单卡 AdamW，有效 batch 16，10,000 次更新。学习率预热 500 步、保持 7,500 步、最后 2,000 步二次衰减。默认每批送入 2 个样本，累积 8 次梯度。损失取动作的 7 个物理维度。

## 在 myk 运行

```bash
source /mnt/data/nas/B_zone_nas/mayukai/jiayi/pi05_ur10e_vegetable/environment/activate-pi05.sh
cd "$PI05_CODE/openpi"
export PYTHONPATH="$PWD/examples/ur10e_vegetable:$PYTHONPATH"
python experiments/ur10e_vegetable/train.py lora_qv --smoke --dataset "$PI05_STORAGE/cache/tmp/veg_smoke_v1"
```

将配置名换为 `full` 可验证全参策略。`--smoke` 使用一条真实训练样本，严格加载相同基座，打印可训练参数、损失、梯度范数和实际权重改变量。正式训练移除 `--smoke` 和 `--dataset`，入口将读取 OSS 上的 `data/pi_recording/lerobot/vegetable_v21_h10`。可用 `--device` 选择设备，用 `--microbatch` 调整单次前向的样本数。

基座由仓库的官方转换入口生成，输入为 `checkpoints/pretrained/pi05_base`，模型结构选 `pi05_aloha`（标准 π0.5），输出 BF16 到 `$PI05_STORAGE/cache/openpi/openpi-assets/checkpoints/pi05_base_torch`。

每次正式训练写入独立的 `$PI05_STORAGE/outputs/ur10e_vegetable/<配置名>/<UTC时间>/`。其中包含运行参数、最终模型权重和部署所需的归一化统计。LoRA 权重在最终导出时合并。

## 观察训练与恢复

在 myk 激活环境后运行 `tensorboard --logdir "$PI05_CODE/tensorboard/ur10e_vegetable" --host 127.0.0.1 --port 6006`，在本地通过 `ssh -L 6006:127.0.0.1:6006 myk` 访问。每次正式训练有独立的事件目录。首步记录双相机输入和动作维度，第 1、10、随后每 100 步记录平均 loss、梯度范数、学习率、秒/步及 PPU 峰值显存。每 1,000 步记录固定验证窗口的 TCP 高度与夹爪动作对照，供观察动作时序。

第 100 步、之后每 1,000 步保存一次续训状态。每组只保留最近一个写完的检查点；保存期间旧版本继续可用。OSS 运行目录的 `checkpoints/` 包含可训练权重、AdamW 状态、步数和随机状态，冻结参数从同一基座重载。用原来的配置和 microbatch 恢复：

```bash
python experiments/ur10e_vegetable/train.py lora_qv --resume "$PI05_STORAGE/outputs/ur10e_vegetable/lora_qv/<运行时间>"
```

恢复会校验数据清单、归一化统计及运行参数，按已完成的有效 batch 数跳过采样位置，并继续写原运行的 TensorBoard 曲线。
