# π0.5 · UR10e 蔬菜入篮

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
