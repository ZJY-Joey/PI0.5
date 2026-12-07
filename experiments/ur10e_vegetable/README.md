# π0.5 · UR10e 蔬菜入篮

三组实验共用 `examples/ur10e_vegetable/samples.py` 的训练窗口、状态编码、训练入口和种子。正式训练从三个阶段等概率抽样，再从该阶段均匀抽取有效窗口。验证和测试轨迹留出。输入是固定相机、腕部相机和 TCP/夹爪状态。每次预测 10 个绝对动作，部署约定执行前 4 个后重新观测。

| 配置 | 可训练部分 | 峰值学习率 |
| --- | --- | --- |
| `action_expert` | 动作专家、动作投影、时间 MLP | 5e-5 |
| `lora_qv` | 两个文本/动作 Transformer 的 Q/V 适配器，动作投影、时间 MLP。rank 16、α 16、dropout 0 | 1e-4 |
| `full` | 全参 | 2e-5 |

单卡 AdamW，有效 batch 16，10,000 次更新。学习率预热 500 步、保持 7,500 步、最后 2,000 步二次衰减。默认每批送入 2 个样本，累积 8 次梯度。损失取动作的 7 个物理维度。

## 在 myk 运行

```bash
source /mnt/data/nas/B_zone_nas/mayukai/jiayi/pi05_ur10e_vegetable/environment/activate-pi05.sh
cd "$PI05_CODE/openpi"
export PYTHONPATH="$PWD/examples/ur10e_vegetable:$PYTHONPATH"
python experiments/ur10e_vegetable/train.py action_expert --smoke --dataset "$PI05_STORAGE/cache/tmp/veg_smoke_v1"
```

将配置名换为 `lora_qv` 或 `full` 可验证另外两组。`--smoke` 使用一条真实训练样本，严格加载相同基座，打印可训练参数、损失、梯度范数和实际权重改变量。正式训练移除 `--smoke` 和 `--dataset`，入口将读取 OSS 上的 `data/pi_recording/lerobot/vegetable_v21_h10`。可用 `--device` 选择设备，用 `--microbatch` 调整单次前向的样本数。

基座由仓库的官方转换入口生成，输入为 `checkpoints/pretrained/pi05_base`，模型结构选 `pi05_aloha`（标准 π0.5），输出 BF16 到 `$PI05_STORAGE/cache/openpi/openpi-assets/checkpoints/pi05_base_torch`。已有转换结果可供三组复用。

每次正式训练写入独立的 `$PI05_STORAGE/outputs/ur10e_vegetable/<配置名>/<UTC时间>/`。其中包含运行参数、最终模型权重和部署所需的归一化统计。LoRA 权重在最终导出时合并。

## 观察训练与恢复

在 myk 激活环境后运行 `tensorboard --logdir "$PI05_CODE/tensorboard/ur10e_vegetable" --host 127.0.0.1 --port 6006`，在本地通过 `ssh -L 6006:127.0.0.1:6006 myk` 访问。每次正式训练有独立的事件目录。首步记录双相机输入和动作维度，第 1、10、随后每 100 步记录平均 loss、梯度范数、学习率、秒/步及 PPU 峰值显存。每 1,000 步记录固定验证窗口的 TCP 高度与夹爪动作对照，供观察动作时序。

第 100 步、之后每 1,000 步保存一次续训状态。每组只保留最近一个写完的检查点；保存期间旧版本继续可用。OSS 运行目录的 `checkpoints/` 包含可训练权重、AdamW 状态、步数和随机状态，冻结参数从同一基座重载。用原来的配置和 microbatch 恢复：

```bash
python experiments/ur10e_vegetable/train.py lora_qv --resume "$PI05_STORAGE/outputs/ur10e_vegetable/lora_qv/<运行时间>"
```

恢复会校验数据清单、归一化统计及运行参数，按已完成的有效 batch 数跳过采样位置，并继续写原运行的 TensorBoard 曲线。
