# UR10e 青菜入篮数据

## 主线训练数据

从仓库根目录运行，`RAW` 指向原始示范目录，`HF_LEROBOT_HOME` 指向 LeRobot 数据集的父目录。两条命令按各自规则选取清单中的示范，只导出训练集。使用新的输出目录。

```bash
python examples/ur10e_vegetable/prepare_stage1.py --raw "$RAW" --output "$HF_LEROBOT_HOME/vegetable_stage1_50"
python examples/ur10e_vegetable/prepare_all157.py --raw "$RAW" --output "$HF_LEROBOT_HOME/vegetable_all157_h50"
```

- Stage 1 使用第一阶段固定布局的 50 条轨迹。All157 合并三个阶段的 157 条成功轨迹。两者共用[导出命令处理](prepare_training.py)，分别保留各自的样本筛选和数量校验。
- [青菜 V3](../../experiments/ur10e_vegetable/README.md#v3-finetune-from-cbr) 使用 `vegetable_v21_h10` 的训练、验证和测试划分。下方旧流程也使用这个目录，但主线从原始训练帧计算统计量并构造 50 步动作块。切勿将旧的 10 步窗口统计直接当成主线统计。

## 旧三阶段 LoRA / Full

本页记录此前三阶段真机测试中未能抓住目标物体的 LoRA / Full 权重所用的旧数据准备和训练流程。`prepare_on_myk.sh` 生成旧的 `vegetable_v21_h10`，供旧训练入口使用。

后续新训练统一使用 OpenPI 的官方 LeRobot 加载器。第一阶段 50 条固定布局轨迹的导出、归一化和训练命令见[新 Stage 1 Action Expert 入口](../../experiments/ur10e_vegetable/README.md#第一阶段固定布局-action-expert)。

原始轨迹保存在项目 OSS 的 `data/pi_recording/training_raw`。处理结果位于同一项目的 `data/pi_recording/lerobot/vegetable_v21_h10`。任务语言统一为 `Place the vegetable in the basket.`。第三阶段的苹果是干扰物。

每个 split 是独立的 LeRobot v2.1 数据集，原速 30 Hz，两路 RGB，每条轨迹一个 Parquet 文件。`episode_manifest.json` 记录原始 ID、排除原因、保留的半开帧区间、阶段和场景组。场景组由固定相机首帧的蔬菜、篮子、苹果掩码及轨迹哈希估计。固定布局阶段的近似重复较多，比较各阶段效果时应同时报告分阶段样本数。

从此目录读取模型训练样本：

```python
import os
from pathlib import Path
from samples import VegetableSamples
root = Path(os.environ["PI05_STORAGE"]) / "data/pi_recording/lerobot/vegetable_v21_h10"
train = VegetableSamples(root, "train")
sample = train[0]  # 单帧 state、两路 HWC uint8、prompt、形状 (10,7) 的 actions
```

原始 Parquet 保存物理量。训练入口应使用 `VegetableSamples` 实施有效起点限制，动作从当前 t 到 t+9。状态为实测 TCP xyz（米）、旋转向量（弧度）、夹爪开度。动作为同一顺序的绝对目标和夹爪命令。旋转向量选择最接近固定参考姿态的等价分支。夹爪命令 +1 为开，−1 为闭。

返回的 state 和 actions 已用根目录的训练集 `norm_stats.json` 做 q01/q99 归一化。后续模型输入适配只需相机映射、语言编码和维数填充。模型配置设为 `action_horizon=10`。训练时对 PyTorch π0.5 实例调用 `use_dataset_augmentation(model)`，让模型使用样本中的弱增强。重复归一化、将绝对目标再转换为增量或启用模型默认随机裁剪都会改变此数据契约。

部署使用 `contract.deployment_inputs` 接收原始 640×480 RGB 图像及实测状态，并用 `deployment_actions` 把策略输出还原为物理量。训练样本与部署使用相同的黑边等比缩放。训练时两路视角共用同一对随机亮度、对比度系数，各自在 0.95–1.05 之间。验证、测试、部署保留原图亮度与对比度。

在 myk 已激活项目环境后，可执行 `python verify.py "$PI05_STORAGE/data/pi_recording/lerobot/vegetable_v21_h10"`。该命令逐轨迹检查采样边界、时间戳、图像尺寸、阶段覆盖、组间隔离，并从训练 Parquet 独立复算归一化统计。
