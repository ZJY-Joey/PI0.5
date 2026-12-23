# UR10e 黄块入第一槽 · 纯真机 RECAP

这套工具离线读取 `devel/recap` 采集端写出的 `reviewed/`。一次实验使用同一份真机策略、同一套归一化和执行设置。无需仿真、DAgger 纠偏池或 V5 的 `sources.json`。训练和标注分开启动，不连接相机、ROS 或机械臂。

## 采集和留出

- 保留成功、失败和超时回合，在采集程序里如实判分。人工接管后的成功算辅助成功。只有单独复核批准的连续人工段可以进入正例。Excel 只用于查看。
- 保留每轮整个目录，包括 `meta.json`、`outcome.json`、`base.mp4`、`wrist.mp4`、`frames.csv`、`telemetry.csv`、`applied.csv`。保留 `events.jsonl` 和 `chunks.jsonl` 方便复核。未审、故障、中断和仿真演练不参与训练。
- 使用稳定的 `case_id` 标识摆位，同摆位的重复试次归在同一集合。留出不同摆位，用 `--split val` 单独录制。训练和验证尽量都覆盖自主成功、失败。正式测试另外保存。
- 同一测试场次切换权重后，按实际模型 SHA-256 区分。相同名称的不同场次按 `test_session_id` 区分。`session_id` 是每轮控制连接 ID。旧记录可按模型哈希导入，不猜测场次。
- 录制使用训练时支持 RTC 的权重，普通单独录像无法恢复控制权和实际动作。

## 训练流程

在 `devel/recap` 根目录使用已激活的 OpenPI PyTorch 环境，安装 PyAV、项目的 Transformers 替换文件并缓存 PaliGemma tokenizer。采集原始目录只读。每轮选择独立输出目录。

```bash
entry=./examples/ur10e_recap/run.sh
export RECORDINGS="/采集目录/training_raw/recap"
export PARENT="/采集时使用的 full76 权重/3000"
export PI05_BASE="/基础权重/pi05_base_torch"
export RUN="/实验目录/real-recap-new"
"$entry" list
```

`PARENT` 直接包含 `model.safetensors` 和 `assets/`。V2 的 `rtc_52_12_12` 和 `rtc_full76` 均支持 Action Expert、接力 LoRA 和从 Base 联合训练的 LoRA。采集前可用 `./examples/ur10e_slot/start_tmux.sh --checkpoint "$PARENT" --recap --check` 离线核对配置和对应的归一化目录。训练加载前按采集记录校验模型和归一化文件的 SHA-256。也支持以本流程导出的策略作为下一轮采集和训练起点。

**第一步，导入。** 选取 list 输出的唯一场次 ID。训练和验证分两次启动录制时要同时给出两个 ID。省略所有 `--session-id` 会选同一模型哈希下的全部已复核场次。

```bash
"$entry" prepare --session-id "$TRAIN_SESSION" --session-id "$VAL_SESSION"
```

如果全部录成 train，可在导入前另选整组摆位留出，例如在 prepare 后追加 `--val-case B07 --val-case B12`。录制时已标为 val 的数据不会被改回 train。对于复核后决定排除的损坏回合，可明确传入 `--exclude-trial 回合ID`。这些设置只改变本轮索引，不回写录制文件。检查 `$RUN/real/manifest.json` 和 `selection.json`。

导入只用控制器实际应用的 7 维目标。按命令时刻选择已经收到的两路 RGB 和过去最近的 TCP/夹爪反馈，默认最大滞后 80 ms。同一控制来源的相邻动作间隔要求为 15–55 ms。每帧双路图像缓存约 226 kB，100 条各 900 帧的回合约需 20.3 GB。检查点另计。选择可用设备后再运行下列训练命令。

**第二步，提取固定特征并训练价值头。** `PI05_BASE` 指向 OpenPI 的稠密 π0.5 基础权重。价值模型只加载其 SigLIP 视觉塔。双路图像按策略的方式补边，去掉纯补边的 patch 行，池化成每路 2×2 的空间特征。特征缓存按输入图像和视觉权重的哈希校验。新价值头由本仓库训练，未加载 PI 的 π*0.6 价值模型。

```bash
"$entry" features --batch 32
"$entry" value --epochs 8 --batch 128 --folds 5
```

特征提取可在不同设备上分片，每个进程设置不同的 `--shard` 和相同的 `--shards`。同一份缓存可重复检查，遇到哈希变化应换新目录。处理旧批次必须从原始标记重新生成带有 `review` 的清单并保持原训练和留出组。旧标注不能直接复用。

- `value/value.pt` 由全部训练摆位拟合，按留出回合的自主段 MAE 等权选择最优轮次。人工成功段单列 `assisted_val_mae`。同时检查自主成功与失败的分组误差，不能从总体 MAE 推导真机成功率。
- `value/fold-*.pt` 用来给训练回合打分。每个头按指定轮数训练，排除要打分的整组摆位，状态归一化也只拟合其余训练组。默认 5 折，至少需要相应数量的训练摆位。重复摆位统一编号，或提供同一 `placement_group`。留出回合只用全训练集头评估。
- `value --compare-approved` 额外运行三组相同种子的配对实验。对照组用等量获批人工帧重采样替换未批准的成功帧，保持自主样本及更新次数。结果写入 `value/comparison.json`。仅在两类人工成功帧都存在时使用。加 `--shared-head` 可做单头对照。
- CPU 环境下，`features`、`value` 和 `label` 可分别传 `--device cpu`。运行 `check` 前检查 `fit.json` 的分组、样本数和基线。

**第三步，离线标注和检查。**

```bash
"$entry" label --quantile 0.60
"$entry" check
```

| 文件（位于 `$RUN/labels/`） | 含义 |
| --- | --- |
| `frames.csv` | 每帧的时间、控制来源、归一化奖励、实际回报 G、预测 V、50 步优势和训练标签。人工成功段可有回报，空策略标签代表不用于模仿，另记排除原因 |
| `predictions.npz` | 按回合 ID 存储的整条价值曲线 |
| `windows.jsonl` | 仅 train 上的合格窗口。起点为从零开始的命令序号，取区间 `[start, start+50)` |
| `report.json` | 校准阈值、分原因剔除计数、评分折号、逐回合诊断及文件哈希 |

`check` 校验采集模型、归一化、缓存、标注、控制来源和真实数据批次，不执行策略更新。原始数据、价值模型和标签均独立输出，已有目录不覆盖。可用单独的模块重新标注到新目录，无须重训价值模型。

```bash
PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD:$PYTHONPATH" \
  python -m openpi.training.recap.real.label "$RUN/real" "$RUN/value" "$RUN/alternative-labels" --features "$RUN/features" --quantile 0.7
```

**第四步，明确启动策略微调。** 默认只用本轮已标注真机数据。需要回放原始 52 条真机训练示范时，在 check 和 train 前一致设置 `export RECAP_DEMOS="/原始示范缓存目录"`。此时每批约四分之一为无条件的原真机示范，仅按 `kind=real, split=train` 读取。省略变量时不依赖这套缓存。

```bash
export EXP_NAME=round2_filtered BATCH_SIZE=16 STEPS=1500
# 多卡时再设置 NPROC_PER_NODE，批大小为全局批大小
"$entry" train
# 如需从同一实验最新的数字检查点续训，单独执行
# "$entry" resume
```

输出在 `$RUN/checkpoints/pi05_ur10e_yellow_real_recap/$EXP_NAME/`。默认训练 1,500 步，每 500 步和最后一步验证并保存。学习率预热 50 步后衰减，衰减步数跟随 `STEPS`。同一轮断点续训需保持配置和数据不变。若验证集存在自主成功回合，另按这些回合上正条件的 RTC 动作损失保存 `best/`。它不能代替独立真机闭环成功率评估。没有自主成功验证样本时跳过 best 选模。部署保留权重、`assets`、`metadata.pt` 和 `sources.json`，配置为 `pi05_ur10e_yellow_real_recap`，发送原始任务指令即可，默认正优势。

## 推理

选择包含 `model.safetensors`、`sources.json` 和 `assets/yellow_real_recap/train/norm_stats.json` 的数字目录或 `best`。保留 `metadata.pt` 方便核对配置。部署无需优化器、父模型或 Value 权重。

```bash
CKPT="$RUN/checkpoints/pi05_ur10e_yellow_real_recap/$EXP_NAME/500"
./examples/ur10e_slot/start_tmux.sh --checkpoint "$CKPT" --check
./examples/ur10e_recap/run.sh infer --checkpoint "$CKPT" --observation frame.npz --output actions.npy
```

第一条命令只检查配置、文件长度、LoRA 和归一化，不加载模型。第二条通过服务端的策略加载器离线预测，不启动相机、ROS、网络服务或机械臂。只需设置权重和观测路径。可用 `CUDA_VISIBLE_DEVICES=""` 在 CPU 测试。

- `frame.npz` 包含两路 HWC 格式的 uint8 RGB 图像 `image` 和 `wrist_image`，以及形状为 `(7,)` 的原始 TCP 和夹爪状态 `state`。坐标和单位与训练缓存保持一致。
- 测试交接时同时传入整数 `prefix_delay=d` 和形状为 `(d, 7)` 的 `prefix_actions`，支持 1 至 15 步。输出为 `(50, 7)` 的动作块，已有输出文件不会被覆盖。
- [真机启动器](../ur10e_slot/RECAP.md) 使用同一个 `--checkpoint "$CKPT"`。移除 `--check` 会启动真机四窗格。只在需要录制下一轮数据时添加 `--recap`。服务端对原始黄块指令自动添加一次正优势条件，默认 RTC v2、10 步去噪。服务环境使用仓库锁定的 `websockets==15.0.1`。

## 计算口径

本项目将 [RECAP](https://www.pi.website/download/pistar06.pdf) 适配到单任务黄块入槽。默认共享视觉投影和状态处理，分别预测自主与人工的 201 档回报分布。策略的自主优势只取自主输出。人工监督能通过共享层影响自主预测，但人工动作是否可以模仿另由批准字段决定。

| 数据 | Value 监督 | 策略窗口 |
|---|---|---|
| 自主成功 | 末步 0 | 按优势判定 |
| 自主失败或接管前 | 末步 −L，不继承后续人工成功 | 排除失败末窗、接管前末窗和覆盖首次问题的自主窗 |
| 人工接管后成功 | 仅最终连续人工段独立算到成功，末步 0 | 仅获批且通过动作筛选的完整人工窗可作为正例 |
| 未成功的人工段 | 无 | 未获批不进入策略 |
| 保护性停止 | 有效自主段保留失败监督，人工段不计成功 | 全回合不参与策略学习和阈值校准 |

非终止步奖励 −1。按采集时限推导预算 L，回报除以 2L。根据 `events.jsonl` 的 `failure_mark` 时间匹配命令。退回到相机证据帧时通过 `frames.csv` 的时间映射，禁止将相机帧号当成命令序号。没有可靠映射时保守排除该回合自主窗口。人工接管期间的等待不折算为动作。结构化控制异常和中断仍在导入时拒收。

非终止窗优势为 `V(t+50) − V(t) − 50/(2L)`，终止窗为 `G(t) − V(t)`。先排除问题窗，再取训练自主窗优势的第 60 百分位。人工正例不参加阈值计算。加载器再次检查来源、事件边界、回合划分和标注版本。30% 的条件在训练时随机丢弃，被排除的窗口不能作为无条件样本回流。训练按回合、再按合格起点均匀抽样。

## 已批准纠偏的片段筛选

`label` 和策略加载器都按 `reviewed_segments_v3_motion` 筛选。每个候选是原始时间线上连续的 50 帧。只排除不合格的采样起点，不剪接动作，保留 Value 监督和自主优势阈值。标注版本已更新，旧窗口文件须用对应版本的加载器，或用原来拟合的价值头和固定特征在新目录重新标注。

- `manual_pause` 检查持续至少 0.65 秒的近静止段。实测和指令的平移、转动速度都很低，且指令速度中位数低于 1 mm/s。还要核对位姿变化范围和夹爪状态。窗口与停顿重合至少 0.45 秒时才参与筛选。
- `manual_reversal` 检查 0.8 至 3.6 秒的往返。实测路程至少 12 mm，末端偏离起点至少达过 5 mm，最终位移至多 3.5 mm 且不超过路程的 22%。还要满足深度和转角变化小、无夹爪动作、重合时间足够长。
- 有至少 5 mm 净下降、4° 姿态调整或夹爪变化的窗口可保留。若重合停顿达到 0.8 秒则优先剔除，同时为夹爪命令或反馈变化保留至少一个覆盖变化前后的原始窗口。这个例外可能保留部分短暂停留。上述阈值是本任务经验值，需结合动作与录像复核。

`frames.csv` 的 `excluded_window_reason` 对应以该帧为起点的窗口，训练加载时会根据原始状态、动作和时间戳重新计算。策略丢弃优势条件时只会抽取已通过筛选的窗口。

## 离线回归

本训练仓库的回归测试使用合成录像和缩小版 π0.5，依赖 PyAV、PyTorch、项目 Transformers 替换文件和已缓存的 PaliGemma tokenizer，无需访问机械臂。

```bash
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD:$PYTHONPATH"
CUDA_VISIBLE_DEVICES='' python -m unittest discover -v -s examples/ur10e_recap -p test_real_pipeline.py
```
