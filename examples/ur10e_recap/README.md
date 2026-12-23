# UR10e 黄块入第一槽 · 纯真机 RECAP

这套工具离线读取 `devel/recap` 采集端写出的 `reviewed/`。一次实验使用同一份真机策略、同一套归一化和执行设置。无需仿真、DAgger 纠偏池或 V5 的 `sources.json`。训练和标注分开启动，不连接相机、ROS 或机械臂。

## 采集和留出

- 保留成功、失败和超时回合，在采集程序里如实判分。人工接管后的成功算辅助成功。只有单独复核批准的连续人工段可以进入正例。Excel 只用于查看。
- 保留每轮整个目录，包括 `meta.json`、`outcome.json`、`base.mp4`、`wrist.mp4`、`frames.csv`、`telemetry.csv`、`applied.csv`。保留 `events.jsonl` 和 `chunks.jsonl` 方便复核。未审、故障、中断和仿真演练不参与训练。
- 使用稳定的 `case_id` 标识摆位，同摆位的重复试次归在同一集合。留出不同摆位，用 `--split val` 单独录制。训练和验证尽量都覆盖自主成功、失败。正式测试另外保存。
- 同一测试场次切换权重后，按实际模型 SHA-256 区分。相同名称的不同场次按 `test_session_id` 区分。`session_id` 是每轮控制连接 ID。旧记录可按模型哈希导入，不猜测场次。
- 采集脚本如果提示无法确认 V2 配置，见下方兼容补丁。录制使用训练时支持 RTC 的权重，普通单独录像无法恢复控制权和实际动作。

## 回来后按步骤运行

在 MYK 的 Bash 环境中，先从持久环境激活，再进入本次代码目录。激活脚本会改变工作目录。按实际批次设置采集目录、父策略、视觉权重和新的输出目录。把取回的录制目录作为只读输入，缓存和权重写到另一个输出目录。路径含空格时保留双引号。

```bash
BASE=/mnt/data/cpfs/b5big/pi05_jiayi_ur10e_vegetable
source "$BASE/environment/activate-pi05-v5.sh"
cd "$BASE/runs/real-recap-v2full76-3k-siglip-value-r2-20261219/segments_v3/repo"
entry=./examples/ur10e_recap/run.sh
export RECORDINGS="/实录目录/training_raw/recap"
export PARENT="/实际采集权重的步数目录或best目录"
export PI05_BASE="$BASE/environment/pi05-v5-20261217/cache/openpi/openpi-assets/checkpoints/pi05_base_torch"
export RUN="$BASE/runs/real-recap-new"
"$entry" list
```

`PARENT` 直接包含 `model.safetensors` 和 `assets/`。可以是 V2 的 Action Expert、接力 LoRA、从 Base 联合训练的 LoRA，或对应的 full76 权重以及本流程导出的 RECAP 权重。不要仅凭文件夹别名选权重。MYK 历史 V2 目录位于以下路径，其下按配置、实验名和步数区分。

```text
/mnt/data/oss/moqi-sh-oss/mayukai/jiayi/pi05_ur10e_vegetable/outputs/ur10e_vegetable/ur10e_yellow_block_slot_20261210_rtc_52_12_12/
```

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
  python -m openpi.training.recap.label "$RUN/real" "$RUN/value" "$RUN/alternative-labels" --features "$RUN/features" --quantile 0.7
```

**第四步，明确启动策略微调。** 默认只用本轮已标注真机数据。需要回放原始 52 条真机训练示范时，在 check 和 train 前一致设置 `export RECAP_DEMOS="$BASE/inputs/yellow_block_v4"`。此时每批约四分之一为无条件的原真机示范，仅按 `kind=real, split=train` 读取。省略变量时不依赖这套缓存。

```bash
export EXP_NAME=round1 BATCH_SIZE=16 STEPS=500
# 多卡时再设置 NPROC_PER_NODE，批大小为全局批大小
"$entry" train
# 如需从同一实验最新的数字检查点续训，单独执行
# "$entry" resume
```

输出在 `$RUN/checkpoints/pi05_ur10e_yellow_real_recap/$EXP_NAME/`。每 100 步以及最后一步保存数字检查点。若验证集存在自主成功回合，另按这些回合上正条件的 RTC 动作损失保存 `best/`。它不能代替独立真机闭环成功率评估。没有自主成功验证样本时跳过 best 选模。部署保留权重、`assets`、`metadata.pt` 和 `sources.json`，配置为 `pi05_ur10e_yellow_real_recap`，发送原始任务指令即可，默认正优势。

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

## 采集端兼容与离线测试

[采集兼容补丁](capture-v2.patch) 供仍只识别 V3–V5 的 `devel/recap` 采集仓库使用。它增补纯真机 V2 和微调结果的配置识别，不改硬件控制。已支持目标权重的版本无需应用。先在采集仓库根目录运行下列离线检查，确认补丁适用、没有本地冲突后再应用。这里的 `PATCH_FILE` 为复制到采集机的补丁绝对路径。

```bash
git apply --check "$PATCH_FILE" && git apply "$PATCH_FILE"
./examples/ur10e_slot/start_tmux.sh --checkpoint "$PARENT" --recap --check
```

本训练仓库的回归测试使用合成录像和缩小版 π0.5，依赖 PyAV、PyTorch、项目 Transformers 替换文件和已缓存的 PaliGemma tokenizer，无需访问机械臂。

```bash
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD:$PYTHONPATH"
CUDA_VISIBLE_DEVICES='' python -m unittest discover -v -s examples/ur10e_recap -p test_pipeline.py
```
