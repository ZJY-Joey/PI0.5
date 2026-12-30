# 黄块 V5 · 真机 RECAP 与 MuJoCo 专家纠偏

同视角 V2 的 220 条示范配置见 [RECAP-5](../../experiments/ur10e_yellow_block/recap5/README.md) 与 [RECAP-6A 硬摁区间屏蔽](../../experiments/ur10e_yellow_block/recap6a/README.md)。现场硬摁开始和结束时各按一次 `i`，详见[录制流程](../ur10e_slot/RECAP.md)。

早期纯真机 V2 full76 从 [SigLIP 价值训练与策略微调](REAL.md) 进入。下文保留 V5 混训流程。

[真机四窗格启动、GELLO 接管与数据标注](../ur10e_slot/RECAP.md)

策略微调只接受黄块 V5 DAgger 的 LoRA + Action Expert 检查点。先在固定验证场景上比较完整成功率和提起率，选定父权重。用自主回合离线拟合价值模型并生成优势标签，再把带标签的窗口和监督示范送入同一次策略更新。推理只加载更新后的策略。

这是面向单任务 π0.5 的实现。优势条件和人工纠正的设计参考 [RECAP 论文第四、五节](https://www.pi.website/download/pistar06.pdf)。这里选择了轻量双相机 CNN 价值模型、固定任务、50 步优势和原有 RTC 动作损失。没有复现论文的 π0.6 通用模型预训练，也没有验证实际成功率。

## 1. 准备环境和父权重

在本分支根目录使用 DAgger 的 PyTorch 环境和对应的 Transformers 替换文件。依赖包括 PyAV、Pillow、PyTorch 和缓存的 PaliGemma tokenizer。确认 import 指向本分支。以下 `DAGGER_RUN` 是含 `checkpoints/` 和 `rounds/` 的实验目录。权重输出指定为 OSS 或本地 SSD 上的新目录。

```bash
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD:${PYTHONPATH:-}"
python -c 'import openpi.training.recap as r; print(r.__file__)'
# 示例选用第 5000 步，换成实际选定的步数即可
STEP=5000
PARENT="$DAGGER_RUN/checkpoints/pi05_ur10e_yellow_v5_sim/v5_base/$STEP"
python -m openpi.training.recap.preflight "$PARENT"
```

也可将 `PARENT` 直接指向复制出来的检查点目录。预检核对 `model.safetensors` 的 LoRA 和动作专家文件头、`sources.json` 的训练来源及 `assets/yellow_v5/train/norm_stats.json` 的摘要与分位数。目录名 `v5_base` 是实验名，实际的 DAgger 配置为 `pi05_ur10e_yellow_v5_sim`。保留原始训练记录中的纠偏历史和起止步数。该阶段直接继承所选检查点的归一化，历史字段 `norm_parent` 无需指向可访问的旧目录。

原始回放需要 `YELLOW_ROOT/manifest.json` 和 `YELLOW_CACHE`，复用已经通过 V4 预检的缓存，含 sim/real 各自的 train/val/test。不要把新回合写入原 manifest。

## 2. 真机录制、导入与价值标注

首条回合复核后按[真机首批验收](FIELD_CHECK.md)试导入。运行 `PYTHONPATH=src python3 -m openpi.training.recap.audit` 可检查默认录制目录，显示双路图像滞后、有效窗口、训练验证划分和可比较的摆位。

见 [录制模板](record_template.json)。把一条完整回合放入 `$RECORDINGS/<trial_id>/`。只放希望导入的 train 和 val 回合，按不同摆位划分，最终测试另存。录制客户端需导出下列文件。导入器不控制机器人，也不会自动猜测旧版 `records.jsonl` 缺失的接管信息。

| 文件 | 用途 |
|---|---|
| `meta.json` | trial_id 与目录相同，英文数字、下划线或短横线。记录 case_id、split、model_id、实际模型的 SHA-256、start_ns、30 Hz、ur_base、米和旋转向量弧度、打开为正的夹爪值，任务与模板相同 |
| `base.mp4`、`wrist.mp4`、`frames.csv` | 两路 4∶3 RGB。camera_id 为 base 或 wrist。每路 video_index 从 0 开始，按解码顺序。记录采集和到达时刻 |
| `telemetry.csv` | 实测 TCP 和夹爪反馈 |
| `applied.csv` | 各控制周期实际生效的 7 维目标及时间，source 只能是 model 或 human。不要填尚未下发的预测 |
| `outcome.json` | 结束时间、原因、自主和辅助成功布尔值、接管次数、审核人。控制异常单独存放，合格回合 valid_for_comparison=true，control_error 为空或 false。人工动作逐段复核后，整条回合所有人工段均合格才设 corrections_approved=true |
| `chunks.jsonl`、`events.jsonl` | 保留预测和切换日志以便复核。策略监督来源以 applied.csv 为准 |

所有时间使用同一单调时钟的纳秒值。每条从模型自主开始，至少 50 帧，同一控制段内命令间隔需为 15–55 ms。取命令时刻已收到的最新相机观测与最近过去的遥测。默认容许最大滞后 80 ms，可用 `--max-lag-ms` 改。预处理与 V4 一致，双路缩放到 224×168 再补边，TCP 旋转向量统一到 Home 分支。

```bash
# RECAP_REAL、RECAP_LABELS 分别指向新的缓存和标注目录
export RECAP_REAL="$LOCAL_SSD/real_round1"
export RECAP_LABELS="$LOCAL_SSD/labels_round1"
python -m openpi.training.recap.prepare "$RECORDINGS" "$RECAP_REAL"
python -m openpi.training.recap.value "$RECAP_REAL" "$RECAP_LABELS" --epochs 8 --limit 1800 --quantile 0.6
```

- 真机价值训练和验收默认使用 1800 步（30 Hz 下 60 秒）。这只改变回报的归一化和允许的回合长度。复现旧的 900 步实验时，验收与训练都传入 `--limit 900`。切换时限后应重新生成价值标签。
- 价值模型只用 train 的自主段拟合。输入是双相机 RGB、TCP 和夹爪，预测 201 档归一化回报分布。支持区间为 [−1, 0]，每档间距 0.005。原始非终止步奖励为 −1，终止成功为 0，失败为 −limit。所有奖励和回报统一除以 2×limit，900 步超时的初始目标为 −1799/1800，末步为 −0.5。保留全部失败回报的差别，不裁剪超出旧范围的负值。101 档的旧价值权重不能用于新模型热启动。
- 分轮更新时，使用新的累计缓存和空输出路径，可追加 `--initial "$PREVIOUS_LABELS"`。沿用上次入选的价值权重和状态归一化，重建优化器。先在本轮验证集重新评估旧模型，再与新模型比较，`best_epoch=0` 表示旧模型更好或持平。旧模型只使用同一任务、划分和时间预算的历史训练集。省略 `--initial` 会重新初始化。每次重新保存 `predictions.npz`，对全体训练窗口统一计算优势和阈值。
- 接管截断前一自主段，按未自主完成计算。归还控制后另起一段。人工段不参与价值拟合。任何跨控制来源、跨回合的 50 帧窗口都不进入策略训练。短于 50 帧的人工纠正不会形成训练窗口。
- 保留每帧奖励、G 和 V，价值模型仍用所有自主训练帧。若终止原因明确为 `timeout`，仅排除覆盖该事件的最后一个纯自主动作窗口。例如动作帧为 0–899 时，排除 850–899，保留 849–898。排除的窗口不参与阈值校准，不写入 `windows.jsonl`，也不进入策略采样。训练入口拒绝仍含这些窗口的旧标签，无论其正负。报告中的 `timeout_windows_dropped` 记录排除数量。
- 非终止窗口优势为 `V(t+50) − V(t) − 50/(2×limit)`。保留的终止窗使用实际剩余回报减去 `V(t)`。按本轮新增且保留的自主训练窗口的第 60 百分位校准阈值，严格大于阈值的窗口标正，目标约 40%。累计清单中仅本轮新增训练项的 `advantage_reference` 为 true。未标记的单轮数据默认全体参与。历史窗口使用同一阈值。
- 审核通过的人工纠正仍直接标正。采样时有 30% 概率丢弃交互窗口的条件。普通示范和单独的仿真纠偏源仍使用无条件监督。
- 所有比例都是实验起点。检查 `report.json` 里的留出回合 MAE、首末价值、正负和人工窗口数量。验证集按完整回合平均误差选择价值模型。若几乎只有一种结局或价值排序不稳定，先补采和检查。`windows.jsonl` 只含训练回合。更改录制或标注后用新目录重新生成。

## 3. 接入仿真专家纠偏

`sim` 和 `joint` 使用所选权重本轮采集的主纠偏池。确认该轮已完成采集，且池中的模型摘要与 `PARENT/model.safetensors` 匹配。`recap` 和 `base` 不需要此目录。

```bash
export RECAP_CORRECTIONS="$DAGGER_RUN/rounds/$STEP/pool"
```

从 `manifest.json`、`starts.csv` 和 `cache/` 加载 D 组已批准且允许训练的回合，包括 D301 等后续编号。每个场景只使用主分支，先均匀采回合，再均匀采白名单起点。不会把其他权重的纠偏池、额外恢复分支或 V/H 组自动加入本轮训练。

## 4. 策略训练

四组均以相同 V5 DAgger 父权重热启动，重置优化器。表内从左到右是原仿真、专家纠偏、原真机示范、带优势标签的交互回合。关闭某项时把相应份额还给原仿真。

| 训练配置后缀 | 每批窗口数 | 损失占比 |
|---|---|---|
| base | 29 / 0 / 3 / 0 | 90 / 0 / 10 / 0 % |
| sim | 23 / 6 / 3 / 0 | 70 / 20 / 10 / 0 % |
| recap | 16 / 0 / 3 / 13 | 50 / 0 / 10 / 40 % |
| joint | 10 / 6 / 3 / 13 | 30 / 20 / 10 / 40 % |

分轮采集的自主数据使用 `replay_group` 标识来源。第一轮的 `best` 占 40%，`history` 占 60%。第二轮加入 `recap` 后，`recap` 占 30%，`best` 和 `history` 各占 35%。相同比例用于价值模型的训练帧和策略的自主窗口，在全局采样后再分配给各卡。表中的损失占比和当轮约 40% 的优势正例目标保持不变。未分组的单轮数据沿用原有采样方式。

```bash
# 在本分支根目录执行。仿真 RECAP 也可把 RECAP_REAL 指向已转换的自主回合缓存。
# RECAP_LABELS 须含匹配的 report.json 和 windows.jsonl，逐帧回报 CSV 不能代替优势标签。
export YELLOW_ROOT YELLOW_CACHE RECAP_CORRECTIONS RECAP_REAL RECAP_LABELS
ARM=joint
python -m openpi.training.recap.preflight "$PARENT" --variant "$ARM"
python scripts/train_pytorch.py "pi05_ur10e_yellow_v5_$ARM" \
  --pytorch-weight-path "$PARENT" --exp-name "round1-$ARM" \
  --checkpoint-base-dir "$V5_OUTPUT"
```

- 多卡时将最后一条命令的 `python` 换为 `torchrun --standalone --nproc-per-node 2`，在进程外选卡。不同实验用独立进程，所有 rank 都应看到相同输入文件。全局批次先采样再分片，按来源跨卡归约分子与有效权重。RTC 前缀屏蔽和旧回合逐帧权重保留。新窗口按回合均匀采样，原数据按窗口有放回抽样。
- 默认 1,000 次更新，预热 100 步，峰值 1e-5，余弦终值 1e-6，保存 500、1,000、best。VLM LoRA rank 16、alpha 32、dropout 0.05，动作专家同时更新。每 500 步评估 V4 真机和仿真离线验证损失，best 按真机 RTC 损失。最后评估 V4 两个测试域。正式比较用固定步数和新的真机摆位，分开报告自主成功、抓起和接管率。
- 从数字断点恢复时追加 `--resume`。父权重、归一化、清单、标注摘要和采样配方必须匹配。按步数恢复采样顺序，图像扰动等随机状态不保证逐比特复现。新实验使用新名称，避免覆盖。
- 这四组比较的是引入整套真机交互方法的收益。若要单独归因于优势条件，另做同一真机数据预算的纯成功示范微调对照。

## 5. 推理与复现测试

使用保存时的配置名加载。recap 和 joint 的默认条件为正，客户端发送原始任务指令即可。加载时检查 `sources.json`。模型输出 50×7。独立价值模型只在离线标注时使用。

```python
from openpi.training.config import get_config
from openpi.policies.policy_config import create_trained_policy

cfg = get_config("pi05_ur10e_yellow_v5_joint")
policy = create_trained_policy(cfg, checkpoint_dir, rtc_mode="v2", rtc_denoise_steps=10)
```

以下测试只写临时目录，不接机器人，不需要真实权重。缩小版计算图测试使用仓库的 Transformers 替换文件及原 tokenizer。

```bash
python -m unittest -v examples.ur10e_recap.test_pipeline
python -m examples.ur10e_recap.test_small_pi05
torchrun --master-addr 127.0.0.1 --master-port 29641 --nproc-per-node 2 examples/ur10e_recap/test_ddp.py
```
