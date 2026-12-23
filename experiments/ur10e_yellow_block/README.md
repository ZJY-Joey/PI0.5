# π0.5 · UR10e 黄块入槽

主线包含 [8 个黄块预设](../../src/openpi/training/configs/ur10e/yellow_block/)。完成[安装](../../README.md#安装与检查)后，从仓库根目录列出配置或查看训练参数。

```bash
python -m experiments.ur10e_yellow_block list
python -m experiments.ur10e_yellow_block train pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base --help
```

## 选择数据与权重

| 配置系列（省略 `pi05_ur10e_`） | 数量 | 复现条件 |
| --- | ---: | --- |
| `yellow_block_slot1_*` 中不带 `rtc_52_12_12` 的三项 | 3 | 早期单槽数据。接续 LoRA 使用 `_all/train`，不运行定期验证。以[预设表](../../README.md#主线预设速查)中的数据路径为准 |
| `yellow_block_slot1_rtc_52_12_12_*` | 3 | 共用 52 条训练、12 条验证、12 条测试轨迹。可从基座训练动作专家、从动作专家接续 LoRA 或从基座联合训练 |
| `yellow_v3_sim`、`yellow_v3_mix` | 2 | 分别需要已准备好的 `yellow_v3_sim` 和 `yellow_v3_mix` 数据，各训练 11,000 步。主线使用通用加载器 |

## 从采集回合导出 RTC 划分

已有同版本 LeRobot 数据时跳过本步。将 `RAW` 指向含 `episode_*` 的[原始回合目录](../../examples/ur10e_capture/README.md)，将 `HF_LEROBOT_HOME` 指向数据集父目录。输出目录必须尚未存在。

```bash
python examples/ur10e_yellow_block/prepare_rtc.py \
  --raw "$RAW" --output "$HF_LEROBOT_HOME/ur10e_yellow_block_slot_20261210_rtc_52_12_12"
```

[导出程序](../../examples/ur10e_yellow_block/prepare_rtc.py)按[原始划分代码](https://github.com/ZJY-Joey/PI0.5/blob/b6f4c984c833a2bfceaed46f36d6fc259e005404/examples/ur10e_vegetable/prepare_yellow_block.py)的顺序检查 READY、任务和物体、回合结果、导出资格、验证记录、帧率与长度。它要求恰好 76 条合格轨迹，按目录名排序并用预设种子抽取两个留出集。复现时还需比较 `episode_manifest.json` 中的回合标识，同样的数量和种子无法保证原始示范相同。

[共用写入器](../../src/openpi/training/ur10e_export.py)校验双相机帧摘要，写入逐回合 Parquet、各划分的元数据和有效窗口。任务指令取自单槽预设。检查 `summary.json` 与 `COMPLETE` 后再计算训练集统计量。

## 从基座联合训练

准备稠密的 `$PI05_BASE/model.safetensors` 后执行。该配置默认训练 4,000 步，每 500 步验证，在 2,000、3,000 和 4,000 步保存可续训的检查点。

```bash
cfg=pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base
python -m experiments.ur10e_yellow_block stats "$cfg"
python -m experiments.ur10e_yellow_block train "$cfg" --exp-name slot-rtc-01 \
  --pytorch-weight-path "$PI05_BASE" --no-wandb-enabled
```

## 仿真与归档

[插槽场景和工位回放](../../examples/ur10e_slot/README.md)包含独立的几何检查与 π₀.₅ Base 示例。复现带分域加权的 V3 Mix、V4、V5、RECAP 或 full76/full200 时先查[版本对照](../../README.md#按版本复现实验)。上面的导出命令仅适用于单槽 RTC 的 52/12/12 划分。
