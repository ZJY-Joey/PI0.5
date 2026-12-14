# 黄块 V4 单块插入第一格（仿真数据与真机权重优化）

本版本在 V3.1 基础上升级为 V4，保持现有双相机（固定 D435i + 腕部 D435，224×168 补边至 224×224）与 7 维绝对 TCP + 夹爪动作接口不变，真机推理端可直接替换权重。

## V4 核心改动

1. **槽盒位姿范围扩大至 `±70 mm / ±10°`**：标称中心不变，训练集按 `±17.5 mm`（200 条）、`±35 mm`（200 条）、`±70 mm`（600 条）分档采样，验证/测试各 50 条均采用满范围 `±70 mm / ±10°`。
2. **夹爪闭合节奏对齐真机**：抓取低位 `close` 阶段由 22 帧扩至 **34 帧（1.15 s）**（3 帧低位稳住 + 21 帧平滑闭爪 + 10 帧满力稳住后再抬），目标闭合指令对齐真机中位 **`-0.90`**（范围 `-0.85 ~ -0.95`）。
3. **紫框核心区加密 + 全桌面覆盖**：`NEAR` 扩至 `X: [-875, -550] mm, Y: [+115, +310] mm`（50% 采样占比，其余 50% 覆盖 `WIDE` 全桌面），黄块朝向 0°–180° 全角度均匀分布。
4. **200 对（400 条）同机械臂状态、不同槽盒位置的反事实配对示范**：`i = 0..399` 中每对 `(2p, 2p+1)` 共享完全一致的黄块位姿、抓取偏心/倾角、摩擦与起抬前轨迹（`state`/`actions` 差异 `0.00`），仅槽盒中心相差 `≥50 mm` 或转角差 `≥6°`。
5. **真机 52 条权重进一步优化**：`prepare.py` 将 `idle` 降至 `0.05`、收紧 `search` 试探判定并降至 `0.1`，同时将非抓取/放手窗口的无效夹爪开合抖动压至 `0.05`。

## 本地生成与强审计

```bash
scripts="$PWD/examples/ur10e_yellow_v4"
mkdir -p ../v4 && cd ../v4
source "$scripts/sim.env"
python "$scripts/generate.py"
python "$scripts/batch.py" 0 3 &
python "$scripts/batch.py" 1 3 &
python "$scripts/batch.py" 2 3 &
wait
python "$scripts/check_scene.py"
python "$scripts/audit.py"
python "$scripts/verify.py"
```

## MYK 数据缓存与预检（不启动训练）

```bash
cd /mnt/data/nas/B_zone_nas/mayukai/jiayi/pi05_ur10e_vegetable/runs/yellow_block_v4
source openpi/examples/ur10e_yellow_v4/remote.env
python -u "$YELLOW_SCRIPTS/prepare.py" > prepare.log 2>&1
CUDA_VISIBLE_DEVICES='' python "$YELLOW_SCRIPTS/smoke.py"
bash "$YELLOW_SCRIPTS/check.sh" > preflight.log 2>&1
```
