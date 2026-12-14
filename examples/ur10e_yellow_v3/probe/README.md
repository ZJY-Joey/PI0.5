# 黄块 V3 动作对照

用于检验已有权重是否会随双相机中的黄块和第一格移动。不会连接机械臂。固定 4 条原版 V3 验证轨迹作为参考，另取 12 条真机验证记录的 3 个时刻。结果用于选模和定位问题，测试集仍独立保留。

## 生成输入

在原版 V3 数据目录（含 cal.json、sim/1000.npz 至 1003.npz）设置 SCRIPTS 为本分支 examples/ur10e_yellow_v3 的绝对路径，用 Bash 执行以下命令。不要换成 V3.1 的同编号轨迹，二者阶段定义不同。

```bash
source "$SCRIPTS/sim.env"
python "$SCRIPTS/probe/render_pairs.py" . pairs.npz
```

- 初始视角保持机械臂和槽盒不动，把竖立方块放在 X = −736 mm，Y 分别为 +150、+270、−200 mm。最后一个点位于外部画面右侧，超出旧训练分布。输入不含 RTC 前缀。
- 搬运结束前约 0.3 秒保持机械臂、抓取状态和方块不动，仅沿基座 X 或 Y 改变槽盒坐标。分别施加 ±10 mm 和 ±一格的偏移，前者一对相差 20 mm，后者相差两格。仍使用原轨迹相同的前 5 帧动作做 RTC 条件。
- 只渲染该时刻的双路观察，没有从改变后的场景继续执行动作。不会用改动前的专家动作作为改动后场景的正确答案。

## 预测和统计

将 pairs.npz 放到 MYK 独立目录。设置 PAIRS、CHECKPOINT_A、CHECKPOINT_B 为绝对路径。使用 V3.1 工作树和已准备的真机缓存。若使用原 V3 的验证缓存，先将 YELLOW_CACHE 指向对应目录。每个检查点需要自己的 assets 和 model.safetensors。输出按 sim 或 mix 和检查点目录名区分，同名检查点请分开存放。

```bash
source openpi/examples/ur10e_yellow_v3/remote.env
export CUDA_VISIBLE_DEVICES=''
python "$YELLOW_SCRIPTS/probe/predict.py" "$PAIRS" predictions "$CHECKPOINT_A" "$CHECKPOINT_B"
python "$YELLOW_SCRIPTS/probe/score.py" metrics.csv predictions/*.npz
```

每个场景使用相同的初始噪声做成对比较，10 步去噪，输出 50 帧绝对 TCP。真机观察来自首帧、首次夹爪开合状态小于 0.2 前 25 帧、最后一次小于 0.2 前 30 帧。后两者固定 5 帧 RTC 条件。只使用完整的 50 帧窗口。

CSV 的 step 是从 1 开始的预测帧。right_dy_mm 小于零表示 TCP 相对起点向右。start_120mm 是在原分布内将黄块 Y 增加 120 mm 后，预测 Y 的变化。tray_x 和 tray_y 列表示槽盒正向和负向偏移两次预测的同轴差。xy_mm 和 z_bias_mm 是与人工动作的平面距离和高度差，不代表黄块与槽心的真实距离。单段预测无法评估后续重规划，也不能用于直接推断插入成功率。

可在 predict.py 命令中加入 `--probe-rz`，只在 real_slot 回放时把 RTC 前 5 帧动作中归一化后的旋转向量第 3 分量限制在 [−1, 1]。输出追加 `-rz` 后缀。该分量不是偏航角。此干预用于检查人工轨迹对离线评分的影响，不改动训练、标定或部署。比较时保证模型权重、状态、图像、推理噪声及其他前缀维度相同。
