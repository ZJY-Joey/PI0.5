# UR10e 青菜放篮仿真

场景参考用户照片和 `pi_recording/training_raw` 的固定相机、腕部相机画面。机械臂沿用同仓库插槽场景的 UR10e 模型，夹爪采用原 GELLO 工作台的 Robotiq 2F-85 和两套指尖 CAD 网格。桌面为灰色网格布，目标为一棵青菜，白篮两端有提手孔，桌面无定位 Tag。

| 布置 | 道具 |
| --- | --- |
| `photo`（默认） | 参考照片中侧放的青菜、白篮和苹果 |
| `training` | 参照首条录制摆放青菜和白篮 |
| `apple` | 在 `training` 布置中加入苹果作为干扰物 |

尺寸、道具位姿、台面高度、相机外参、指尖安装偏移和抓取摩擦为照片与遥测估计。两路成像采用录制的 640 × 480 分辨率与 RealSense 内参。青菜以刚性物体和简化的碰撞体近似，篮和桌为固定物体。

## 查看场景

以下命令在 OpenPI 仓库根目录执行。当前机器复用插槽仿真的 MuJoCo 3.5.0 环境。

本机使用已经安装 MuJoCo 3.5.0 和 OpenPI PyTorch 补丁的虚拟环境。

```bash
export UV_PROJECT_ENVIRONMENT=/home/changan/code/PI0.5/examples/ur10e_slot/.venv
```

```bash
./run-python examples/ur10e_basket/run_basket.py --viewer
```

将 `--viewer` 换成 `--out examples/ur10e_basket/runs/preview` 可导出三张初始画面。在无窗口环境用 `MUJOCO_GL=egl`。

## 启动时随机摆位

每次启动生成一个场景。打开窗口时用 `--viewer --stage 3`，测权重时将原命令中的 `--layout photo` 换成 `--stage 3`。

| 参数 | 每次启动的摆法 |
| --- | --- |
| `--stage 1` | 篮子固定，青菜位置固定，青菜平面朝向在录制参考姿态的 ±15° 内随机变化 |
| `--stage 2` | 篮子固定，青菜位置和平面朝向随机变化 |
| `--stage 3` | 加入苹果，青菜、篮子和苹果的位置和平面朝向均随机变化 |

启动时打印摆位种子，预览导出到 `scene.json`，权重测试记录在 `result.json`。用相同的阶段和 `--scene-seed 42` 可以复用同一摆位。预测噪声仍由 `--seed` 控制。

## 测试微调权重

```bash
weights='/media/changan/RTL9210C/pi0.5微调权重'
MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
./run-python examples/ur10e_basket/run_basket.py \
  --checkpoint "$weights/full" --layout photo \
  --out "examples/ur10e_basket/runs/full-photo-$(date +%Y%m%d-%H%M%S)"
```

将 `full` 换成旧的 `action_expert` 或 `lora_qv` 导出目录，可以测对应的旧权重。评测[新 Stage 1 权重](../../experiments/ur10e_vegetable/README.md#第一阶段固定布局-action-expert)时，将 `--checkpoint` 指向具体步数目录，例如 `<stage1_checkpoints>/pi05_ur10e_vegetable_stage1_action_expert/stage1-50/2000`，并使用 `--stage 1 --scene-seed 42` 测固定位置场景。脚本自动用 Stage 1 训练配置和 checkpoint 自带的 `assets/vegetable_stage1_50/train/norm_stats.json` 加载策略。每轮使用新的输出目录。

输入为双路 RGB、UR 基坐标系下的实测 TCP 位姿和夹爪开合度。Stage 1 使用训练配置中的提示词和 TCP 旋转向量分支，旧导出使用训练提示词 `Place the vegetable in the basket.`、对齐到训练分支的 TCP 旋转向量和顶层 `norm_stats.json` 做分位数归一化与反归一化。策略输出为基坐标系下的**绝对** TCP XYZ（米）、旋转向量（弧度）和夹爪开合度（+1 开，−1 闭），再通过逆运动学和关节伺服在 30 Hz 下执行。

默认执行 360 帧（12 秒），每 4 帧重新推理，可用 `--chunk` 调整执行步数。Stage 1 使用训练时的 50 步动作块和状态 token。旧导出默认预测 10 步，可用 `--horizon` 或 `--no-tokenized-state` 对齐各自的训练设置。

- `rollout.mp4` 左侧为固定相机，右侧为腕部相机。
- `trace.npz` 包含状态、动作块、执行动作、伺服目标、IK 残差和接触轨迹。
- `result.json` 的 `lifted_while_grasped` 表示连续三帧双指接触且青菜离桌至少 10 mm。 `placed_successfully` 要求青菜已脱离夹爪、落在篮底并在末尾至少稳定 15 帧（0.5 秒）。判定只跟踪青菜。

## 批量比较四个模型

```bash
weights='/media/changan/RTL9210C/pi0.5微调权重'
out="examples/ur10e_basket/runs/benchmark-$(date +%Y%m%d-%H%M%S)"
MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=4 \
./run-python examples/ur10e_basket/benchmark_basket.py \
  --weights "$weights" --out "$out"
```

默认每阶段随机生成 50 个场景。`full`、`action_expert`、`lora_qv` 和 `pi05_base` 使用相同的摆位种子与推理噪声种子，共 600 轮。π0.5 Base 通过本地 JAX checkpoint 加载，并使用 `full/norm_stats.json` 接入同一套篮子任务接口，作为零样本基线。可用 `--base` 指定其他本地 Base checkpoint。

要在批量评测中使用新训练的 Stage 1 权重，用 `--action-expert-checkpoint <步数目录>` 指定 `action_expert` 的 checkpoint。

`protocol.json` 记录运行参数和每轮种子。每轮写入 `result.json` 与 `trace.npz`。每阶段保留第一轮视频，`--videos-per-stage` 可调整。`summary.csv` 随进度更新，分别汇总抓起和放入篮子的计数及比例。用相同参数和输出目录重新运行即可继续未完成的轮次。

## UR10e 真机 RTC 推理（V2 默认 / 兼容 V1）

从零启动时可用一个命令打开四窗格并启动相机、模型和 backend（默认启用 **V2 RTC** 并加载 `pi05_ur10e_vegetable_all157_action_expert_rtc` 的 `20000` 步权重，默认单轮最大执行 `900` 步 ≈ 30 s）：

```bash
cd /media/changan/RTL9210C/VLA/pi05/openpi
# V2 RTC（训练时前缀条件 + 延迟自适应，默认 20000 步）
./examples/ur10e_basket/start_tmux.sh
./examples/ur10e_basket/start_tmux.sh --step 10000
./examples/ur10e_basket/start_tmux.sh --step 15000
./examples/ur10e_basket/start_tmux.sh --step 20000

# V1 RTC（推理时梯度引导，兼容 Stage 1 权重）
./examples/ur10e_basket/start_tmux.sh --rtc-version v1
```

在「回位与推理确认」窗格先按 Enter 回位，回位成功后再按 Enter 开始 RTC 推理和下发。按 Ctrl+C 停止当前窗格的进程。程序退出后，输入 `restart` 即可重启该窗格（保留当前选定的 RTC 版本、权重与步数上限）。再次运行启动器会进入同一个会话；如需切换版本或权重，先执行 `tmux kill-session -t pi05-ur10e` 再重新启动。

手动启动时，保持双相机服务运行。在模型窗口用 OpenPI 的 `serve_policy.py` 加载 checkpoint（模型预测 50 步，客户端默认执行前 20 步）：

```bash
cd /media/changan/RTL9210C/VLA/pi05/openpi
export UV_PROJECT_ENVIRONMENT=/home/changan/code/PI0.5/examples/ur10e_slot/.venv
# V2 RTC（默认 --rtc-version v2）
TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 ./run-python scripts/serve_policy.py --port 8765 --rtc --rtc-version v2 \
  policy:checkpoint \
  --policy.config=pi05_ur10e_vegetable_all157_action_expert_rtc \
  --policy.dir='/media/changan/RTL9210C/pi0.5微调权重/pi05-all157-rtc-action-expert-20261209T155326Z/20000'

# V1 RTC（推理时梯度引导）
TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 ./run-python scripts/serve_policy.py --port 8765 --rtc --rtc-version v1 \
  policy:checkpoint \
  --policy.config=pi05_ur10e_vegetable_stage1_action_expert \
  --policy.dir='/media/changan/RTL9210C/pi0.5微调权重/pi05-stage1-action-expert-20261208T153205Z/5000'
```

用 `curl -fsS http://127.0.0.1:8765/healthz` 确认服务返回 `OK`。在已加载 ROS 2 和 `fast` 的终端启动原有采集 backend：

```bash
cd /media/changan/RTL9210C/VLA/pi05/openpi/examples/ur10e_capture
./start_ur10e_backend.sh
```

保持 backend 运行，并停止 GELLO 输入发布。在另一个同样加载了 ROS 2 和 `fast` 的交互终端运行客户端（客户端会自动读取服务端广播的 `rtc_mode` 切换 V2 / V1 逻辑）：

```bash
cd /media/changan/RTL9210C/VLA/pi05/openpi
export PYTHONPATH="$PWD/.venv/ur10e-client-deps:$PWD/src:$PWD/packages/openpi-client/src:/home/changan/code/teleopration-gello:/home/changan/code/teleopration-gello/robots/ur10e_rtde${PYTHONPATH:+:$PYTHONPATH}"
python examples/ur10e_basket/manual_chunk_ur10e.py robot --direct --rtc --init-first --max-steps 900
```

`--init-first` 先调用原来的初始化程序。第一次按 Enter 确认打开夹爪并回位，回位成功后再按一次 Enter 才开始本轮推理和下发。按 Ctrl+C 取消。也可以单独运行 `./examples/ur10e_capture/init.sh` 回位，再运行客户端并省略 `--init-first`。

直接模式下，OpenPI 每次预测 50 个点，采集 backend 按 30 Hz 执行每组 20 个点，单轮默认最大执行 900 步（约 30 s，可通过 `--max-steps N` 调整，设为 `0` 表示不限制），到达上限后自动平缓停机。当前组还在执行时客户端会预取下一组。新预测没及时到达、观测过期或客户端断流时，backend 停止伺服。按 Ctrl+C 停止。可用 `--workspace XMIN XMAX YMIN YMAX ZMIN ZMAX` 指定额外工作区。

### RTC 异步换组（V2 与 V1）

- **V2 RTC（训练时前缀条件，arXiv:2512.05964，默认）**：首块按 `d=0` 无前缀去噪；后续预取块由客户端根据最近 5 次端到端推理延迟的滑动最大值（快升慢降）加 `+2` 步安全裕量，在 `[4, min(rtc_training_max_delay=15, 20)]` 范围内自动决定提前步数 `d`，backend 在本组剩余 `d` 步时携带已承诺执行的动作前缀触发异步推理；服务端使用 checkpoint 自带 `norm_stats.json` 归一化前 `d` 步并以 `prefix_actions` + `prefix_delay=d` 固定为干净前缀（per-token 时间步 `t_i=0`），对其余步执行 6 步去噪（无需反向传播）。
- **V1 RTC（推理时梯度引导，Black et al. 2025）**：适用于未做训练时 RTC 的 PyTorch π0.5 权重（如 Stage 1）。默认提前 10 步触发预取，服务端在 6 步去噪过程中利用完整重叠前缀和衰减权重（`--rtc-prefix-attention-schedule exp|linear`）对速度场做梯度修正。

RTC 默认使用 6 个去噪积分步，可用服务器的 `--rtc-denoise-steps` 调整。每次预测 50 个动作目标，每组执行 20 步，换组时新组跳过已承诺由旧组执行的前 `d` 个点。预测迟到或切换时序不匹配时，backend 停止伺服。服务端和客户端都需显式开启 RTC。

### MuJoCo 真机预览

使用同一个 OpenPI 服务。客户端去掉 `--direct` 即可打开预览窗口，显示当前机械臂和预测的动作前缀。可用 `--execute-steps 4` 只看前 4 步。如需使用预览窗口的旧执行模式，先退出采集 backend，再加 `--execute` 并按一次空格。日常部署使用上述直接模式。按 Esc 或 Ctrl+C 停止。动作通过原有的单步平移、旋转和工作区检查。若要逐组确认，加 `--confirm-each-chunk`。用 `--no-mujoco` 可关闭 3D 窗口。

## 回放一条录制

回放将记录中控制器反馈的目标 TCP 和夹爪指令送入同一套模拟控制器。

```bash
recording='/media/changan/RTL9210C/pi_recording/training_raw/episode_20261205_203150_428211183'
MUJOCO_GL=egl ./run-python examples/ur10e_basket/run_basket.py \
  --layout training --replay "$recording" \
  --out "examples/ur10e_basket/runs/replay-training-$(date +%Y%m%d-%H%M%S)"
```

迁移到其他机器时，先按仓库 README 安装 OpenPI，并按插槽场景 README 安装 MuJoCo 3.5.0。场景 Python 需要能导入 OpenPI 及其依赖，并安装 `opencv-python`、`av` 和 `scipy`。PyTorch 推理还需要按仓库 README 将 `transformers_replace` 应用到场景 Python 使用的 Transformers 4.53.2 包。
