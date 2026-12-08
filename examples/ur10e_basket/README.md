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

输入为双路 RGB、UR 基坐标系下的实测 TCP 位姿和夹爪开合度。Stage 1 使用训练配置中的提示词和 TCP 旋转向量分支，旧导出沿用原来的输入处理和顶层 `norm_stats.json`。策略输出为基坐标系下的**绝对** TCP XYZ（米）、旋转向量（弧度）和夹爪开合度（+1 开，−1 闭），再通过逆运动学和关节伺服在 30 Hz 下执行。

默认执行 360 帧（12 秒），每 8 帧重新推理。Stage 1 使用训练时的 50 步动作块和状态 token。旧导出可用 `--horizon` 或 `--no-tokenized-state` 对齐各自的训练设置。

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

## 回放一条录制

回放将记录中控制器反馈的目标 TCP 和夹爪指令送入同一套模拟控制器。

```bash
recording='/media/changan/RTL9210C/pi_recording/training_raw/episode_20261205_203150_428211183'
MUJOCO_GL=egl ./run-python examples/ur10e_basket/run_basket.py \
  --layout training --replay "$recording" \
  --out "examples/ur10e_basket/runs/replay-training-$(date +%Y%m%d-%H%M%S)"
```

迁移到其他机器时，先按仓库 README 安装 OpenPI，并按插槽场景 README 安装 MuJoCo 3.5.0。场景 Python 需要能导入 OpenPI 及其依赖，并安装 `opencv-python`、`av` 和 `scipy`。PyTorch 推理还需要按仓库 README 将 `transformers_replace` 应用到场景 Python 使用的 Transformers 4.53.2 包。
