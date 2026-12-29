# UR10e 抓黄块 · RL Token Stage 2

服务端运行冻结 π0.5、Stage 1 编码器和轻量 TD3+BC。采集端只在后端确认整块执行后上报，人工给出回合标签。现有 `manual_chunk_ur10e.py` 仍可连同一服务做推理，它没有发送执行确认和训练标签。在线训练请用下方 `rollout`。

## 四窗格一键启动（`start_rlt_tmux.sh`）

在真机电脑的仓库根目录运行。沿用下文「上机准备」的同路线 `RLT_DIR`、`VLA_DIR` 和独占外盘 `RUN_DIR`，先导出这三个变量。已预填时再 `export DEMO_BUFFER="$RUN_DIR/demo_buffer.npz"`，无示范时 `unset DEMO_BUFFER`。也可用同名小写参数 `--rlt-dir`、`--vla-dir`、`--run-dir`、`--demo-buffer`。模型环境用 `UV_PROJECT_ENVIRONMENT` 和 `OPENPI_DATA_HOME`，机器人端用 ROS Humble、Miniforge 的 `fast` 环境和 `TELEOP_ROOT`，可覆盖 `PI05_ROS_SETUP`、`PI05_CONDA_SH`。

```bash
start=./examples/ur10e_slot/start_rlt_tmux.sh
export RLT_DIR VLA_DIR RUN_DIR
"$start" --print-plan
"$start" --check

# 以下启动方式每次只选一条。先核实设备地址、工具 TCP 工作区六个边界及现场急停。
robot=(--robot-ip "${ROBOT_IP:?}" --workspace "${XMIN:?}" "${XMAX:?}" "${YMIN:?}" "${YMAX:?}" "${ZMIN:?}" "${ZMAX:?}")
"$start" "${robot[@]}"                  # 新建在线训练
"$start" "${robot[@]}" --resume         # 同配置、同示范续训
"$start" "${robot[@]}" --eval-rtc       # 固定快照做 V2 评估

# 在另一终端的仓库根目录执行
./examples/ur10e_slot/start_rlt_tmux.sh --quit
```

- `--print-plan` 只打印命令。`--check` 可叠加 `--resume [PATH]` 或 `--eval-rtc [--actor-weights PATH]`，检查依赖、文件、契约、磁盘和会话冲突，不创建运行目录、不加载模型、不连接设备。两种模式默认读 `$RUN_DIR/checkpoints/latest.pt`。只选可信快照。默认 C=10，C=20 时各步统一加 `--chunk-length 20`。
- 独立会话 `ur10e_rlt_slot` 的左上为双相机 8023，左下为唯一 ROS 后端，右上为策略 8765 和[实时看板](http://127.0.0.1:8090/)，右下为交互端。原 `start_tmux.sh` 保持独立，旧会话或端口占用时拒绝启动。启动前人工停妥其他控制程序和 GELLO 输入。可加 `--detach`，再用 `tmux attach -t =ur10e_rlt_slot` 进入。
- 会话默认启用鼠标，交互窗格直连本机策略服务。启动前确认当前控制柜专用于本次测试。示教器为 STOPPED 但控制柜仍报告运行时，左下会检查远程模式、机械臂静止反馈和本机控制连接，再自动发送 `stop`。若检查异常则取消启动。只有确认程序已停止才会继续原有自检，回位与下发仍由右下窗格分别确认。
- 默认训练采用 `episode_barrier`，块内 30 Hz、块间停稳。每轮按提示确认回位，`init.sh` 成功后再按 Enter 下发。s/f 打标、d 作废、Space 切换键盘微调、Esc 中止。未接入 GELLO 实时接管。评估用固定黄块指令和匹配的执行步数，目标 30 Hz，Space 暂停、r 回位。训练目录只读，评估配置和看板日志写入同级独立 `<运行目录名>-rtc-eval-<随机标识>`，不启用 Learner 或写回放。
- 退出前先完成打标并等待更新结束。`--quit` 仅处理本工作树创建的专属会话，先停客户端和后端，再通知模型退出。训练时检查 `latest.pt` 已更新，无法确认则保留会话供排查。软件退出不能替代现场急停。

## RTC V2 连续在线训练

新建独立的 RUN_DIR，沿用同路线的 RLT_DIR、VLA_DIR 和上面的 robot 参数。未加 --train-rtc 时仍用原来的块间停稳模式。按键保持不变。

```bash
"$start" --train-rtc --check
"$start" --train-rtc "${robot[@]}"
# 续训同一目录，保持相同的演示数据、执行步数和限制配置
"$start" --train-rtc --resume "${robot[@]}"
```

- 30 Hz 下，每块剩 6 步时获取当前双相机观测和机械臂状态，以已承诺的 6 步作为 V2 前缀，提前约 200 ms 异步推理。仅在约定的块边界切换。未按时收到下一块、观测过期、回执或前缀不匹配会停止并舍弃该轮。
- 每块只训练实际确认的 C 个新目标。Critic 额外读取待执行前缀，折扣按两次决策间隔计算。空格切换键盘微调或打标时取消排队的下一块，等当前块完成并确认停稳。Esc 中止时不等待块结束。
- 基座和编码器保持冻结，TD3+BC 仍按回合更新。原示范视为没有待执行前缀。连续模式和停稳模式的训练目录、Critic 和续训快照分开，均可用 --eval-rtc 评估 Actor。
- RTC 预取时，后端返回上一条已接受的 TCP 指令。客户端核对其与当前块一致，再分别检查实测位置到上一指令的跟随误差、指令间的单步变化。模型和回放仍使用实测状态。超过限幅会停止本轮并丢弃未完成数据，回到人工确认，不自动回位。客户端、模型服务和后端需同步更新。
- 训练服务端和 rollout 客户端必须同时传 --train-rtc，启动器会自动传入。首次使用需确认左下 UR 后端已加载本版本。--check 不启动硬件。

## 离线验收

在仓库根目录，使用 Linux、Python 3.11、Torch、NumPy、PyYAML、websockets ≥ 14、msgpack 和 typing_extensions。验证脚本用匿名内存文件装载真实尺寸编码器，以模拟摘要替换测试基座和统计文件的固定摘要。只连接本机临时 WebSocket 端口，输出 JSON，任一断言失败即退出。临时目录所在分区需有至少 10 GiB 余量。

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/packages/openpi-client/src:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES="" python scripts/rlt_stage2_verify_mock.py
```

用 `CUDA_VISIBLE_DEVICES="" pytest -q tests/test_rlt_stage2*.py` 运行上述八项门禁和看板集成测试。`python scripts/verify_rlt_stage2_mock.py` 是扩展验收入口，复用上述八项门禁并增加本地、真实回环 WebSocket 和非零 Actor 回退测试。当前服务和训练入口为 `scripts/rlt_stage2_actor.py`、`scripts/rlt_stage2_learner.py`。

## 看板与回放

仓库根目录运行下列命令即可离线演示。只需 Python 3.11、NumPy、PyYAML、websockets ≥ 14。移除 `--open` 可手动访问 `http://127.0.0.1:8090/`。模拟数据覆盖 20 个回合和 5 个版本，复制命令按钮在模拟模式禁用。可加 `--save demo.jsonl` 写入新文件。

```bash
python scripts/rlt_stage2_viz_replay.py --demo --open
```

完成下文的上机准备与预填后，用以下命令替代第二步。第三步仍由采集端独立执行。看板默认关闭，端口冲突时记录错误并继续训练。双进程时 Actor 加 `--async-learner --viz-port 8090`，独立 Learner 加 `--viz-export`，训练指标随共享盘权重在 Actor 切换版本时到达。

```bash
python scripts/rlt_stage2_actor.py --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --run-dir "$RUN_DIR" --demo-buffer "$RUN_DIR/demo_buffer.npz" --viz-port 8090
# 在另一个端口读取启动回放时已有的日志，运行中的训练也可复盘
python scripts/rlt_stage2_viz_replay.py "$RUN_DIR/viz_telemetry.jsonl" --port 8091 --open
```

- 服务只读，无鉴权。默认 `--viz-host 127.0.0.1`，建议走可信端口转发。可用 `--viz-log` 指定同一运行专用的 JSONL。只回放可信日志，复制命令后核实路径，停止旧服务再加载所选策略。页面不会发出机器人控制请求。
- 左键旋转，右键平移，滚轮或 `+` / `-` 缩放。「重置视角」恢复 Iso、倍率和平移。「放大 / 全屏」铺满浏览器视窗，再点或按 Esc 还原。点击右下轨迹窗展开或收起，展开时 Esc 优先收起轨迹窗。网格标注同视角正交投影的毫米间距，箭头倍率只作用于 Δ。探针中青色为冻结 VLA，紫虚线为上版，绿色为所选版。
- 优先用观测 `joints` 或 `joint_positions`（6 轴弧度）做 Joint FK。只有法兰位姿时用近似 EEF Visual IK，有关节信息时虚影选取接近实测的构型。超出可达域的视觉逆解只将模型限制在可达范围内，轨迹保留原始坐标。未配置工作区时显示示意边界。预测姿态和视觉逆解仅供观察。
- 每个 `step` 对应一次策略推理，尾迹连接实测块边界，未来 C 步为物理空间的 VLA、原始提议、护栏后指令。接管、取消和中止时预测不代表实际执行。红色提示显示全 H 检查的峰值步长和转角，回退显示 VLA，中止显示保持。Guard Clip % 按版本统计触发回退或中止的推理占比。原始控制与安全检查保持独立。
- 版本按更新步标识，`update` 对应生成该版的梯度更新。双 Q 误差为各头均方差，BC 为未加权锚点误差，仅在更新 Actor 时记入。位移和姿态为护栏后相对 VLA 的逐点范数均值。每个 `episode` 取人工提交的回合标签，接管和混合版本回合仅展示，不计自主成功率。按自主成功率、平均 Q 从高到低，再按护栏率、Critic 均方差的标准差从低到高推荐可加载版本。样本少时请先核实回合数并独立评估。
- 首个可记录、非接管的块固定为探针，`--critical-only` 可用 c 选取难例起点。仅保存 token、归一化状态、参考动作和实测状态到 `viz_weights/probe.npz`。各版 `viz_weights/actor_*.pt` 保存 Actor、Critic 和本段指标，随版本增长，需预留磁盘。回合边界保存快照，后台 CPU 无噪声前向，`probe_diff` 比较原始残差和原始 Actor 动作的平均 Q，基线与自身比较。点击表格行查看当前版和上一版，紫虚线为上版。
- 控制端只入队。后台聚合并落盘，队列满时丢弃最老事件。实时重连补最近 4096 条普通事件及各版探针和全程汇总，慢客户端也可能缺帧。回放整份 JSONL 加载到内存，末尾未写完的行跳过，`leaderboard` 从原始事件重建。页面资源均内嵌，无 CDN。

### UR10e 轻量模型的依据

参数来自 `real2sim2real` 提交 `587be250` 的 `experiments/ur10e_insertion/station/`。看板内联几何生成与 CPU 深度缓冲，实体、冻结 VLA 和最终目标共用一套模型，每层先消除自身遮挡再合成。

| 仿真文件 | 看板使用的尺寸和约定 |
| --- | --- |
| `manifests/chain.json`、`code/r2s2r/tasks/ur10e_insertion/kinematics.py` | 按 USD 关节变换顺序换算到基座系。肩高 180.7 mm，肩到肘、肘到腕沿局部 X 分别为 −612.7、−571.55 mm。肩与肘关节原点无额外侧移，腕 1 沿局部 Z 偏 174.15 mm，腕 2、3 分别沿各自父系 Y 偏 −119.85、+116.55 mm。 |
| `assets/config/drives.json`、`registration.json`、`code/geometry.py` | 桌面系底座位置 (186.4, 504, −2) mm，绕 Z 约 179.63°，安装孔分布半径 86 mm。看板保留基座系遥测，将桌面反变换至基座系。 |
| `assets/config/layout.json`、`manifests/chain.json` | Robotiq 2F-85 安装板 5.8 mm、隔环 11 mm。外连杆局部偏移 (±37.157, 0, 43.422) mm，指垫包围盒约 23 × 31 × 35.47 mm，安装后净开口 0–83.5 mm。显示时将夹爪值 0–1 映射到闭合至张开角度，仿真实机配置仅发开关指令。 |

外置高模 `hardware.usdc` 和 Xacro 只在 `external.sha256` 中列出。轴系以关节清单为准，圆柱壳体、管径、上臂和前臂管中心沿平行关节轴的 170 / 40 mm 侧移、2 × 1.4 m 示意台面为视觉近似。忽略线束、相机和纹理，指垫以包围盒代替接触网格。此模型不能用于碰撞检测、标定或控制。

## 上机准备

- 两端均在仓库根目录设置上述 `PYTHONPATH`。模型端用现有 OpenPI PyTorch 环境，确认 `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model` 存在。采集端使用含 ROS 2、相机服务客户端、SciPy、Pillow、PyYAML、NumPy 和 openpi-client 的环境。主机分离时用受信任的端口转发，默认仅监听本机。
- A 选 220 V2 第 6000 步，B 选 RECAP-220 第 100 步。设 `VLA_DIR` 为对应的模型目录、`RLT_DIR` 为同一路线的 Stage 1 导出包目录。启动会核验模型、统计量、分词器、编码器、split 的 SHA-256 和坍缩门禁。切换路线或修改配置请新建运行目录。
- `DATA_220` 指向含 `blocked76.json`、`config.json`、`plan1222.json`、`plan.json` 和两天 LeRobot 数据的根目录。预填校验 124+96 条轨迹及 Stage 1 切分，整套示范按成功处理，含 Stage 1 表征训练的留出轨迹。请另用独立回合评估。
- 设 `RUN_DIR` 为已挂载数据盘上的独占新目录，例如 `/media/zjy/RTL9210C/rlt_stage2_runs/A01`。命令拒绝根分区或余量低于 10 GiB 的目标。每个目录只运行一个写 journal 的服务和一个 Learner。
- 真机前先确认现场急停、工具 TCP、工作区和相机反馈。**真机电脑也要同步到 `devel/rlt-online-rl` 并重启 UR ROS 后端**，确认使用本分支的 `examples/ur10e_capture/ur_capture/ros2_node.py` 与配套客户端。旧后端缺少 `rlt_chunk_v1` 时在握手后直接退出，不发送动作。以下第三步会启动真机客户端，未经现场验证请先只运行前两步和离线验收。

## 上机前第 0 步：10 帧块单步影子体检

在仓库根目录设置前文的 `PYTHONPATH` 和 `DATA_220`，回放环境需有 PyArrow、Pillow。仅用录制观测，无需相机、ROS 或机械臂。先用 `python scripts/shadow_test_rlt_stage2.py --mock` 跑 CPU 合成回合。下列命令每次前移一帧，检查 10 个起点的完整 C=10 窗，尾部不补帧。合并根目录按 1222、1223 顺序从 0 编号，也可传单日 LeRobot 根目录。

**本地回放**默认 CPU，校验 Stage 1 契约及文件摘要。路线 B 非因果 5000 步示例如下。可加 `--actor-path "$RUN_DIR/actor_latest.pt"` 固定已训快照，或加 `--chunk-length 20` 检查 C=20。

```bash
ARCHIVE=/media/zjy/RTL9210C/pi0.5微调权重/抓黄块
RLT_DIR="$ARCHIVE/抓黄块_12.28_RLT-Stage1-冻结RECAP4-220条100_真机回采/5000_非因果CrossAttn"
VLA_DIR="$ARCHIVE/抓黄块_12.24_V2-RECAP-4-同视角-接220条6000_真机回采/100"
python scripts/shadow_test_rlt_stage2.py --dataset-root "$DATA_220" --episode-index 0 --max-frames 10 --stride 1 --chunk-length 10 --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR"
```

**WebSocket 联调**连接已启动的独立 Stage 2 推理服务，推荐 `--mode serve`。只发普通推理请求，不回传执行、训练或保存指令。此模式不加载本地模型，按服务端回退原因和返回动作复查物理安全，无法独立核算归一化残差和相对 VLA 偏差。

```bash
python scripts/shadow_test_rlt_stage2.py --dataset-root "$DATA_220" --episode-index 0 --max-frames 10 --stride 1 --chunk-length 10 --ws-host 127.0.0.1 --ws-port 8765
```

两种模式均可加 `--workspace XMIN XMAX YMIN YMAX ZMIN ZMAX`（法兰，米）和 `--out-json 新文件.json`。前 C 步按录制动作计算位置欧氏距离、相对旋转角和夹爪的 RMSE，全 50 步检查形状、有限性、夹爪范围和护栏。首帧延迟单列，稳态从第二帧起算。PASS 表示检查通过，WARN 表示已安全回退，两者退出码均为 0。FAIL 表示中止或违规，退出码为 1。影子结果不证明真机可执行性。

## 三步启动

1. 模型端离线预填，已有同一契约和 C 的缓存可复用。

```bash
python -m openpi.rlt.stage2.demo_prefill --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --dataset-root "$DATA_220" --out "$RUN_DIR/demo_buffer.npz"
```

2. 模型端启动服务，默认每个回合结束后更新，首轮只跑冻结 VLA。

```bash
python scripts/rlt_stage2_actor.py --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --run-dir "$RUN_DIR" --demo-buffer "$RUN_DIR/demo_buffer.npz" --mode episode_barrier --port 8765
```

3. 启动相机服务和更新后的后端。每轮先按原流程停止 GELLO 输入并完成初始化，确认处于 `waiting_for_leader` 再按 Enter。退出或超时回到 `idle` 后需重新初始化。将 `ROBOT_IP` 设为已核实的控制器地址，六个边界变量以米为单位，限定基座坐标系下的工具 TCP。

```bash
python scripts/rlt_stage2_actor.py rollout --port 8765 --robot-ip "$ROBOT_IP" --workspace "$XMIN" "$XMAX" "$YMIN" "$YMAX" "$ZMIN" "$ZMAX" --execute
```

| 按键 | 作用 |
|---|---|
| Enter / q | 人工复位完成后开启下一轮 / 在回合间退出客户端 |
| s / f | 成功 +1 / 失败 0，结束回合。只有最后有效运动窗带终止标签 |
| c | 从当前块开始记录，清空前段。采集端加 `--critical-only` 时，按 c 前只运行 VLA |
| Space | 在块边界切换接管。默认键盘 i/k、j/l、u/o 分别沿 XYZ 正负方向微调，[ 和 ] 调整夹爪。无输入保持当前姿态 |
| d | 作废整轮，不入库 |
| Esc / Ctrl+C | 中止，先让采集后端停机，再请求保存已确认的训练状态。未标注的半轮丢弃。软件停止不能替代硬件急停 |

- 默认 H=50，C=10。改用 C=20 时预填、服务端和独立 Learner 均加 `--chunk-length 20`。WebSocket 仍返回 `(50,7)`，在线采集用独立 `execute_rlt` 发送 `(C,7)`，整轮共用一次会话。**块内按 30 Hz 下发，块间停稳后再观测、推理，跨块有停顿**。停伺服后须在 2 秒内连续 3 个采样确认停稳，校验完成回执后才记入回放。块间 3 秒内未收到下一块将退出，心跳不会延长等待。末帧和标签确定后释放会话再训练。
- 原直连和 RTC V1/V2 仍用 `execute` 传完整 `(50,7)`。原推理客户端需指定匹配的 `--execute-steps` 和 Stage 1 固定 prompt。Stage 2 的 `--rtc` 用于 V2 评估，在线连续采集用 `--train-rtc`。
- 服务端在法兰物理坐标检查 5 mm、0.05 rad 和偏差 0.25，可另设法兰 `--workspace`。已校验的 VLA 才可回退，`--abort` 改为直接报错。采集端再按工具 TCP 检查，拒绝过期观测。默认采集最多 900 步，超时未打标则作废。起步探索噪声为 0，可显式设 `--exploration-std 0.03`。
- 有预填时默认 10 个有效回合后解锁，可加 `--min-warmup-episodes 5`。不传 `--demo-buffer` 时至少 15 回合且 400 条有效转移。请覆盖成功和失败。解锁时补齐预热期间的更新，每新增一条在线转移更新 Critic 5 次，Actor 每两次更新一次。默认 Demo/Online 各半。完整参数及覆盖项见 `manifest.json`。
- 默认后端只确认整块完成，保留真实的块边界观测。若需要稠密 stride 2，采集端通过 `--env-factory 模块:工厂` 提供 `factory(stack,args) -> ChunkEnv`，返回已执行动作和 C−1 个中间观测，缺帧填 None。服务端在回合结束时按需编码，跳过无真实端点的窗。GELLO 可用 `--intervention 模块:工厂` 实现 `factory() -> InterventionSource`，返回法兰物理 7D 动作。插件须保持现场硬护栏和停止逻辑。自动标签可接 `CallbackRewardProvider`。

## 续训、回滚与双进程

保留同目录的 `transitions.jsonl`、分片、Demo 和契约。每 5 轮及服务端 Ctrl+C 保存完整状态，最近 3 份通过校验过的 journal 指针恢复回放。只加载自己信任的本地 checkpoint。

```bash
# 续训，保留原配置参数
python scripts/rlt_stage2_actor.py --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --run-dir "$RUN_DIR" --demo-buffer "$RUN_DIR/demo_buffer.npz" --resume "$RUN_DIR/checkpoints/latest.pt"
# 固定历史策略做纯推理，选择实际存在的文件，不写回放或更新
python scripts/rlt_stage2_actor.py --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --run-dir "$RUN_DIR" --mode serve --actor-weights "$RUN_DIR/checkpoints/ckpt_ep000020.pt"
# 双进程时先启动以下 Learner，第二步服务命令另加 --async-learner，续训参数只给 Learner
python scripts/rlt_stage2_learner.py --rlt-dir "$RLT_DIR" --run-dir "$RUN_DIR" --demo-buffer "$RUN_DIR/demo_buffer.npz"
```

切换回纯 VLA 推理可用 `--mode vla_only`。真机频率、设备互通、真实权重耗时和策略成功率均需现场验证。
