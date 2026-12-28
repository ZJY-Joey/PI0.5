# UR10e 抓黄块 · RL Token Stage 2

服务端运行冻结 π0.5、Stage 1 编码器和轻量 TD3+BC。采集端只在后端确认整块执行后上报，人工给出回合标签。现有 `manual_chunk_ur10e.py` 仍可连同一服务做推理，它没有发送执行确认和训练标签。在线训练请用下方 `rollout`。

## 离线验收

在仓库根目录，使用 Linux、Python 3.11、Torch、NumPy、PyYAML、websockets ≥ 14、msgpack 和 typing_extensions。验证脚本用匿名内存文件装载真实尺寸编码器，以模拟摘要替换测试基座和统计文件的固定摘要。只连接本机临时 WebSocket 端口，输出 JSON，任一断言失败即退出。临时目录所在分区需有至少 10 GiB 余量。

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/packages/openpi-client/src:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES="" python scripts/verify_rlt_stage2_mock.py
```

## 上机准备

- 两端均在仓库根目录设置上述 `PYTHONPATH`。模型端用现有 OpenPI PyTorch 环境，确认 `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model` 存在。采集端使用含 ROS 2、相机服务客户端、SciPy、Pillow、PyYAML、NumPy 和 openpi-client 的环境。主机分离时用受信任的端口转发，默认仅监听本机。
- A 选 220 V2 第 6000 步，B 选 RECAP-220 第 100 步。设 `VLA_DIR` 为对应的模型目录、`RLT_DIR` 为同一路线的 Stage 1 导出包目录。启动会核验模型、统计量、分词器、编码器、split 的 SHA-256 和坍缩门禁。切换路线或修改配置请新建运行目录。
- `DATA_220` 指向含 `blocked76.json`、`config.json`、`plan1222.json`、`plan.json` 和两天 LeRobot 数据的根目录。预填校验 124+96 条轨迹及 Stage 1 切分，整套示范按成功处理，含 Stage 1 表征训练的留出轨迹。请另用独立回合评估。
- 设 `RUN_DIR` 为已挂载数据盘上的独占新目录，例如 `/media/zjy/RTL9210C/rlt_stage2_runs/A01`。命令拒绝根分区或余量低于 10 GiB 的目标。每个目录只运行一个写 journal 的服务和一个 Learner。
- 真机前先确认现场急停、工具 TCP、工作区和相机反馈。必须已有相机服务和支持 `policy_final_block` 的 ROS 采集后端。以下第三步会启动真机客户端，按 Enter 后才开始本轮。未经现场验证请先只运行前两步和离线验收。

## 三步启动

1. 模型端离线预填，已有同一契约和 C 的缓存可复用。

```bash
python -m openpi.rlt.stage2.demo_prefill --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --dataset-root "$DATA_220" --out "$RUN_DIR/demo_buffer.npz"
```

2. 模型端启动服务，默认每个回合结束后更新，首轮只跑冻结 VLA。

```bash
python scripts/run_rlt_stage2_actor.py --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --run-dir "$RUN_DIR" --demo-buffer "$RUN_DIR/demo_buffer.npz" --mode episode_barrier --port 8765
```

3. 采集端确认目标 IP 和工作区后运行。将 `ROBOT_IP` 设为已核实的控制器地址，六个边界变量以米为单位，限定基座坐标系下的工具 TCP。

```bash
python scripts/run_rlt_stage2_actor.py rollout --port 8765 --robot-ip "$ROBOT_IP" --workspace "$XMIN" "$XMAX" "$YMIN" "$YMAX" "$ZMIN" "$ZMAX" --execute
```

| 按键 | 作用 |
|---|---|
| Enter / q | 人工复位完成后开启下一轮 / 在回合间退出客户端 |
| s / f | 成功 +1 / 失败 0，结束回合。只有最后有效运动窗带终止标签 |
| c | 从当前块开始记录，清空前段。采集端加 `--critical-only` 时，按 c 前只运行 VLA |
| Space | 在块边界切换接管。默认键盘 i/k、j/l、u/o 分别沿 XYZ 正负方向微调，[ 和 ] 调整夹爪。无输入保持当前姿态 |
| d | 作废整轮，不入库 |
| Esc / Ctrl+C | 中止，先让采集后端停机，再请求保存已确认的训练状态。未标注的半轮丢弃。软件停止不能替代硬件急停 |

- 默认 C=10，H=50。改用 C=20 时预填、服务端和独立 Learner 均加 `--chunk-length 20`。采集端读取元数据。原推理客户端需指定匹配的 `--execute-steps` 和 Stage 1 固定 prompt。V2 的 `--rtc` 仅供推理，在线采集采用逐块停稳方式。
- 服务端在法兰物理坐标检查 5 mm、0.05 rad 和偏差 0.25，可另设法兰 `--workspace`。已校验的 VLA 才可回退，`--abort` 改为直接报错。采集端再按工具 TCP 检查，拒绝过期观测。默认采集最多 900 步，超时未打标则作废。起步探索噪声为 0，可显式设 `--exploration-std 0.03`。
- 有预填时默认 10 个有效回合后解锁，可加 `--min-warmup-episodes 5`。不传 `--demo-buffer` 时至少 15 回合且 400 条有效转移。请覆盖成功和失败。解锁时补齐预热期间的更新，每新增一条在线转移更新 Critic 5 次，Actor 每两次更新一次。默认 Demo/Online 各半。完整参数及覆盖项见 `manifest.json`。
- 默认后端只确认整块完成，保留真实的块边界观测。若需要稠密 stride 2，采集端通过 `--env-factory 模块:工厂` 提供 `factory(stack,args) -> ChunkEnv`，返回已执行动作和 C−1 个中间观测，缺帧填 None。服务端在回合结束时按需编码，跳过无真实端点的窗。GELLO 可用 `--intervention 模块:工厂` 实现 `factory() -> InterventionSource`，返回法兰物理 7D 动作。插件须保持现场硬护栏和停止逻辑。自动标签可接 `CallbackRewardProvider`。

## 续训、回滚与双进程

保留同目录的 `transitions.jsonl`、分片、Demo 和契约。每 5 轮及服务端 Ctrl+C 保存完整状态，最近 3 份通过校验过的 journal 指针恢复回放。只加载自己信任的本地 checkpoint。

```bash
# 续训，保留原配置参数
python scripts/run_rlt_stage2_actor.py --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --run-dir "$RUN_DIR" --demo-buffer "$RUN_DIR/demo_buffer.npz" --resume "$RUN_DIR/checkpoints/latest.pt"
# 固定历史策略做纯推理，选择实际存在的文件，不写回放或更新
python scripts/run_rlt_stage2_actor.py --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --run-dir "$RUN_DIR" --mode serve --actor-weights "$RUN_DIR/checkpoints/ckpt_ep000020.pt"
# 双进程时先启动以下 Learner，第二步服务命令另加 --async-learner，续训参数只给 Learner
python scripts/train_rlt_stage2_learner.py --rlt-dir "$RLT_DIR" --run-dir "$RUN_DIR" --demo-buffer "$RUN_DIR/demo_buffer.npz"
```

切换回纯 VLA 推理可用 `--mode vla_only`。真机频率、设备互通、真实权重耗时和策略成功率均需现场验证。
