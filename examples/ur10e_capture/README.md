# UR10e 与 GELLO 数据采集

此目录位于 pi0.5 的 OpenPI 仓库。本机可以通过 `/media/changan/RTL9210C/VLA/pi05/datasets/ur10e_capture` 访问。启动入口复用 `feature/gello-teleop` 工作区里的相机服务、UR 基础驱动、标定和存储配置，默认路径是 `$HOME/code/teleopration-gello`。其他安装路径可通过 `TELEOP_ROOT` 指定。

## 启动

**启动前确认没有其他任务在使用这台 UR。** 新建 `./capture-tmux.sh` 会话或单独运行 `./start_ur10e_backend.sh` 时，后端会向配置的 `ROBOT_IP:29999` 发送一次 `stop`，确认 `Program running: false` 后才执行原有自检。连接失败、状态异常或等待超时会中止启动。重新连接已有 tmux 会话、重开 `collect.sh` 和录制下一条都不会触发停机。推理启动器使用 `--no-stop` 保留原有自检流程。

让 GELLO 先放在桌上，确认它已接入 USB 并上电。四个终端都激活 `fast` 并进入本目录。首次迁移时先退出旧 collect，并在旧 UR 后端终端按 Ctrl+C。

| 顺序 | 命令 | 等待提示 |
| --- | --- | --- |
| 1. 相机 | `./start_camera_service.sh` | `camera_service_ready=true` |
| 2. UR 后端 | `./start_ur10e_backend.sh` | `Capture initialization service ready` |
| 3. GELLO 输入 | `./start_gello_to_ur.sh` | GELLO 已连接 |
| 4. 采集 | `./collect.sh` | 采集菜单 |

默认任务为把黄色长方块放进槽盒，训练指令是 `Put the yellow rectangular block into the tray.`。采集默认沿用存储配置，可用 `--data-root /media/changan/RTL9210C/pi_recording` 指定数据根目录，原始 episode 在其 `training_raw/` 下。

1. **现在拿起 GELLO**，摆到舒服的起手姿态，松开扳机并保持静止。确认夹爪未持物、UR 回程路径清空，再在采集终端按 `q`。UR 可以在 GELLO 尚未启动时先回位。进入等待状态后，接入 GELLO 并松开扳机，后端将小臂当前姿态记为零点。GELLO 终端显示 `初始化=ready` 后可以按 `r`。
2. 显示可录制后按 `r`，起点校验和预录期间保持扳机松开。看到“episode 开始”后再操作，此时首个有效录制帧和对应记录已写入，GELLO 开始跟随。按空格停止跟随并开始后录。`s/f/d` 分别表示成功、失败、丢弃。每条开始前重新按 `q`。
3. `x` 退出采集。停止遥操作请在 GELLO 终端按 Ctrl+C。重启 GELLO 输入后需要重新初始化.

## 只测试跟随

启动 UR 后端后运行 `./start_gello_to_ur.sh --initialize`，可独立测试小臂和夹爪。该选项会在扳机松开后打开夹爪并移动 UR 到固定起点，启动前先清空路径。相机和录制器均可关闭。

六轴联调时，启动 `./start_ur10e_backend.sh` 后运行 `./start_gello_to_ur.sh --initialize`。在 GELLO 命令后加 `--joint 1` 至 `--joint 6` 可单测对应的关节。单轴模式显示软件速度上限、GELLO 位移、下发指令、UR 实测位移和峰值速度，其余五轴和夹爪保持在初始化状态。

六轴的角度倍率均为 1.5。J1–J5 默认限速为 24°/s，J6 为 30°/s。各轴按最长 34 ms 的采样间隔计算单次增量上限。每轴方向以遥操作工作区的 `config/gello.env` 中的校准符号为准，可以分别用 `GELLO_J1_MAX_DEG_S` 至 `GELLO_J6_MAX_DEG_S` 调整速度上限。

直接运行 `./start_ur10e_backend.sh` 时，默认开启软件限速、关闭补角。六轴联动对比时，可用 `GELLO_DISABLE_SOFTWARE_SPEED_LIMIT=1 ./start_ur10e_backend.sh` 临时关闭软件限速，然后运行 `./start_gello_to_ur.sh --initialize`。两种模式都保留 3° 跟随误差、工作区和断流保护。

单测 J6 的最终位移时，可给后端加 `GELLO_DISABLE_CARRY=0 GELLO_J6_SETTLE_REMAINDER=1`。停止转小臂后的 250 ms 内，后端只能在有效心跳上补发最多 2° 的剩余输入，每步最多 0.6°。3° 跟随误差和工作区保护继续生效。

## 控制与反馈

USB 输入节点读取六轴舵机初值，程序启用跟随时重新取零。此后发送带采样时间和序号的关节角增量，GELLO 扳机达到 10% 行程就下发全闭，低于 10% 下发全开。初始化和预录时仍需松开扳机。夹爪速度、力度及模型自主推理的夹爪输出不变。UR 后端用实测关节角建立首个指令起点，随后每次在已发送的 RTDE 设定点上加一次本帧增量。每轴设定点与实测值最多相差 3°。指令还要通过速度、TCP 工作区和 UR 安全限位检查。静止时只发心跳。显式设为 `GELLO_DISABLE_CARRY=0` 后，每轴可保留最多 1° 的限幅余量，只在 100 ms 内收到下一次同向增量时尝试补发。静止时只维持已下发的指令。间隔超过 100 ms 或反向后，余量取消。每次初始化从 UR 的 30011 只读接口读取出厂关节标定参数和活动工具偏移，并用 RTDE 实测 TCP 校验正解。每次发送关节目标前重复校验。录制保存控制器反馈的目标 TCP、夹爪指令与实测状态，动作格式与 Vision Pro 采集一致。

原 Vision Pro 流程继续在 `~/code/teleopration/scripts/` 使用相机、UR 后端、AVP 输入和 collect 四个入口。

GELLO 的反馈用新的 RTDE `target_q` 样本和 Robotiq `PRE` 检查。遥测记录关节目标命中、向目标推进和超时三种情况；视频对应的动作标签仍取控制器读回的目标 TCP 和 `PRE`。关节目标推进表示控制器轨迹在跟随请求，实际关节位置单独记录在 `extended_state.actual_q`。

## 黄块第一槽 π0.5 微调 V2

训练沿用 30 Hz 双相机、7 维绝对 TCP／夹爪动作和 50 步预测窗口。三个训练阶段共用训练时 RTC，只在 7 个真实动作维度计算损失。联合训练复用蔬菜 V3 的 VLM LoRA 配置，rank 为 16、alpha 为 32、dropout 为 0.05。

导出只纳入带 `READY`、通过校验并标为成功的回合。按固定种子将 76 条完整轨迹分成 52 条训练、12 条验证和 12 条测试，归一化统计只用训练集计算。导出会检查双路帧的哈希，并写出 `episode_manifest.json`、`summary.json` 和 `COMPLETE`。任务指令统一为 `Insert the yellow block into the first slot of the tray.`。

- PPU 04 从 π0.5 Base 训练动作专家、动作投影和时间 MLP 4,000 步，保留 2,000、3,000 和 4,000 步权重。该阶段结束后，从 2,000 步权重出发，联合训练动作专家和 VLM LoRA 2,000 步。联合阶段保留 1,000 和 2,000 步权重。
- PPU 05 从 π0.5 Base 直接联合训练动作专家和 VLM LoRA，4,000 步停止，保留 2,000、3,000 和 4,000 步权重。
- 三个阶段每 500 步用验证集评估，按最低 `val_loss_rtc` 更新 `best` 权重。测试集留待最终评估。

在 `myk` 打开 `devel/pi05-yellow-block-slot` 的独立 checkout，从仓库根目录运行以下命令。

```bash
nohup bash examples/ur10e_vegetable/launch_yellow_block_myk.sh ppu04 </dev/null >/dev/null 2>&1 &
nohup bash examples/ur10e_vegetable/launch_yellow_block_myk.sh ppu05 </dev/null >/dev/null 2>&1 &
```

可以用 `mark_yellow_block_transfer.py snapshot` 在源端生成清单，把清单交给 `myk` 上的 `mark_yellow_block_transfer.py wait`。它核对最终 `training_raw/` 的回合、文件路径、大小和录制元数据，匹配后写出 `TRANSFER_COMPLETE`。

也可以让传输工具成功退出后直接写整批完成标记。接收端已有的 `training_raw/` 位于该目录下。

```bash
touch /mnt/data/nas/B_zone_nas/mayukai/jiayi/pi05_ur10e_vegetable/data/ur10e_yellow_block_slot_20261210/TRANSFER_COMPLETE
```

两路共用同一份划分和训练集归一化统计。状态和日志位于项目根目录的 `runs/yellow_block_slot_20261210_rtc_52_12_12/`。PPU 04 用 `status` 和 `launcher.log`，PPU 05 用 `ppu05.status` 和 `ppu05.log`。权重位于 `$PI05_STORAGE/outputs/ur10e_vegetable/ur10e_yellow_block_slot_20261210_rtc_52_12_12/`。
