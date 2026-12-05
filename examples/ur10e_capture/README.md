# UR10e 与 GELLO 数据采集

此目录位于 pi0.5 的 OpenPI 仓库。本机可以通过 `/media/changan/RTL9210C/VLA/pi05/datasets/ur10e_capture` 访问。ROS 2 Humble、相机服务、UR 基础驱动、标定和存储配置来自 `$HOME/code/teleopration`。如基础仓库安装在其他路径，设置 `TELEOP_ROOT`。

## 启动

各终端使用 `mamba activate fast`。首次迁移时先退出旧 collect，并在旧 UR 后端终端按 Ctrl+C。一次只运行一个 UR 后端。

| 终端 | 命令 |
| --- | --- |
| 相机 | `~/code/teleopration/scripts/start_camera_service.sh` |
| UR 后端 | `./start_ur10e_backend.sh` |
| GELLO 输入 | `./start_gello_to_ur.sh` |
| 采集 | `./collect.sh pick red_cube` |

后三个命令在本目录运行。默认沿用原采集存储配置；可通过 `--data-root /media/changan/RTL9210C/pi_recording` 指定数据根目录，原始 episode 在其 `training_raw/` 下。

1. 保持小臂静止、松开扳机，确认夹爪未持物、UR 回程路径清空。在采集终端按 `q`，后端打开夹爪、回到固定起点、验证 TCP，并以当前小臂姿态取零。
2. 显示可录制后按 `r`，看到录制器开始采样后操作。空格停止，`s/f/d` 分别表示成功、失败、丢弃。每条开始前重新按 `q`。
3. `x` 退出采集。停止遥操作在 GELLO 终端按 Ctrl+C；输入超时后 UR 后端停止跟随。重启输入后需要重新初始化。

## 只测试跟随

启动 UR 后端后运行 `./start_gello_to_ur.sh --initialize`，可独立测试小臂和夹爪。该选项会在扳机松开后打开夹爪并移动 UR 到固定起点，启动前先清空路径。相机和录制器均可关闭。

## 控制与反馈

USB 输入节点发布带采样时间和初始化序号的七轴读数。UR 后端检查输入新鲜度、关节方向、跟随误差、TCP 工作区及 UR 安全限位，通过同一个 RTDE 连接执行关节跟随。每次初始化从 UR 的 30011 只读接口读取出厂关节标定参数和活动工具偏移，并用 RTDE 实测 TCP 校验正解。每次发送关节目标前重复校验。录制保存控制器反馈的目标 TCP、夹爪指令与实测状态，动作格式与 Vision Pro 采集一致。

原 Vision Pro 流程继续在 `~/code/teleopration/scripts/` 使用相机、UR 后端、AVP 输入和 collect 四个入口。
