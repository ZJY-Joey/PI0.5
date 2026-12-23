# UR10e 单臂四格插槽场景

使用本仓库微调的黄块权重时，先看[统一推理与权重检查](../../README.md#统一推理与权重检查)。[四窗格启动器](start_tmux.sh)限定黄块任务，缺少 `metadata.pt` 时需要显式传入 `--config`，不再默认猜测 V3 Sim。下方 π0.5 Base 闭环示例有独立的观测与动作协议。

MuJoCo 3.5.0。三种尺寸各有两根独立的自由柱体，共六根。默认夹住一根 33 mm 柱，柱底在西南格槽口上方 30 mm；其余五根直立于槽盒旁的两排备料位。同尺寸的两个备料位前后对应。模型、网格和脚本均随目录提供。启动脚本根据所选柱体加载对应关键帧。

## 在 4090D 主机上运行

长安上已配置好场景环境。在此目录直接运行 `.venv/bin/python run_scene.py --viewer --recover`。在新机器上可用 Python 3.10 或 3.11 安装：

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_scene.py --viewer --recover
~~~

- `python run_scene.py --viewer --peg 22` 和 `python run_scene.py --viewer --peg 29.7` 切换当前夹持的柱体。默认 `--peg 33`，三个规格均可与 `--pocket`、`--recover` 搭配。
- `python run_scene.py --viewer --hold` 查看预夹持姿态。鼠标可旋转、缩放视角。
- `python run_scene.py --viewer --pocket ne` 从起始格上方移动到东北格并插入，完成后保留画面，关闭窗口退出。
- `python run_scene.py --pocket sw --recover` 无窗口运行碰沿和恢复检查。SW/SE/NW/NE 分别对应世界坐标的 (−x,−y)/(+x,−y)/(−x,+y)/(+x,+y)，参数用小写。
- 在 `mujoco.viewer` 单独打开 `scene.xml` 时，先载入编号 0 的 `ready` 关键帧。运行上述脚本可自动完成初始化。

## 几何与相机

| 部件 | 模型尺寸 |
|---|---|
| 刚性固定槽盒 | 93 × 78 × 42.67 mm，外壁 5 mm、隔板 4 mm、底板 3 mm |
| 四个槽 | 各 39.5 × 32 × 39.67 mm，由独立的固定壁面组成 |
| PLA 柱 | 22 × 18、29.7 × 24.3、33 × 27 mm，各两根，均高 64 mm。采用打印 STL 的凸形几何和端面倒角，设为独立自由刚体 |
| 台面与摆放 | 台面 1.56 × 1.04 m，高 0.76 m。世界坐标中，远侧长边为 y=0.52 m；基座中心 (0.25, 0.40, 0) m 位于这条边的中线上，内收 12 cm。槽盒中心 (0.55, 0, 0) m |
| 摄像机 | `overview` 全桌全景、`top` 俯视、`external` 固定操作视角、`wrist` 随夹爪运动 |

四角桌腿落地并由桌下横梁连接。照明采用垂直向下的顶灯和同向补光。槽盒固定到桌面。自由柱靠指垫摩擦夹持。两根滑动手指各自具有位置执行器；开合指令在本模型中以米表示单侧行程。臂使用关节位置伺服，加重力补偿。台面、视角、夹爪尺寸、按截面积比例估计的 12.44、22.68、28 g 柱质量和接触摩擦都是初始建模假设；实际机械臂上的工具中心、指垫、相机标定、打印质量与桌面固定方式需实测匹配。夹持面使用与柱体直侧面重合的独立碰撞盒，槽壁及桌面接触由带倒角的 STL 计算。原生物理时间步为 1 ms，碰撞检测开启多接触点。

## 场景检验

脚本用逆运动学求目标关节位置，再用伺服和物理步进下插。正常插入结束时检查双指都接触柱体、最后 50 ms 内发生过槽底接触、终态柱底高度误差小于 0.15 mm 且柱底中心距目标小于 1 mm。`--recover` 是已知槽位的脚本演示：绕竖轴转 5°，向世界 +y 偏移（按各柱在 5° 时的单侧空隙再加 1.39 mm，三根分别约 7.47、3.99、2.50 mm），在第一次下插时检查柱体与槽壁实际产生接触，再按预定动作抬起、回正，依据模拟柱底位置校正夹内偏移后重新插入。这验证了场景可以产生碰沿和脱离。学习策略的自主恢复率要另行评测。

## 机械臂模型来源

UR10e 基于 [MuJoCo Menagerie 的 UR10e](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/universal_robots_ur10e)，授权见同目录 `LICENSE`。保留上游关节、惯量、碰撞体和外观网格。本场景在末端加装参数化平行夹爪、启用重力补偿、重设基座位置并提供专用关键帧。`scene.xml` 定义道具、相机和初始状态，`gripper.xml` 定义夹爪。
## π0.5 Base 闭环仿真

在 changan 的 openpi 仓库根目录运行以下命令。结果目录必须是新目录。场景环境使用 MuJoCo 3.5.0，策略复用 openpi 的 JAX 依赖。

~~~bash
MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
examples/ur10e_slot/.venv/bin/python examples/ur10e_slot/test_pi05_slot.py \
  --checkpoint checkpoints/pretrained/pi05_base \
  --out examples/ur10e_slot/base_run02
~~~

策略测试动态生成每轮四根同尺寸柱体的场景，一根已夹持在西南格上方，其余三根直立在桌面。可用 `--sizes 33 --pockets ne` 单独测对角格。模型接收固定相机、腕部相机、六个关节角和夹爪闭合度，采用权重包里的 UR5e 分位数统计。策略以观测时刻的关节角为基准输出六个关节增量，夹爪使用绝对闭合度。肩部第一轴加一个整圈映射到预训练角度范围，控制频率 20 Hz，每执行四步更新观测，各关节指令变化上限为 1 rad/s。模拟器按 1 ms 步进。

每轮输出 JSON、NPZ 和双路录像。NPZ 的 actions 是反归一化后的完整预测块，applied_ctrl 是实际执行的伺服目标，trace 是每步的时间、柱底世界坐标、六个关节角、就位标记和脱离指垫标记。就位要求柱体直立、底面在指定格内、接触槽底，且底部距槽底不超过 2 mm。最终稳定放置还要求最后五个连续采样点均就位、均脱离指垫。base_run 开头的结果目录由场景目录内的 .gitignore 排除。回传本地默认使用 384 × 192、10 fps 的 H.264 预览。

## GELLO 实采工位回放

`gello_workcell.xml` 按固定相机首帧重建了台面、八个黄色长方块和 4×4 槽盒。目标长方块复用 33 × 27 × 64 mm 打印模型。槽盒外形估算为 180 × 196 × 42.5 mm，目标是靠近相机一端的左侧格。台面、槽盒和目标的相对位置由录制画面和真机接近姿态估算。

回放挂载 MuJoCo Menagerie 的 Robotiq 2F-85 v4 四连杆模型，通过一套腱执行器驱动双指。左右手指各装一套现场提供的 `adaptor-7.15` 转接主体和下部嵌件。按两份 STL 中间距 18 mm 的 M2 孔配准嵌件，原尺寸网格以毫米导入，嵌件替代模型原指垫参与抓取碰撞。STL 位于 [gripper_tips](gripper_tips/)。

指尖组件增加了相对夹爪基座的前伸量，回放中 UR10e 法兰到夹爪基座的轴向偏移由 60 mm 的旧估算改为 30 mm。转接件相对夹爪舌片的位姿、实际安装垫片和接触摩擦仍为估算。2F-85 模型及 BSD-2-Clause 许可位于 [robotiq_2f85](robotiq_2f85/)。

在 OpenPI 根目录运行：

```bash
MUJOCO_GL=egl ./run-python examples/ur10e_slot/replay_gello_workcell.py \
  /media/changan/RTL9210C/pi_recording/training_raw/episode_20261205_182036_314861619 \
  --output-dir ../results/ur10e_slot/gello_workcell_replay
```

关节按录制的六轴角度和 RTDE 时间戳回放。模型的联动执行器按控制器读回的 Robotiq `PRE` 位置指令驱动，开合由仿真连杆和接触动力学产生。八个物块都是自由刚体，碰撞、摩擦和重力由 MuJoCo 按 1 ms 步长计算。输出包含双路实拍对照视频、接触报告，以及可在 MuJoCo viewer 加载的 `workcell_scene.xml`，初始姿态保存在 `capture_start` 关键帧。用 `--metrics-only` 可跳过视频编码。
