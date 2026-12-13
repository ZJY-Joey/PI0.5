# 黄块 V3 单块插入第一格

本实验只使用一块竖放的 29.7 × 24.3 × 64 mm 黄块。目标为 4×4 槽盒的第一格，净开口长 39.5 mm、宽 32 mm。机械臂为 UR10e，夹爪为带打印指尖的 Robotiq 2F-85。7 个 Dynamixel 舵机的 GELLO 用于真人示范，仿真专家直接根据物体与夹爪的相对位姿生成 30 Hz 的绝对 TCP 和夹爪动作。训练输入不含仿真物体真值。

## 双机位与物理假设

- D435i 提供固定视角，D435 腕机跟随法兰。geometry.py 保存手眼外参。按 CAD 的轴置换将法兰系换算为 tool0 系。固定相机外参由实采图像拟合。相机使用实采内参的主点与垂直焦距，横向焦距近似为垂直焦距。两路各渲染 224 × 168，训练时补边到 224 × 224。
- 用户提供的两组 AprilTag 中心相距约 0.75 mm，表示相同标记在基座系中的测量差异。单个点无法确定完整相机外参。原始标定板的误差与此处的工位重投影误差需要分开看。
- 墙厚按 3.6 mm 估计。槽盒上沿高度、摩擦与指尖接触参数仍需真机复测。背景反光、线缆、相机时差和抓取倾角分布仍存在差异。腕机 20 个槽盒角点在 640 × 480 图像上的残差中位数约 3.8 px，最大约 72.4 px。另有 3 个可见黄块样本的跨机位重投影差为 4.46–6.57 px。
- 初始黄块位置、朝向、抓取偏差和槽盒位姿独立采样。槽盒单次运行内保持静止，碰沿恢复通过抬起、重新定位和插入完成。未假设实物槽盒质量与摩擦系数。

| 训练条数 | X、Y 各轴半范围 | 偏航半范围 |
|---:|---:|---:|
|200|3 mm|1°|
|300|5 mm|2°|
|400|10 mm|3°|
|100|15 mm|5°|

每档涵盖 60% 直接插入、30% 偏移后纠正、10% 碰沿恢复。验证和测试各 50 条，分别使用 ±10 mm 与 ±3°、±20 mm 与 ±5° 的采样范围。各分区按轨迹隔离。测试分布包含较小偏移，并非每条均超出训练范围。

## 在本地生成

在仓库根目录创建 Python 3.11 环境并安装本目录 requirements.txt。使用独立的输出目录，避免复用另一套几何的缓存。下列命令使用 Bash 和 EGL。

```bash
scripts="$PWD/examples/ur10e_yellow_v3"
mkdir -p ../yellow-v3-data
cd ../yellow-v3-data
source "$scripts/sim.env"
python "$scripts/generate.py"
python "$scripts/batch.py" 0 1
python "$scripts/check_scene.py"
python "$scripts/audit.py"
```

可并行运行 batch.py 的 0 3、1 3 和 2 3 分片。分片只读取已完成的轨迹。每个种子须通过双指抓持、抬升、触壁模式、松爪、第一格内直立触底和稳定性检查。check_scene.py 核对净槽口、相机父节点并复演 5 条轨迹。quality.csv 记录每条示范的校验值、位姿、误差和接触时长。

cal.json 可直接用于生成。如需复核，在 MYK 项目根目录执行 fetch.py 并将标准输出的压缩包解到本地独立输出目录。calibrate.py 使用指定训练示范中的人工对应点，适用于同一批记录。view_check.py、kinematic_check.py 和 preview.py 分别生成跨机位检查、关节回放检查和预览页。更换标定后重新生成全套数据。

## 在 MYK 上训练

将此工作树放在项目的 runs/yellow_block_v3_calibrated/openpi。把生成的 sim、movie 和 quality.csv 放入其上级实验目录。在项目目录中使用现有 environment/activate-pi05.sh 与厂商 PyTorch，保留 PPU SDK 的算子库与缓存。参考 [真武 PPU 文档](https://help.aliyun.com/zh/document_detail/2864586.html)。启动器检查设备互斥、BF16 矩阵乘法、RTC 掩码和加权反传。以下命令适用于新实验目录。

```bash
cd runs/yellow_block_v3_calibrated
source openpi/examples/ur10e_yellow_v3/remote.env
python -u "$YELLOW_SCRIPTS/prepare.py" >prepare.log 2>&1
CUDA_VISIBLE_DEVICES='' python "$YELLOW_SCRIPTS/smoke.py"
bash "$YELLOW_SCRIPTS/check.sh" >preflight.log 2>&1
for gpu in 6 7; do
    nohup bash "$YELLOW_SCRIPTS/launch.sh" "$gpu" </dev/null >"ppu0$gpu.log" 2>&1 &
done
bash "$YELLOW_SCRIPTS/status.sh"
nohup bash "$YELLOW_SCRIPTS/health.sh" </dev/null >health.log 2>&1 &
```

V2 配置仅派生数据入口、名称、训练步数、学习率衰减终点和保留步数。两组从 π0.5 Base 联合训练 VLM LoRA 与动作专家。RTC 窗口 50 步，最大延迟 15，零延迟概率 0.2。两组均预热 300 步至 5 × 10⁻⁵，随后按余弦曲线衰减，终点为第 11,000 步的 2.5 × 10⁻⁶。每 500 步验证。保留 best 和 5,000、7,000、9,000、11,000 步。

- PPU06 只采样仿真训练集，使用仿真验证集选 best。
- PPU07 每批 24 个仿真窗口和 8 个真实窗口。真实数据沿用 52/12/12 分区，按真实验证集选 best。常规运动、平顺下插、停顿、搜索、恢复的启发式损失权重分别为 1、2、0.1、0.3、1.25。异常回读和仿真中刻意碰沿的动作不计损失。对制造偏移的搬运末段降权。原始时间轴与 RTC 上下文保持完整。两个域分别归一化损失，再按 75% 和 25% 合并。
- 归一化统计只使用各自训练集。11,000 步后，两组分别在同一批仿真与真机留出窗口上进行离线测试。归一化损失不宜直接跨组比较。还需评估真实插入、无蹭边成功率和恢复表现。

## 监控与回传

health.sh 每 30 分钟更新 report.json。训练权重位于 PI05_STORAGE 下的 outputs/ur10e_vegetable/yellow_block_v3_calibrated。运行本地 install_pull.sh 安装用户级 systemd 定时器。每三分钟检查两个任务，任一完成后单独回传至 /media/zjy/7100s/暂时存放/黄块训练-v3。传输包含四个指定步数的模型、优化器、元数据、归一化统计，另含 best 模型与验证、测试记录。每组通过远端 SHA-256 校验后才重命名。两组均完成后写入 TRANSFER_COMPLETE 并停用定时器。需要本地用户服务、磁盘挂载和 MYK SSH 可用，离线时会等待恢复。
