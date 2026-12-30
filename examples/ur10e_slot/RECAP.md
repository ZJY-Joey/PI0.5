# 黄块 CBR / V4 / V5 真机推理与 RECAP 录制

本分支把四窗格启动器、推理客户端、ROS 2 后端和标注工具放在一起。真机侧请使用同一份 `devel/recap` 工作树。单独复制 `start_tmux.sh` 会缺少配套接口。本页命令均在该分支根目录执行。

纯真机 RECAP 权重可直接用 `./examples/ur10e_slot/start_tmux.sh --checkpoint "$CKPT" --check` 检查。详见[离线推理和真机启动](../ur10e_recap/REAL.md#推理)。`--recap` 控制录制。

## 在 MuJoCo 里练习接管和判分

使用仿真环境（Python 3.11、MuJoCo 3.5.0、NumPy、SciPy、Pillow、OpenCV、带 libx264 的 PyAV）。可以用 `PI05_SIM_PYTHON` 指定解释器。只需在分支根目录运行以下命令。

```bash
./examples/ur10e_slot/start_tmux.sh --mujoco --case M4
```

浏览器打开 [本地接管演练台](http://127.0.0.1:8768/)。`--mujoco` 必须是第一个参数，在真机路径解析、tmux、ROS 和串口操作前独立启动。仿真服务只绑定本机，所有打开同一端口的页面共享一个场景。可用 `--port` 和 `--output` 设置独立端口和演练目录，默认目录为 `~/yellow-recap-sim`。

1. 选择 Mix 4000 场景 07，保留自动暂停，按 Enter 开始。运行到第 80 帧时抓取水平偏差约 24.49 mm。也可关闭暂停，观察原轨迹。
2. 按 F 标记首次问题，按 H 暂停模型，匹配虚拟扳机并按 Enter。这里用虚拟控制代替实体主手。
3. 用方向键沿工作台 X/Y 轴平移，每次 4 mm。Q/E 旋转 5°，W/S 升降 6 mm，C/O 闭合与松开。手动模式无输入时仿真时钟冻结。“保持 1s” 会真实推进 30 个控制步。可以按 G 演示从当前状态执行专家纠偏，任意手动操作之后不保证专家一定成功。
4. 按空格结束。物理判定成功时自动结束。拖动时间轴查看双机位和动作来源，选择本轮结果、回合标签及纠偏标签，确认归档。接管后的成功归为辅助成功。未满 50 帧的连续动作段不生成完整窗口。
5. 按 R 重开或选择 Mix 8000 场景 07、Sim 6000 场景 05 观察自主成功示例。

仿真重新积分三个 V4 实测回合保存的动作块，接管后由键盘或仿真专家驱动。它不加载策略权重，不测新模型闭环性能或硬件切换时延。场景初态、托盘姿态、摩擦、模型摘要、随机种子、动作与 RTC 调度来自原先已验证的 MuJoCo 筛选回合，保存在 `drills/*.npz`。使用仿真时间。时间轴记录实际执行的动作帧，首帧编号为 0。

演练沿用 Trial 的录制和判分逻辑，写入单独的 `pending/` 和 `reviewed/`。仿真下的 `applied.csv` 标记控制权，`sim_sources.csv` 区分模型、键盘和专家，专家演示段不批准为人工正例。所有演练数据都带 `data_origin=mujoco` 和 `train_allowed=false`，真机训练导入器会拒绝。视频和标注仅用于检查流程。

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 python examples/ur10e_slot/test_rehearsal.py -v
```

## 1. 离线核对

```bash
slot=./examples/ur10e_slot/start_tmux.sh
"$slot" --name cbr/4000 --recap --check
"$slot" --name mix/4000 --recap --check
"$slot" --name mix/4000 --recap --session "晚间复测 A" --weight-name "Mix 4k" --check
"$slot" --name sim/6000 --check
"$slot" --name ft-mix6k/1500 --check
"$slot" --name v5/pi05_ur10e_yellow_v5_joint/round1-joint/1000 --check
```

`--check` 只核对路径、文件存在性、训练配置和归一化结构。不会加载模型、启动 tmux、访问 ROS 或连接机器人。缺少实际权重的示例将返回错误。

- `cbr/4000` 选择旧黄块 full76 的 `best_action_expert.safetensors`。默认从 `~/code/ur10e_pi05_rtc` 导入模型实现，从 `黄块权重v1/ur10e_yellow_block_vlm_lora_rtc_full76_4090d_v1` 读取增量、归一化和配置。可分别用 `PI05_CBR_ROOT`、`PI05_CBR_DIR` 指定这两个目录。基础权重路径来自 `config.json` 的 `base_weights`。模型窗格在进程内合并 LoRA，预热后开放本地 WebSocket。无需启动独立 CBR 服务或控制程序。
- `PI05_V4_ROOT` 指向含 `sim/`、`mix/`、`ft-sim4k/` 等目录的父目录。默认找 `/media/changan/RTL9210C/pi0.5微调权重/黄块训练-v4/新环境重训`，找不到时尝试本地 Extreme SSD 的同一目录。
- `PI05_V5_ROOT` 指向 V5 的 checkpoint-base-dir，即各配置名目录的父目录。也可直接传 `--checkpoint "/完整路径/步数目录"`。保留原来 V3 的 `--name ppu06-sim-5000` 等名称。
- 自动识别 V4 的 sim、mix、ft、ft_mix 和 V5 的 base、sim、recap、joint。保留 `metadata.pt`、`model.safetensors` 和 `assets`，V5 还要有 `sources.json`。V5-RECAP、Joint 在服务端默认使用正优势条件，指令里无需手动追加。V4 的 ft 与 ft_mix 使用各自对应的 sim / mix 归一化。
- 真机端沿用之前的 ROS 2 Humble、conda `fast`、OpenPI 模型虚拟环境和 GELLO 配置。可设置 `PI05_CONDA_SH`、`UV_PROJECT_ENVIRONMENT` 和 `TELEOP_ROOT`。录制客户端需能导入支持 mp4v 的 OpenCV。相机通过 CameraServiceClient 获取双路 4∶3 BGR 帧。
- 实际启动前核对当前工作站的机器人地址、限位、相机和主手标定。启动器不再自动发送 Dashboard stop 来抢占先前会话。不要并行运行独立的 GELLO 发布器或另一个控制客户端。本分支由录制窗格在接管时独占主手串口，UR 仍由同一个后端控制。

## 2. 现场操作

以下命令会启动真机服务。应在现场按既有规程完成检查，先用离线测试和受控联调核实设备、通信、停机和记录，再投入数据采集。软件按键不能替代现场急停。

```bash
# 旧黄块 CBR 4000 步，启用 RECAP。只推理时去掉 --recap。
"$slot" --name cbr/4000 --recap

# 只推理
"$slot" --name sim/6000

# 或新建一场 RECAP 测试。场次名和权重别名都可省略。
"$slot" --name mix/4000 --recap --session "晚间复测 A" --weight-name "Mix 4k"
```

### CBR 的控制与记录频率

使用 `--name cbr/4000 --recap` 时，默认以 30 Hz 控制和录制，使用原 CBR 的 `AsyncRTCActionQueue`。每次预测 50 步，计划执行 15 步。按 30 Hz 计算，15 步对应 500 ms。首次提前 4 步请求下一块，之后根据最近 16 次推理期间实际执行的步数估算提前量。结果到达后跳过已执行的动作，从下一个控制周期接续，无需固定等满 500 ms。

需要复测 60 Hz 时，在启动新会话时加 `--cbr-hz 60`。该模式在 30 Hz 轨迹的相邻目标间插入位置和旋转中点，夹爪在中点保持上一状态。首段计划执行 12 个控制周期，随后每秒约发起 7 次推理，根据最近 16 次往返延迟提前 9 或 10 个控制周期请求预测，传入 5 帧前缀。每两个控制周期记录一次控制器回读。

两种模式都通过 OpenPI 模型窗格推理，由同一个 ROS 后端下发。自动执行使用伺服增益 250，换块时平滑前两个控制点。人工接管会清空未执行动作，恢复原增益，使用 30 Hz 录制。CBR 的 `--max-steps` 按 30 Hz 计数，默认 1800 帧约 60 秒。每轮 `meta.json` 记录控制频率和模型摘要。在 `chunks.jsonl` 中查看 `backend_latency_ms` 了解推理往返耗时，用相邻 `control_tick` 的差除以控制频率计算实际换块间隔。

### 标记测试场次和权重

- 用 `--name` 或 `--checkpoint` 选择模型。`--weight-name` 只设置显示名，缺省时根据模型服务确认的路径和配置自动生成，例如 `v4/mix/4000`。每轮输入摆位前会显示场次、权重及模型 SHA-256 的前 12 位。
- 用 `--session` 给本批测试命名，可使用中文和空格。不指定时用自动编号作为名字。每次新启动的录制会话都会生成唯一编号，同名复测也能分开统计。这个名字不改变 tmux 会话名或数据目录。
- 按 R 回位、重启窗格或重新连接原会话时保留场次。按 S 切换模型时沿用场次，清掉旧的权重别名，改用新模型的实际名称。在已结束的回合菜单按 Q 正常退出后再次启动，即为新场次。
- 每轮的 `meta.json` 在开始录制时就写入 `session_name`、`test_session_id`、`weight_name` 和 `checkpoint_name`。原来的 `session_id` 是控制后端给单轮分配的编号。`trial_id`、权重原路径、哈希以及原有的训练和验证划分均保留。

真机录制沿用 [capture-tmux.sh](../ur10e_capture/capture-tmux.sh) 的数据根目录 `/media/changan/RTL9210C/pi_recording`。在 `training_raw/recap/` 下分开存放待复核的 `pending/` 和已复核的 `reviewed/`，原来的 `training_raw/episode_*` 保持原样。启动前检查采集盘挂载和两个目录的写权限，每轮创建前再检查挂载。加 `--check` 可只查看解析出的路径，不创建目录或试写。

需要自定义时，`--recap DIR` 直接指定录制目录，优先于环境变量 `PI05_RECAP_DIR`。设置该变量也会开启录制。只推理时请取消该变量并省略 `--recap`。

录制开启时使用 RTC v2、默认黄块第一格任务。`cbr/4000` 默认 1800 帧（60 秒），其他权重默认 900 帧（30 秒）。可用 `--max-steps` 调整预算，用 `--gello-port` 指定非默认 USB 设备。先确认回位，填入摆位编号，确认后才执行本轮。用相同编号复测同一个摆位。验证摆位要另选，使用 `--split val`，与 train 采用同一个录制根目录。改变录制模式或数据划分时正常退出会话后重启。

| 按键 | 行为 |
|---|---|
| H | 录制中按一次，标记首次问题并请求暂停策略。已有标记时保留原帧。后端清空动作和 RTC 预取，确认暂停后才打开主手 |
| F | 仅标记首次问题并显示帧号，模型继续执行。需要接管时可直接按 H |
| I | 硬摁开始时轻按一次，结束时再按一次。支持小写 i，可重复标记多段，模型继续执行 |
| Enter | 保持主手静止。夹爪闭合时扣住扳机，打开时松开，按 Enter 确认。夹爪指令和扳机都以 10% 为开关分界，达到即算闭合。接管时保持原指令，扳机切换状态才下发全开或全闭 |
| 空格 | 结束本轮。可以直接保留自主失败，无需接管。人工接管后也以空格结束 |
| R / S / Q | 在本轮结束和标注后，分别执行回位确认、切换权重、退出会话。切换支持同目录步数、`cbr/4000`、`sim/6000`、`mix/4000`、`ft-mix6k/1500`、`v5/配置名/实验名/步数` 和完整路径 |

黄块 RECAP 人工接管时，如果没有现场配置的 `MAX_TCP_X`，新版后端和客户端会在接管前提示人工 X 范围。仅在确认 UR 安全配置和现场工作区允许后按 Enter，此次人工操作不再套用模型的默认 X ≤ −500 mm。UR 位姿和关节检查、显式工作区、最低高度和关节限速仍然生效。旧客户端、旧后端、普通采集和自主推理继续使用原上限。

**现场标硬摁**　轻按两次 I，分别记录起点和终点，按键之间不限制时长。不要长按。接管暂停或结束录制时未闭合的区间会自动收尾。F、H 的首次问题标记独立保留。确认结果后，只要有硬摁区间就按硬摁失败归档，不再重复询问标签。碰沿仍按 y/n 判分。

每次按键的时间和相机帧写入 `events.jsonl`。回合保存时按时间匹配最近已发出并确认的控制指令。`outcome.json` 的 `hard_press_intervals` 例如 `[[120, 145], [260, 271]]`，对应 `applied.csv` 的控制帧，0 起算，含首尾。`hard_press_auto_closed` 表示存在自动收尾。Excel 明细表末列同步显示区间。若两次按键都早于首条控制指令，只保留按键事件。后续使用真机 RECAP 流程重新准备数据时，策略训练会跳过与硬摁区间相交的 50 帧动作窗口。

每轮最多一次接管。人工阶段结束后不自动交还模型，下一轮重新确认。接管后人工动作同样计入步数。串口异常、控制器错误、心跳过期或反馈缺失会停止该轮并标记待检查。未收到暂停确认时不会启用人工控制。没有接管也能正常记录成功和失败。

## 3. 自动汇总 Excel

开启 `--recap` 后，录制结束、现场判分、离线补审都会在录制根目录自动更新 `RECAP实验记录.xlsx`。无需额外安装 Excel 或 Python 包。每次根据 `pending/` 和 `reviewed/` 的已落盘回合重建。每个回合 ID 只占一行，同名权重按完整 SHA-256 分组。表格写入在本轮控制结束后进行。

| 工作表 | 内容 |
|---|---|
| 每次实验记录 | B 列显示测试权重名，Z 到 AC 列记录场次名、场次 ID、实际权重名和控制会话 ID。可筛选场次或点开全局视频、腕部视频和原始目录 |
| 测试场次统计 | 按场次 ID 和完整权重 SHA-256 分组，同一场次切换模型后分别统计。旧数据的场次显示为“历史未标记”，仍计入原有模型统计，不推测场次归属 |
| 模型效果统计 | 合并 train 和 val 的有效回合，分别计算自主成功率和接管率。接管后成功率以接管回合数为分母，无接管时留空。待复核和控制异常单列，不计入分母。不同摆位分布可能影响对比 |
| RECAP 数据库存 | 按 train、val 和回合标签汇总。最终失败指自主和接管后均未成功。真机 train 内经批准且人工段至少 50 帧的回合计为训练候选，导入时仍须通过数据校验 |

Excel 用于查看。手工改表不会回写标签，下次更新会覆盖表内编辑。已打开的表格需重新打开才能看到新结果。若写表失败，终端会提示，原始回合和上一版表格仍保留。下一次保存会重试，缺少判分文件的录制中回合会等到落盘再纳入。也可以随时手动重建。

```bash
python3 examples/ur10e_capture/ur_capture/recap_excel.py /media/changan/RTL9210C/pi_recording/training_raw/recap
```

MuJoCo 在演练目录单独生成 `MuJoCo演练记录.xlsx`。手动重建时传入实际演练目录并加 `--mujoco`。仿真演练不进入真机表或训练候选。

开启 `--recap` 后，即使没有人工接管也会保存本轮录像与日志。先按空格结束或等正常到达步数上限，再判分，选 Q 退出。启动时检查历史回合，每轮保存、复核和退出均在后台验收。重启时从中断回合的已封装分段和日志恢复诊断副本，不自动批准训练。报告位于录制根目录的 `audit/latest.txt` 和 `audit/latest.json`。详见[录制保护与自动验收](../ur10e_recap/FIELD_CHECK.md)和[30 轮摆位图卡](../ur10e_recap/field_cards.html)。

## 4. 标注和训练

1. 结束后先输入 `y` 或 `n`，再输入回合标签。可用编号或中文，也可以直接写其他原因。留空表示未标注，不会自动标为干净。
   - `1 空抓`、`2 干净`、`3 碰沿`、`4 硬摁`、`5 掉落`、`6 倾倒`、`7 超时`、`8 其他`。
   - **硬摁一律算失败**，即使按过 `y` 或已经入槽。碰沿等其他标签保留手动结果。有接管的成功只算辅助成功。人工纠偏审批仍独立进行。
   - `outcome.json` 的 `reported_success` 保留原始判分，`review_label` 记录标签。干净回合的 `first_failure_code` 留空。训练仍取最终的 `autonomous_success` 和 `assisted_success`。历史回合沿用原记录。
2. 人工段只有明确批准后才记为可用纠偏正例。连续人工动作不足 50 帧时只能保留原始记录。短段不补帧，不跨控制来源拼接。等待匹配扳机的时间不填伪造动作。
3. 暂不判分时保留在 `pending/<trial_id>`。主程中断或控制错误也在这里，故障回合不能批准。可先看 `base.mp4`、`wrist.mp4`、`events.jsonl`，再离线复核正常结束的回合。

```bash
python examples/ur10e_capture/ur_capture/recap_record.py "/media/changan/RTL9210C/pi_recording/training_raw/recap/pending/$TRIAL_ID"
```

4. 完成复核的回合进入 `reviewed/<trial_id>`。`meta.json` 保留模型和归一化 SHA-256、配置、摆位、RTC 和 TCP 偏移。`frames.csv` 记录相机帧及单调时钟。`telemetry.csv` 是实测状态，`applied.csv` 是模型坐标系下的控制器回读目标、控制来源、指令时间、回读时间和动作索引。`chunks.jsonl` 保留原始预测和 RTC 前缀。`events.jsonl` 记录标记、暂停、纠偏起止及未确认尾帧数。`outcome.json` 记录判分。未确认执行的预测不会写成训练动作。
5. 导入前将 `RECORDINGS` 指向 `reviewed`，只使用已审核的训练和验证回合。导入端还会检查时间对齐及跨集合摆位泄漏。后续步骤见 [RECAP 与仿真联合训练](../ur10e_recap/README.md)。

```bash
export RECORDINGS="/media/changan/RTL9210C/pi_recording/training_raw/recap/reviewed"
python -m openpi.training.recap.prepare "$RECORDINGS" "$RECAP_REAL"
```

## 5. 离线回归

在 OpenPI 测试环境中执行。测试用模拟相机、模拟控制器、模拟 ROS 回调和临时目录，不加载现场控制设备。

```bash
export PYTHONPATH="$PWD/examples/ur10e_capture:$PWD/src:$PWD/packages/openpi-client/src:$PWD:${PYTHONPATH:-}"
python -m unittest -v examples.ur10e_recap.test_capture examples.ur10e_recap.test_excel examples.ur10e_recap.test_backend examples.ur10e_recap.test_servo_rtc examples.ur10e_recap.test_pipeline examples.ur10e_recap.test_recovery
```

尚需在实际工作站验证 GELLO 串口、控制器回读时延、视频编码负载和 30 Hz 连续性。实际控制信号与模型输出存在延迟，优先核对录像、回读和接管标记是否一致。
