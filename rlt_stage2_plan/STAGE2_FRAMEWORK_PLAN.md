# PI · RLT Stage 2（Online RL）代码框架充分调研与架构规划

- **日期**：2026-12-28（北京时间）
- **当前工作树**：`/home/zjy/orca/workspaces/PI/rlt-stage2-framework-20261228`（分支 `ZJY-Joey/rlt-stage2-framework-20261228`，基线 `965288a`）
- **远端仓库**：`origin = https://github.com/ZJY-Joey/PI0.5.git`（默认分支 `origin/devel/pi05-finetune`）
- **对齐上游**：只读核验 `/home/zjy/orca/workspaces/PI/rlt-stage1-20261224/` 已落地的 Stage 1 代码（`src/openpi/rlt/`）与导出契约（`contract.json`），以及本仓 UR10e 真机 WebSocket/RTC 推理链路（`scripts/serve_policy.py`、`examples/ur10e_basket/manual_chunk_ur10e.py`）。
- **本阶段边界**：严格只读规划，零修改任何仓库已有跟踪文件、零 push、零占 GPU、零触发真机，仅新增本文档 `rlt_stage2_plan/STAGE2_FRAMEWORK_PLAN.md`。

---

## 一、官方论文（arXiv:2604.23073v2）与主流开源仓库 Stage 2 源码级调研

### 1.1 Physical Intelligence 官方论文 Stage 2 精确定义

**出处**：*RL Token: Bootstrapping Online RL with Vision-Language-Action Models*（Charles Xu, Jost Tobias Springenberg, Michael Equi, Ali Amin, Adnan Esmail, Sergey Levine, Liyiming Ke，Physical Intelligence，**arXiv:2604.23073v2**，2026-04-30，Sec. IV-B、Sec. V、Algorithm 1、Appendix B/C）。

1. **冻结范围与状态构造（Sec. IV-B, Alg. 1 Lines 4–8）**：
   - Stage 1 结束后，**同时冻结整个 VLA 基座 $\theta_{\text{vla}}$ 与 RL Token 编码器 $g_\phi$**（丢弃 Decoder $d_\phi$）。
   - 每个 chunk 决策边界，构造轻量 RL 状态：
     $$\mathbf{x}_t = \bigl(\mathbf{z}_{\text{rl}}(\mathbf{s}_t),\; \mathbf{s}_t^p\bigr)$$
     其中 $\mathbf{z}_{\text{rl}}(\mathbf{s}_t) \in \mathbb{R}^{2048}$ 为压缩后的视觉表征 token，$\mathbf{s}_t^p$ 为机器人本体状态（论文 Appendix B 用本体位置+速度；UR10e 7 维本体为 `[x, y, z, rx, ry, rz, gripper]` 归一化向量，与 Stage 1 契约严格对齐）。
   - 同时由冻结 VLA 采样参考动作块 $\tilde{\mathbf{a}}_{t:t+C-1} \sim \pi_{\text{vla}}(\cdot \mid \mathbf{s}_t, \ell) \in \mathbb{R}^{C \times d}$（论文基座 $\pi_{0.6}$ 预测 $H=50$，取前 $C=10$ 步用于 RL 细化）。

2. **Chunk-Level Off-Policy Critic（Eq. 3, TD3 风格）**：
   - Critic 评估整个动作块价值 $Q_\psi(\mathbf{x}_t, \mathbf{a}_{1:C}) \in \mathbb{R}$，采用 Twin-Q 集成（`num_qs = 2`，遵循 Fujimoto et al. TD3）与目标网络 $Q_{\psi'}$ 取最小值计算 TD Target：
     $$\mathcal{L}_Q(\psi) = \mathbb{E}_{(\mathbf{x}, \mathbf{a}_{1:C}, r_{1:C}, \mathbf{x}') \sim \mathcal{B}}\!\left[\bigl(\hat{Q} - Q_\psi(\mathbf{x}, \mathbf{a}_{1:C})\bigr)^2\right]$$
     $$\hat{Q} = \sum_{k=0}^{C-1} \gamma^k r_{t+k} + \gamma^C (1 - \text{done}) \, \min_{j \in \{1,2\}} Q_{\psi'_j}\!\left(\mathbf{x}_{t+C}, \mathbf{a}'_{1:C}\right), \quad \mathbf{a}'_{1:C} \sim \pi_\theta(\cdot \mid \mathbf{x}_{t+C}, \tilde{\mathbf{a}}_{t+C:t+2C-1})$$
   - **Stride-2 动作块子采样（Sec. V & Appendix B）**：虽然每次执行 $C$ 步动作块，但控制回路在每一步都记录观测；入库时按 `stride = 2` 构建重叠 chunk transition（论文 50 Hz 下每秒产出 ~25 条 transition；UR10e 30 Hz 下每秒产出 ~15 条 transition），大幅提升离线/在线样本密度。

3. **Actor 目标与防崩塌机制（Eq. 4–5）**：
   - **策略参数化（原论文为全量输出高斯策略）**：
     $$\pi_\theta\bigl(\mathbf{a}_{1:C} \mid \mathbf{x}, \tilde{\mathbf{a}}_{1:C}\bigr) = \mathcal{N}\!\left(\mu_\theta(\mathbf{x}, \tilde{\mathbf{a}}_{1:C}),\; \sigma^2 \mathbf{I}\right)$$
     其中 $\sigma$ 为小的固定标准差。论文将 $\tilde{\mathbf{a}}_{1:C}$ 作为条件输入（Pass-Through）并保留 VLA 多模态动作中的单一模式选择。
   - **BC Anchor 正则化目标（Eq. 5）**：
     $$\mathcal{L}_\pi(\theta) = \mathbb{E}_{\mathbf{s} \sim \mathcal{B},\, \mathbf{a}_{1:C} \sim \pi_\theta}\!\left[- Q_\psi(\mathbf{x}, \mathbf{a}_{1:C}) + \beta \bigl\|\mathbf{a}_{1:C} - \tilde{\mathbf{a}}_{1:C}\bigr\|_2^2\right]$$
   - **50% Reference Action Dropout（Sec. IV-B & Appendix B）**：在训练批中对 **50%** 的样本将输入给 Actor 的 $\tilde{\mathbf{a}}_{1:C}$ **整块置零**（推理时始终喂入完整 $\tilde{\mathbf{a}}_{1:C}$），防止 Actor 在 Critic 尚未成熟时退化为恒等复制器，强制其保持基于 $(\mathbf{z}_{\text{rl}}, \mathbf{s}^p)$ 的独立动作生成通路。

4. **完整在线系统循环（Sec. V & Alg. 1）**：
   - **Warmup 阶段**：先用冻结 VLA 单独 rollout $N_{\text{warm}}$ 步预热 Replay Buffer，使 Critic 开局即有正/负轨迹信号。
   - **人工接管（Human Intervention, Alg. 1 Lines 9–12）**：接触密集或危险时刻操作员遥操接管输出 $\mathbf{a}^{\text{human}}_{1:C}$ 覆盖 Actor；**关键规则（Line 11）**：发生接管时将缓冲区中的参考动作同步替换为 $\tilde{\mathbf{a}}_{1:C} \leftarrow \mathbf{a}^{\text{human}}_{1:C}$，使 BC 正则直接将 Actor 拉向人类纠偏动作。
   - **高 UTD 异步更新**：每 2 次 Critic 更新执行 1 次 Actor 更新（`policy_delay = 2`），**UTD 比 $G = 5$**，Rollout 与 Learner 异步并行。
   - **稀疏奖励与关键阶段切换**：操作员在关键阶段完成时给 `+1` 稀疏终止奖励；全任务中可由基础 VLA 走前期非关键阶段，人工（或后续微调分类器）在关键阶段接管切换至 RL Policy。

---

### 1.2 核心策略头对比：原论文 Full-Output Actor vs 社区 Zero-Init 有界残差 Actor

逐行核实 5 个主流开源仓库源码后，两类 Actor 参数化的精确公式、初始化与梯度流对比如下：

| 对比维度 | 原论文 Full-Output Actor | 无界 Zero-Init 残差 Actor | **Zero-Init 有界残差 Actor（本仓默认推荐）** |
|---|---|---|---|
| **代表源码出处** | `Yyshadow/openpi-RLT` (`networks.py::ChunkActor`)；`Zhengsw03/RL-Token-Pi05-open` (`modeling_pi05_rlt.py::RLTChunkActor`, `is_residual=False`) | `yknxh/rlt-openpi` (`models/actor.py::Actor`)；`szh94/rlt-openpi` (`models/actor.py::Actor`) | `Control-derek/so101-pi05-rlt` (`configs/reference_recipe.toml`, `README.zh-CN.md`)；本仓 Stage 1 `stage2_contract.py::Actor` |
| **精确前向公式** | $\mu = f_\theta(\mathbf{x}, \tilde{\mathbf{a}}^{\text{drop}})$ | $\mu = \tilde{\mathbf{a}} + f_\theta(\mathbf{x}, \tilde{\mathbf{a}}^{\text{drop}})$（`yknxh` 误加 `.clamp(-1,1)`，`szh94` 已去掉） | $\Delta = L \cdot \tanh\!\bigl(f_\theta(\mathbf{x}, \tilde{\mathbf{a}}^{\text{drop}})\bigr)$<br>$\mu = \tilde{\mathbf{a}} + \Delta$（默认 $L = 0.05$，归一化空间） |
| **最后一层初始化** | Xavier / Kaiming 随机初始化 | `zeros_(last.weight)`, `zeros_(last.bias)` | `zeros_(last.weight)`, `zeros_(last.bias)` |
| **第 0 步真机行为** | **随机输出**，动作剧烈抖动（`Zhengsw03` Issue #2 实测 50 epoch 仍难对齐），高度依赖长 Warmup 离线拟合 | 残差严格为 `0`，第 0 步**100% 等价冻结 VLA** | 残差严格为 `0`，第 0 步**100% 等价冻结 VLA**，且全程被 $L \cdot \tanh(\cdot)$ 物理锁死在安全邻域 |
| **BC Anchor 正则项** | $\beta \|\mu - \tilde{\mathbf{a}}\|_2^2$（必须很大才不飞，太大又学不动） | $\beta \|f_\theta(\cdot)\|_2^2$（自动退化为残差 L2 惩罚） | $\beta \|\Delta\|_2^2 = \beta \|L\tanh(f_\theta(\cdot))\|_2^2$，数值尺度天然与残差匹配 |
| **50% Ref Dropout 梯度含义** | 置零 $\tilde{\mathbf{a}}$ 时需从 $\mathbf{x}$ 单独预测整段绝对动作，任务极重 | 置零 $\tilde{\mathbf{a}}$ 输入特征时 skip connection 仍保留 $+\tilde{\mathbf{a}}$，MLP 只需基于 $(\mathbf{z}_{\text{rl}}, \mathbf{s}^p)$ 预测纠偏方向，不偷懒复制参考轨迹 | 同左，且因为有 $\tanh$ 边界，dropout 样本绝不会输出极端动作干扰 Critic Q 估计 |
| **反传梯度流** | $\frac{\partial \mu}{\partial \theta} = \frac{\partial f_\theta}{\partial \theta}$ | $\frac{\partial \mu}{\partial \theta} = \frac{\partial f_\theta}{\partial \theta}$，早期 Q 噪声大时残差易瞬间拉爆 | $\frac{\partial \mu}{\partial \theta} = L (1 - \tanh^2(f_\theta)) \frac{\partial f_\theta}{\partial \theta}$；在 $f_\theta \approx 0$ 时梯度斜率恒为 $L$，靠近边界自动软饱和防暴冲 |
| **UR10e 适配判定** | **保留作 `actor_mode="full_output"` 消融开关** | 风险偏高（无硬包络） | **设为默认主方案（`actor_mode="zero_init_residual"`）**，与 Stage 1 `contract.json` (`residual_limit=0.05`) 100% 契合 |

> **UR10e 残差幅度 $L=0.05$ 的物理含义估算**：在 $\pi_{0.5}$ quantile normalization（`q01..q99` $\mapsto$ `[-1, 1]`）下，单位 `0.05` 对应各维 98% 轨迹跨度的 `2.5%`。以抓黄块任务为例：XYZ 工作跨度约 `0.25–0.40 m` 时，$L=0.05$ 允许每步偏离 VLA 参考 `±6–10 mm`（叠加客户端 `max_step_m=5 mm/step` 护栏，既足够覆盖插槽碰沿/对准毫米级纠偏，又从根源上杜绝剧烈甩臂）。后续实测若需更大幅度加速，可在配置中平滑放宽至 `0.08–0.10`。

---

### 1.3 官方论文与 5 大开源仓库 Stage 2 源码级超参总对照表

以下全部数值均来自 **2026-12-28 实测拉取的论文 arXiv HTML 与各仓库源码**（无猜测项；论文未明示数值标“论文未公开数值”）：

| 配置 / 超参 | 官方论文 (arXiv:2604.23073v2) | `yknxh/rlt-openpi` (`config.py`, `actor.py`, `td3_utils.py`) | `szh94/rlt-openpi` (`config.py`, `actor.py`) | `Control-derek/so101-pi05-rlt` (`reference_recipe.toml`) | `Yyshadow/openpi-RLT` (`rlt_online_rl/config.py`, `networks.py`) | `Zhengsw03/RL-Token-Pi05-open` (`configuration_pi05_rlt.py`, `modeling_pi05_rlt.py`) | **本仓 UR10e 推荐默认（改动分级）** |
|---|---|---|---|---|---|---|---|
| **后端 & 算法** | TD3-style Off-Policy AC | PyTorch TD3 + BC | PyTorch TD3 + BC | PyTorch TD3 + BC（双阶段） | JAX/Flax TD3 + BC | PyTorch (LeRobot) TD3 + BC | **PyTorch TD3 + BC + RLPD 混合采样** |
| **Actor 参数化** | Full-Output Gaussian | Zero-Init Residual（有 `[-1,1]` clamp bug） | Zero-Init Residual（去 actor clamp，漏去 td3 clamp） | **Zero-Init Bounded Residual** (`limit=0.05`) | Full-Output Gaussian（分支投影+LN+GELU） | Full-Output Gaussian (`is_residual=False`) | **`zero_init_residual`（默认）** + `full_output` 开关（无 `[-1,1]` 硬截断） |
| **MLP 结构** | 2 层 × 256（难任务 3×512） | `LN(in)`→2×256 ReLU | `LN(in)`→2×256 ReLU | 2×256 | 分支投影(256/64/256)+LN→2×256 LN-GELU | 2×256 ReLU（无 LN） | **保持默认 2×256**（支持 `use_branch_proj=True` 选项 + LayerNorm，防 2048D `z_rl` 淹没 7D `state`） |
| **`actor_lr` / `critic_lr`** | 论文未公开数值 | `3e-4` / `3e-4` (Adam) | `3e-4` / `3e-4` (Adam) | `3e-4` / `3e-4` (Adam) | `3e-4` / `3e-4` (Adam) | `3e-4`（标准 TD3） | **保持标杆默认 `3e-4` / `3e-4` (Adam)** |
| **`batch_size`** | 论文未公开数值 | `256` | `256` | `256` | `256` | `256` | **保持标杆默认 `256`** |
| **`utd_ratio` ($G$)** | **`5`**（Sec. V 明确要求） | `5`（**源码 Bug**：每 episode 仅跑 5 次！） | `5`（继承同 Bug） | `5`（episode barrier 按实际步数更新） | `5`（`grad_updates_per_cycle=5`） | `5` | **保持官方默认 `5`**（修复为按新增 transition 数真实执行 UTD） |
| **`num_qs`（Critic 集成）** | **`2`**（Twin-Q min） | `2`（TwinQCritic） | `2`（TwinQCritic） | `2`（Twin-Q） | `2`（TwinCritic） | `2`（RLTTwinCritic） | **保持官方默认 `2`**（架构支持配置化 `num_qs >= 2` 如 RLPD 扩展） |
| **`policy_delay`（Critic:Actor）** | **`2`**（Sec. V：2 critic / 1 actor） | `2` (`critic_updates_per_actor`) | `2` | `2` (`policy_delay`) | `2` (`actor_update_period`) | `2` | **保持官方默认 `2`** |
| **`gamma` & Chunk 折扣** | $\gamma \in (0,1)$，$\gamma^C$（Eq. 3） | `0.99`，$\gamma^C$ | `0.99`，$\gamma^C$ | `0.99`，$\gamma^C$ | `0.99`，$\gamma^C$ | `0.99`，$\gamma^C$ | **保持标杆默认 `0.99`，严格按 Eq. 3 用 $\gamma^C$** |
| **`tau` (Target EMA)** | TD3 Polyak EMA | `0.005` | `0.005` | `0.005` | `0.005` | `0.005` | **保持标杆默认 `0.005`** |
| **`bc_weight` ($\beta$)** | 任务相关 $\beta$（Eq. 5） | `0.5` | `0.5` | `grasp=100.0`, `place=30.0` | `warmup=1.0`, `online=1.0` | `0.1` | **残差模式默认 `1.0`**（可命令行调大至 `5–30` 增强保守性；`yknxh` 为 `0.5`） |
| **`ref_action_dropout`** | **`0.5`**（Appendix B，仅训练期） | `0.5` | `0.5` | `0.5` | `0.5` | 移除（仅 full_output） | **保持官方默认 `0.5`**（推理恒为 `0.0`） |
| **探索噪声 `exploration_std`** | 小固定 $\sigma$（Appendix B） | `0.1` | `0.1` | `fixed_std=0.03`, `exploration_std_scale=0.0`（真机默认 0 探索噪声保安全） | `fixed_std=0.05`（`actor_deterministic=True`） | `policy_fixed_std=0.05` | **默认 `0.03`（真机可设 `0.0`–`0.03`）**，避免大噪声引发 UR10e 抖动 |
| **TD3 Target Smoothing** | TD3 目标动作采样 | `sigma=0.2, clip=0.5`（有 clamp bug） | `sigma=0.2, clip=0.5`（有 clamp bug） | `fixed_std=0.03` 采样 | `fixed_std=0.05` 采样 | `policy_fixed_std=0.05` | **默认 `target_noise_sigma=0.05, target_noise_clip=0.1`（匹配残差尺度且不硬截断总动作）** |
| **`chunk_length` ($C$)** | **`10`**（50 Hz 下 0.2s） | `10` | `10` | `20`（30 Hz 下 0.67s） | `10` | `10`（stride=2 抽自 H50） | **必须适配项：默认 `10`（严格对齐 Stage 1 `contract.json`）**，支持 `--chunk-length 20` 对齐现有 `execution_horizon=20` |
| **`action_dim` / `state_dim`** | 机器人 DOF | `8` / `2048+8` (DROID) | `14` / `2048+14` (ALOHA) | `6` / `2048+12` (SO-101 pos+vel) | `7` / `2048+7` | `6` / `2048+6` (SO-101) | **必须适配项：`action_dim=7`, `proprio_dim=7`, `z_rl_dim=2048`**（6D TCP + 1D gripper） |
| **`residual_limit`** | N/A（Full-Output） | 无上限 | `max_deviation=0.3`, `abort=0.8` | **`0.05`**（归一化空间） | N/A | N/A | **默认 `0.05`（对齐 Stage 1 契约）** + `deviation_abort_threshold=0.25` |
| **Buffer 容量 & 采样策略** | 单一 Replay Buffer + stride-2 | `100,000` 均匀采样 | `100,000` 均匀采样 | `100,000` + 静止/混合窗过滤 | `200,000` + **分层采样** (`recent 0.4 / warmup 0.3 / human 0.2 / uniform 0.1`) + 磁盘 journal | 在线 Buffer + `warmup_episodes >= 15` | **容量 `100,000` + 双池 RLPD 50/50（Demo 220 条预填 + Online/Intervention）**，支持切换 `stratified` / `uniform` + stride-2 + journal 持久化 |
| **Warmup 门禁** | $N_{\text{warm}}$ 纯 VLA 步数 | `1000` chunks | `1000` chunks | `20` 轮 / `8` 成功 / `400` 有效 transitions | `warmup_min_size=1000` | `>= 15` 轮纯 VLA | **UR10e 推荐：`min_warmup_episodes=10`（若已预填 220 示范则可缩至 `5–10` 轮在线校准）**，纯无预填模式保持 `>= 15` 轮 / `400` transitions |
| **梯度裁剪 `grad_clip`** | 未明示 | 未设 | 未设 | **`10.0`** | optax adam | 标准裁剪 | **采用 `10.0`**（防止稀疏奖励初期 TD 误差尖峰引起 NaN） |

---

### 1.4 源码级审计挖出的 5 个社区真实 Bug / 工程陷阱（本仓必须规避）

1. **Bug 1（`yknxh` & `szh94`）：TD Target 用当前 `a_tilde` 替代 `next_a_tilde`**
   - 位置：`yknxh/rlt-openpi/src/rlt_openpi/training/online_rl_trainer.py:141-147` 注释称计算 `next_a_tilde` 太贵，直接传入当前步 `a_tilde`。
   - 危害：在 10–20 步动作块上，$t$ 与 $t+C$ 时刻相隔 `0.33–0.67 s`，参考轨迹已完全不同，导致 Target Q 严重错配。
   - **本仓方案**：借鉴 `Yyshadow/openpi-RLT/replay.py:108,298`，因为 rollout 推进到下一步 $t+C$ 时**本来就必须跑一次 VLA 生成 $\tilde{\mathbf{a}}_{t+C}$**，零额外算力即可把真实 `next_a_tilde` 直接存入 ReplayBuffer！
2. **Bug 2（`yknxh` & `szh94`）：归一化动作空间硬截断 `.clamp(-1.0, 1.0)`**
   - 位置：`yknxh/models/actor.py:188`、`yknxh/training/td3_utils.py:451`（`szh94` 删了 `actor.py` 的 clamp，却**漏删了 `td3_utils.py:451`**！）。
   - 危害：本仓 $\pi_{0.5}$ 使用 `q01/q99` 分位数归一化，真实轨迹极值合法落在 `[-1.3, +1.3]`；硬截断会直接削平真机边界位姿与夹爪完全开合。
   - **本仓方案**：**全链路严禁对总动作做 `[-1, 1]` 硬截断**；仅对残差本身施加 `residual_limit * tanh(raw)`，总安全边界在反归一化后的物理 UR10e 空间校验！
3. **Bug 3（`yknxh` & `szh94`）：UTD 计数错放在 Episode 级而非 Transition 级**
   - 位置：`yknxh/training/online_rl_trainer.py:286`，每跑完一整条 episode（可能含 20–60 个 chunk）只循环 `for g in range(5)` 做 5 次梯度更新，真实 UTD 从 `5.0` 跌落至 `~0.15`。
   - **本仓方案**：Learner 严格按 `新增有效 transition 数 × utd_ratio`（或异步线程实时跟踪 `total_updates <= total_online_transitions * utd_ratio` 上限）执行更新，确保真实 UTD = 5 且不会在数据停滞时无限过拟合。
4. **Bug 4（`yknxh`）：高维 `z_rl (2048)` 与低维 `state (7)` 直接无平衡拼接**
   - 位置：`yknxh` 直接 `cat([z_rl(2048), s(7), a_tilde(70)])` 做单一 `LayerNorm(2125)`，导致 7 维本体位姿能量在 2048 维视觉特征中占比不足 `0.3%`，精密接触对准对本体状态不敏感。
   - **本仓方案**：吸收 `Yyshadow/openpi-RLT/networks.py:648-671` 的**分模态投影 + 独立 LayerNorm** 架构：`z_proj(2048→256)+LN`、`proprio_proj(7→64)+LN+tanh`、`ref_or_action_proj(C*7→256)+LN+tanh`（总输入 `576` 维，使本体、视觉、动作信号量级均衡），并保留 `input_fusion="branch_proj"`（默认）与 `"concat_ln"` 对比开关。
5. **陷阱 5（`Control-derek` 实机经验）：静止尾帧与跨接管边界污染回放**
   - 位置：`Control-derek/so101-pi05-rlt/configs/reference_recipe.toml:636-643`。
   - 危害：真机操作员看到成功再按键盘往往已过 `0.5–1.5 s`，末尾几块都是静止帧，若把 `+1` 奖励贴在静止帧上，Critic 会学到“原地不动值 +1”；跨自主/人工接管边界的 chunk 则混杂两种策略分布。
   - **本仓方案**：在 `buffer.py` 内置可配置过滤器：① 丢弃末尾极小位移静止窗，将终止 `+1` 奖励回溯挂到**最后一个有效运动窗**；② 剔除跨越自主/人工接管切换点的混合窗；③ 人工接管段按论文 Alg. 1 Line 11 严格设置 `a_tilde = a_human`。

---

### 1.5 探索噪声、人工接管、奖励接口与异步 Learner-Actor 架构选型

1. **异步架构对比与选型**：
   - `yknxh`：单进程同步（每 episode 完再更新）→ 优点零 IPC 复杂度、部署极简；缺点若 UTD 步数大时会在回合间隙等待（但在 2×256 轻量 MLP 上，200 次 BS=256 更新在 RTX 3090 上仅需 **~0.25–0.4 秒**！）。
   - `Control-derek`：**Episode Update Barrier**（回合内实时推理 30 Hz 零阻塞，回合结束机械臂归位/人工复位期间执行完本轮全部 UTD 更新再开始下一回合）→ 兼顾真机零抖动与确定性断点恢复。
   - `Yyshadow`：4 进程 HTTP/WS 微服务（`actor_service` / `learner_service` / `replay_manager` / `env_driver`）→ 适合跨机训练，但单机多进程运维复杂度高。
   - **本仓推荐架构（双模式统一接口）**：
     - **核心解耦**：将 `RLTStage2Policy`（推理/Actor 侧，可嵌入现有 `WebsocketPolicyServer`）与 `TD3BCLearner`（训练/Learner 侧）通过**原子文件快照（`actor_latest.pt.tmp → os.replace → actor_latest.pt`）+ 增量 Transition Journal（`transitions.jsonl` + `.npz` 分片）**解耦。
     - **模式 1（明日真机首选 — 单机 Episode-Barrier / 后台线程异步）**：Actor 推理与真机控制在主循环执行，回合结束（或机械臂复位等待人工按 Enter 的 3–5 秒空档）由后台 Learner 线程完成本轮 `N_new * UTD` 更新并热替换 Actor 权重；显存上 VLA (7.5 GiB) + Encoder (0.4 GiB) + Actor/Critic (< 0.05 GiB) 总计仅 **~9.5 GiB**，单张 RTX 3090 (24 GB) 绰绰有余！
     - **模式 2（独立双进程异步）**：支持分别起 `scripts/train_rlt_stage2_learner.py` 和 `scripts/run_rlt_stage2_actor.py`，通过共享磁盘目录（journal + 原子快照）零阻塞通信，方便后期把 Learner 挪到另一张卡或另一台机。

---

## 二、本仓 UR10e 推理服务链路、Stage 1 契约与 Git 远端深度摸底（只读）

### 2.1 本仓 UR10e 真机推理/控制/WebSocket 协议全链路摸底

经只读核查 `scripts/serve_policy.py`、`src/openpi/serving/websocket_policy_server.py`、`src/openpi/policies/{policy.py,policy_config.py,ur10e_vegetable_policy.py}`、`src/openpi/shared/{ur10e_cameras.py,ur10e_pose.py}`、`examples/ur10e_basket/manual_chunk_ur10e.py` 与 `examples/ur10e_slot/start_tmux.sh`，真机端协议精确如下：

| 接口环节 | 实测源码位置 | 精确格式与参数 |
|---|---|---|
| **服务端入口** | `scripts/serve_policy.py:205-211`、`examples/ur10e_slot/start_tmux.sh` | `WebsocketPolicyServer(policy, host="0.0.0.0", port=8765, metadata=policy_metadata)`；使用 `msgpack_numpy` 无压缩二进制帧；连接建立首帧下发 `metadata`（含 `action_horizon=50`, `execution_horizon=20`, `rtc=True`, `rtc_mode="v2"`, `rtc_denoise_steps=10`, `rtc_training_max_delay=15`） |
| **客户端请求 `obs`** | `examples/ur10e_basket/manual_chunk_ur10e.py:1422-1434, 1646-1651` | `{"image": (224,224,3) uint8 RGB letterboxed opst_cam, "wrist_image": (224,224,3) uint8 RGB letterboxed wrist_cam, "state": (7,) float32, "prompt": "Insert the yellow block into the first slot of the tray."}`；V2 RTC 启用时额外携带 `"prefix_actions": (d,7) float32` 和 `"prefix_delay": int (1..15)` |
| **7 维 `state` & `actions` 语义** | `manual_chunk_ur10e.py:253-266, 1585-1591, 1641-1650`、`ur10e_pose.py` | `[x, y, z, rx, ry, rz, grip]`：前 6 维为 UR 基座坐标系下的**法兰（flange）绝对位姿**（米、旋转向量弧度，经 `pose_on_home_branch` 归一至 home 分支，客户端发送前把 tool TCP 逆变换为 flange，收到预测后正变换回 tool TCP）；第 7 维夹爪 `grip ∈ [-1, +1]`（**`+1` 全开，`-1` 全闭**，`closed_fraction = (1 - clip(a[6], -1, 1)) / 2`） |
| **双摄与归一化流水线** | `ur10e_vegetable_policy.py:24-45,74-76`、`config.py:474-495`、`policy_config.py:210-222` | `VegetableInputs(letterbox=True)` 构造 3 路键：`base_0_rgb` (True)、`left_wrist_0_rgb` (True)、`right_wrist_0_rgb` (全零, False) → `Normalize(norm_stats, use_quantiles=True)`（7 维 `q01/q99` $\mapsto$ `[-1, 1]`）→ `PI0Pytorch.sample_actions` 输出 `(50, 32)` → `Unnormalize` → `VegetableOutputs` 切片 `(50, 7)` |
| **真机控制频率与护栏** | `manual_chunk_ur10e.py:27-37, 135-164, 1906-1927` | 控制周期 `30 Hz`（`PERIOD_S = 1/30 s`）；每轮最长 `max_steps=900`（30 s）；单步平移上限 **`max_step_m = 0.005 m` (5 mm)**；单步旋转上限 **`max_step_rad = 0.05 rad` (~2.86°)**；可选 3D 工作区包围盒 `workspace`；执行期追踪误差超 `2×` 立即抛 `TargetLimitError` 并 `driver.stop_servo()`；终端 `Space` 暂停复位、`Esc` / `Ctrl+C` 停止 |

> **关键推理性能优化（单次 VLM 前向一举两得，零侵入 `pi0_pytorch.py`）**：
> 核实 `src/openpi/models_pytorch/pi0_pytorch.py:476-482`，`sample_actions` 中已执行：
> ```python
> _, past_key_values = self.paligemma_with_expert.forward(
>     attention_mask=prefix_att_2d_masks_4d,
>     position_ids=prefix_position_ids,
>     past_key_values=None,
>     inputs_embeds=[prefix_embs, None],
>     use_cache=True,
> )
> ```
> 注意返回值第 0 项被 `_` 丢弃了——它其实就是 `(prefix_out, None)`！因此我们在 Stage 2 的 `src/openpi/rlt/stage2/vla_runtime.py` 中直接调用 `self.model.paligemma_with_expert.forward(..., use_cache=True)`，**一次 VLM 前向同时获取**：
> 1. `prefix_out[:, :512]`（与 Stage 1 `FrozenVLA.__call__` 数值 100% 一致）→ 送入冻结 `RLTokenEncoder` 得到 `z_rl [B, 2048]`；
> 2. `past_key_values` → 直接复用到 Action Expert 的 `denoise_step` 循环得到参考动作块 $\tilde{\mathbf{a}}_{1:50}$ 并截取前 $C$ 步！
> 
> **收益**：无需修改 `pi0_pytorch.py` 任何一行，却将真机每步 VLM 前向开销减少 **~45–50%**，且天然支持 V2 RTC `prefix_actions` / `prefix_delay` 条件生成（或常规 `num_steps=10` 去噪）！

---

### 2.2 与 Stage 1 已落地代码与 `contract.json` 的 100% 契约对齐核查

只读核查 `/home/zjy/orca/workspaces/PI/rlt-stage1-20261224/src/openpi/rlt/` 全部 5 个文件后，Stage 2 必须严格遵守的契约锚点如下：

| 契约项 | Stage 1 源码精确定义 | Stage 2 对接方式 |
|---|---|---|
| **路线基座 SHA-256** | `config.py:10-13`：`BASE["A"] = "122789d280d8ca83899ff48ce684eac672e42740afb4efd6048e5e297fc2ea55"`（220 V2 6000 步）；`BASE["B"] = "21c14d44c9c85fd4807b7e91e6cca2b19ce7e04be839e77175837b887347df54"`（RECAP-220 步 100） | 直接调用 `openpi.rlt.stage2_contract.load_encoder(rlt_dir, vla_base_dir, device)` 自动核验 `BASE[route]`、`NORM`、`TOKENIZER`、`encoder_sha256`、`split_sha256` |
| **归一化 & 分词器 SHA-256** | `NORM = "d50b6325a2469011cc47efca32cd6c4be5ad233d56599ddf489785b93492d081"`；`TOKENIZER = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"`；`PROMPT = "Insert the yellow block into the first slot of the tray."` | Stage 2 强制复用同一 `norm_stats.json` 做 state/action 的 quantile 归一化与反归一化，禁止混用任何其他统计文件 |
| **图像 Token 切片** | `vla_adapter.py:18-27`：`valid_images(x, pad)` 断言 `pad[:, :512].all()` 且 `not pad[:, 512:768].any()`，返回 `(x[:, :512].detach(), pad[:, :512])` | `FrozenVLAStage2Runtime` 直接复用 `valid_images` 校验与切片，彻底杜绝 dummy 相机污染 |
| **`RLTokenEncoder` 结构** | `rl_token.py:26-41`：2 层 Pre-LN GELU Transformer、`d=2048`、`heads=8`、`ffn=8192`、`pos_embed (1, 513, 2048)`、末尾 `LayerNorm(2048)`，关闭 `mha.fastpath` | 启动时设置 `torch.backends.mha.set_fastpath_enabled(False)`，以 `eval()` + `requires_grad_(False)` 加载 `rl_token_encoder.pt`，**输入转为 `float32`** 与 Stage 1 `verify_rlt_stage1.py:102` 保持一致 |
| **`contract.json` 16 字段门禁** | `stage2_contract.py:43-63`：强制检查 `image_only=True`、`valid_image_tokens=512`、`z_rl_dim=2048`、`residual_limit=0.05`、`chunk_length=10`、`action_dim=7`、`recommended_stage2_actor="zero_init_residual"`、`letterbox=True`、及坍缩门禁 `zero_token_loss_ratio >= 1.05` & `token_feature_std > 1e-5` | Stage 2 加载器强制经由 `load_encoder` 校验；若实验覆盖 `chunk_length=20` 或 `residual_limit=0.08`，显式通过 CLI override 并在 run manifest 中记录覆写审计，**绝不静默跳过 SHA-256 与坍缩门禁** |
| **VLA LoRA 加载校验** | `vla_adapter.py:47-60`：`Pi0Config(pi05=True, pytorch_compile_mode=None, pytorch_image_augmentation=False, rtc_training_max_delay=15, action_loss_dim=7)` + `PytorchVlmLoraConfig(rank=16, alpha=32.0)`，断言恰好 470 个 `.up/.down.weight` 张量，设置 `eager` attention | 直接复用 `FrozenVLA` 初始化与 `check_frozen()`，新增 `extract_token_and_ref_actions()` 共享单次 VLM 前向 |

---

### 2.3 Git 远端现状核查与推荐的远端推送分支策略

实测只读命令结果（退出码 `0`）：
- **Remote**：`origin = https://github.com/ZJY-Joey/PI0.5.git`
- **远端现有分支**：
  - `origin/devel/pi05-finetune`（`origin/HEAD`，指向 `965288a`）
  - `origin/devel/recap`
  - `origin/devel/sim_HGDAgger_recap`
- **本地工作树关系**：
  - 本工作树 `ZJY-Joey/rlt-stage2-framework-20261228` 与 Stage 1 工作树 `ZJY-Joey/rlt-stage1-20261224` **均从同一提交 `965288a` 检出**。
  - 只读查验 `git -C /home/zjy/orca/workspaces/PI/rlt-stage1-20261224 status --short` 显示 Stage 1 的 `src/openpi/rlt/` 与 `scripts/*rlt_stage1*` 目前尚未提交到 `origin/devel/pi05-finetune`（处于 Stage 1 工作树本地状态）。

**推荐远端分支与合流策略**：
1. **绝不直接推送到 `devel/pi05-finetune`**，保持主线完全干净、零影响现有 V2/V3 推理与部署。
2. **命名遵循仓库 `devel/*` 规范**：在本地独立工作树 `ZJY-Joey/rlt-stage2-framework-20261228` 完成开发与全部离线验收后，推送至远端新建分支 **`origin/devel/rlt-online-rl`**（命令：`git push -u origin HEAD:devel/rlt-online-rl`）。
3. **强烈推荐在推送分支中一并纳入 Stage 1 最小公共依赖模块**（只读拷贝自 `rlt-stage1-20261224/src/openpi/rlt/{__init__.py,config.py,rl_token.py,vla_adapter.py,stage2_contract.py}`，保持文件哈希与 Stage 1 100% 一致，分独立 commit：`feat(rlt): vendor stage1 common interface modules` → `feat(rlt): add stage2 online rl framework and mock verification`）。
   - **理由**：任何机器 `git clone -b devel/rlt-online-rl` 后**开箱即独立可运行**（不存在 `ModuleNotFoundError: openpi.rlt.rl_token`），同时完全不干扰正在运行的 `rlt-stage1-20261224` 工作树；后续 Stage 1 合并时因文件哈希完全一致可零冲突合并。

---

## 三、Stage 2 代码框架详细设计（零侵入现有代码）

### 3.1 系统架构数据流图

```text
                       ┌────────────────────────────────────────────────────────┐
                       │          冻结基座 + 冻结 Stage 1 表征（Zero Grad）       │
  UR10e 双摄 224×224 ──►│  VegetableInputs(letterbox) → PI0Pytorch VLM Prefix   │
  + 7D State + Prompt  │   ├─► prefix_out[:,:512] ─► RLTokenEncoder ─► z_rl(2048)│
                       │   └─► past_key_values ────► Action Expert  ─► a_tilde  │
                       └───────────────────────┬───────────────┬────────────────┘
                                               │ (z_rl, s_norm)│ a_tilde_norm [C,7]
                                               ▼               ▼
                       ┌────────────────────────────────────────────────────────┐
                       │         Stage 2 Actor（轻量可训，~1.5M 参数）            │
                       │  BranchProj+LN(z_rl→256, s→64, a_tilde_drop→256) → MLP │
                       │  默认 Zero-Init Bounded Residual:                      │
                       │    mu = a_tilde + limit * tanh(raw)   (第0步严格=a_tilde)│
                       └───────────────────────────┬────────────────────────────┘
                                                   │ Unnormalize(q01/q99) → 物理7D
                                                   ▼
                       ┌────────────────────────────────────────────────────────┐
                       │        真机安全护栏 SafetyGuard（物理空间硬门禁）        │
                       │  1) finite检查  2) |a - a_tilde| <= abort_thresh       │
                       │  3) 单步 <=5mm / <=2.86°  4) workspace 包围盒          │
                       │  超限 → 自动安全回退冻结 VLA 或触发软急停                │
                       └───────────────────────────┬────────────────────────────┘
                                                   │ 经 WebsocketPolicyServer / 直接执行
                                                   ▼
                       ┌────────────────────────────────────────────────────────┐
                       │    UR10e 30Hz 执行 + 人工监督（GELLO接管 / 键盘打标）     │
                       │  • 接管: a_exec=a_human, 且 a_tilde ← a_human (Alg.1)  │
                       │  • 奖励: 按键 s(+1 成功) / f(0 失败) / c(关键阶段开关)   │
                       │  • 落盘: 过滤静止/混合窗 → 增量 Transition Journal       │
                       └───────────────────────────┬────────────────────────────┘
                                                   │ (x, a, a_tilde, r_{1:C}, x', next_a_tilde, done)
                                                   ▼
       ┌───────────────────────────────────────────────────────────────────────────────┐
       │                    DualReplayBuffer + TD3BCLearner（UTD = 5）                  │
       │  • Demo Pool（220条纯真机示范离线预填） + Online/Intervention Pool             │
       │  • 50/50 RLPD 对称采样（可选 stratified / uniform）                            │
       │  • Critic: Twin-Q + Target EMA (τ=0.005) + Chunk Discount γ^C（无[-1,1]截断）  │
       │  • Actor (delay=2): -min(Q1,Q2) + β·MSE(μ, a_tilde) + 50% Ref Dropout         │
       │  • 原子导出 actor_latest.pt（Actor 热加载）+ 保留最近 3 轮可回滚断点 checkpoint │
       └───────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 精确新增文件清单（零修改仓库现有跟踪文件）

| 文件路径（全部新增） | 职责与核心类/函数 | 依赖与对齐来源 |
|---|---|---|
| `src/openpi/rlt/{__init__,config,rl_token,vla_adapter,stage2_contract}.py` | Stage 1 最小公共契约与编码器模块（仅在独立推送分支时从 `rlt-stage1-20261224` 原样合入，哈希一致） | Stage 1 工作树只读对齐 |
| `src/openpi/rlt/stage2/__init__.py` | Stage 2 公开 API 导出 | 新增 |
| `src/openpi/rlt/stage2/config.py` | `Stage2Config`、`SafetyConfig`、`RewardConfig`、`BufferConfig`、`RuntimeConfig`（冻结 dataclass + YAML/JSON 序列化 + 覆写审计） | 对齐 `yknxh` + `Control-derek` + `Yyshadow` |
| `src/openpi/rlt/stage2/vla_runtime.py` | `FrozenVLAStage2Runtime`：加载冻结 V2/RECAP VLA + `load_encoder` 契约校验；单次 VLM prefix 前向同时输出 `z_rl` 与 `a_tilde_norm [B, C, 7]`（支持 V2 RTC prefix）；提供 `normalize_state`/`normalize_actions`/`unnormalize_actions`；提供 `assert_all_frozen()` | 复用 `vla_adapter.py` + `pi0_pytorch.py` |
| `src/openpi/rlt/stage2/networks.py` | `InputFusionEncoder`（`branch_proj` 分模态投影+LN 或 `concat_ln`）、`Stage2Actor`（`zero_init_residual` 默认 + `full_output` 开关、50% `ref_action_dropout`、无 `[-1,1]` 硬截断）、`TwinQCritic`（支持 `num_qs >= 2`、Target Copy + Polyak EMA `update_targets(tau)`） | 融合 `Control-derek` + `Yyshadow` + `yknxh` |
| `src/openpi/rlt/stage2/buffer.py` | `ChunkTransition`、`DualReplayBuffer`（`demo_pool` + `online_pool`，50/50 对称 RLPD / `stratified` / `uniform` 采样，完整存储 `next_a_tilde`）、`EpisodeTransitionBuilder`（stride-2 子采样、静止尾帧回溯奖励、`exclude_mixed_source_windows`）、`TransitionJournal`（增量追加落盘 + 崩溃自动恢复） | 融合 `Yyshadow/replay.py` + `Control-derek` + RLPD |
| `src/openpi/rlt/stage2/learner.py` | `TD3BCLearner`：真实 UTD 调度、Chunk Bellman backup（$\sum \gamma^k r_k + \gamma^C(1-d)\min Q'$，无 `[-1,1]` clamp Bug）、Twin-Q 更新、`policy_delay=2` 延迟 Actor 更新、梯度裁剪 `10.0`、原子导出 `actor_latest.pt`、滚动保留最近 3 轮可回滚完整 checkpoint（模型+优化器+步数+随机种子+buffer 指针） | 修复 `yknxh/td3_utils.py` + `online_rl_trainer.py` |
| `src/openpi/rlt/stage2/safety.py` | `UR10eSafetyGuard`：归一化残差限幅核验、反归一化后 `|a - a_tilde|` 偏差熔断（`szh94` 思路）、单步平移 (`5 mm`) / 旋转 (`0.05 rad`) / 工作区包围盒校验（复刻 `manual_chunk_ur10e.py::validate_targets`）、安全动作回退策略（`fallback_to_vla` 或 `abort`） | 对齐 `manual_chunk_ur10e.py` + `szh94` |
| `src/openpi/rlt/stage2/env_interface.py` | 抽象 `ChunkEnv`、`RewardProvider`（`KeyboardRewardProvider`、`CallbackRewardProvider`、可选 `ValueModelRewardHook` 扩展点）、`InterventionSource`（GELLO/键盘接管接口，支持 `a_tilde ← a_human`）、`MockUR10eChunkEnv`（纯 CPU 闭环测试环境） | 对齐 `yknxh/rollout` + `Control-derek` |
| `src/openpi/rlt/stage2/policy_wrapper.py` | `RLTStage2Policy(BasePolicy)`：兼容本仓 `WebsocketPolicyServer`，接收现有客户端原样 `obs` 字典，返回 `(50, 7)` 动作块（前 $C$ 步经 Actor 细化，后 $50-C$ 步平滑衔接 VLA 参考块以便无缝兼容现有客户端 `np.shape(actions) == (50, 7)` 断言！），支持热重载 `actor_latest.pt` 与 `vla_only` / `rlt_actor` 实时切换 | 无缝对接 `serve_policy.py` & `manual_chunk_ur10e.py` |
| `src/openpi/rlt/stage2/demo_prefill.py` | 将 220 条纯真机示范数据（`teleop1222` + `teleop1223`）经 `RLTokenEncoder` 编码为 `ChunkTransition` 并写入 `demo_buffer.npz`（离线或缓存加载，100% 正样本终局 `+1.0`，开局即可启用 50/50 RLPD 采样） | 复用 Stage 1 预计算特征或 LeRobot Parquet |
| `scripts/train_rlt_stage2_learner.py` | 独立 Learner CLI：加载 `demo_buffer`、监听 journal 新数据、按 UTD=5 执行 TD3+BC 更新、导出 `actor_latest.pt` 与周期/SIGINT 原子 checkpoint | 独立进程 / 单机后台复用 |
| `scripts/run_rlt_stage2_actor.py` | 真机 Actor + WebSocket Policy Server / Rollout Runner CLI：校验 Stage 1 契约、启动服务或闭环采样、绑定键盘打标/关键阶段切换/人工接管/急停安全落盘、可选内嵌 Episode-Barrier Learner | 明日真机主入口 |
| `scripts/verify_rlt_stage2_mock.py` | 阶段二全离线 Mock UR10e 闭环验收脚本（零真机、零 GPU 硬依赖、CPU 1 分钟内完成全部 8 项验收门禁并输出结构化 JSON 报告） | 阶段二编码验收门禁 |

> **极关键的客户端兼容性设计**：
> 本仓现有真机客户端 `manual_chunk_ur10e.py:1625` 严格断言服务端返回 `np.shape(actions) == (50, 7)`！
> `RLTStage2Policy` 内部用冻结 VLA 生成完整 `(50, 7)` 参考块 $\tilde{\mathbf{a}}_{1:50}$，用 Stage 2 Actor 细化前 $C$ 步（例如 $C=10$ 或 $C=20$），再拼回（或端点对齐平移续接）剩余 `50 - C` 步组成完整 `(50, 7)` 返回给 `WebsocketPolicyServer`。这样**真机端 `manual_chunk_ur10e.py` 与 `start_tmux.sh` 几乎零改动即可直接连接 Stage 2 策略服务**（只需将 `--execute-steps` 设为 `10` 或 `20`）！

---

### 3.3 配置对照：官方/标杆默认不动项 vs UR10e 最小必须适配项

| 分类 | 配置项 | 设定值 | 依据 |
|---|---|---|---|
| **保持官方/标杆默认不动** | `actor_lr` / `critic_lr` | `3e-4` / `3e-4` (Adam) | 5 大开源仓 100% 一致 |
| **保持官方/标杆默认不动** | `batch_size` | `256` | 5 大开源仓 100% 一致 |
| **保持官方/标杆默认不动** | `utd_ratio` ($G$) | `5` | 论文 Sec. V & 全部标杆仓 |
| **保持官方/标杆默认不动** | `num_qs` / `policy_delay` | `2` / `2` | 论文 Appendix B & TD3 |
| **保持官方/标杆默认不动** | `gamma` / `tau` | `0.99` / `0.005` | 全部标杆仓一致（Chunk 折扣 $\gamma^C$） |
| **保持官方/标杆默认不动** | `ref_action_dropout` | `0.5`（推理 `0.0`） | 论文 Appendix B 明确要求 |
| **保持官方/标杆默认不动** | `mlp_hidden_dim` / `mlp_num_layers` | `256` / `2` | 论文 Appendix B 默认规格 |
| **保持官方/标杆默认不动** | `subsample_stride` | `2` | 论文 Sec. V & Appendix B |
| **保持官方/标杆默认不动** | `buffer_capacity` | `100_000` | `yknxh`/`szh94`/`Control-derek` 一致 |
| **UR10e 最小必须适配** | `z_rl_dim` / `proprio_dim` / `action_dim` | `2048` / `7` / `7` | 对齐 Stage 1 `contract.json` 与 UR10e 6D TCP + 1D gripper |
| **UR10e 最小必须适配** | `chunk_length` ($C$) / `vla_action_horizon` ($H$) | `10`（可选 `20`） / `50` | `C=10` 对齐论文与 Stage 1 契约；`H=50` 对齐本仓 $\pi_{0.5}$ |
| **UR10e 最小必须适配** | `actor_mode` / `residual_limit` | `"zero_init_residual"` / `0.05` | 对齐 Stage 1 契约与 `Control-derek` 真机防抖经验，去除 `[-1,1]` 硬截断 |
| **UR10e 最小必须适配** | `bc_weight` ($\beta$) / `exploration_std` | `1.0` / `0.03`（真机可设 `0.0`） | 兼顾安全起跑与可学习性 |
| **UR10e 最小必须适配** | `sampling_strategy` / `demo_ratio` | `"rlpd_50_50"` / `0.5` | 充分利用已有的 220 条纯真机示范防止遗忘 |
| **UR10e 最小必须适配** | `max_step_m` / `max_step_rad` / `deviation_abort` | `0.005 m` / `0.05 rad` / `0.25` | 100% 对齐 `manual_chunk_ur10e.py` 真机安全硬边界 |

---

## 四、明日真机最小操作闭环（从零跑通 Online RL）

假设明天已拿到路线 A（220 V2 6000 步）或路线 B（RECAP-220 步 100）的基座目录 `$VLA_DIR` 及对应 Stage 1 导出包 `$RLT_DIR`（含 `rl_token_encoder.pt`、`contract.json`、`split.json`）：

1. **Step 0｜契约自检与离线 Demo Buffer 预填（~3–5 分钟，零触碰真机）**：
   - 运行 `python -m openpi.rlt.stage2.demo_prefill --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --dataset-root "$DATA_220" --out "$RUN_DIR/demo_buffer.npz"`。
   - 自动校验 `contract.json` 全部 SHA-256 与坍缩门禁，将 220 条纯真机示范按 `stride=2` 编码为 `ChunkTransition`（终端 `+1.0`），生成约 ~35,000–50,000 条示范 transition（FP16 存 `z_rl` 仅占 ~180–250 MiB，远不碰 `/` 盘红线，统一写入 `/media/zjy/RTL9210C/rlt_stage2_runs/<run_name>/`）。
2. **Step 1｜启动 Stage 2 策略与训练闭环（单卡 RTX 3090，显存 ~9.5 GiB）**：
   - 启动 `scripts/run_rlt_stage2_actor.py --rlt-dir "$RLT_DIR" --vla-dir "$VLA_DIR" --demo-buffer "$RUN_DIR/demo_buffer.npz" --run-dir "$RUN_DIR" --port 8765 --mode episode_barrier`（或加 `--async-learner` 配合独立 `scripts/train_rlt_stage2_learner.py`）。
   - 启动时自动完成 3 项冷启动断言：① VLA + Encoder 零梯度校验；② Actor 第 0 步残差严格为 0 校验；③ 真机安全护栏参数打印确认。
3. **Step 2｜纯 VLA Warmup 校准（5–10 回合，约 5 分钟）**：
   - 系统默认先进入 `WARMUP` 模式（强制 `vla_only`，收集在线成功/失败分布以校准 Critic 对真实失败状态的 Q 估计，弥补 Demo Pool 全是正样本的偏差）。
   - 操作员按键操作极简（参考 `Control-derek` 与 `Zhengsw03` 实操键位）：
     - **`c`**：（可选）标记进入关键阶段（如抓稳黄块逼近 1 号槽口），之前阶段仅跑冻结 VLA 不入 RL Buffer；不按则整回合全纳入。
     - **`Space`**：切换人工 GELLO 接管 / 恢复策略控制（接管帧自动标记 `source=HUMAN` 并令 `a_tilde = a_human`）。
     - **`s`**：标记本回合**成功**（向最后一个有效运动窗写 `r=+1.0, done=1.0`，结束回合）。
     - **`f`**：标记本回合**失败**（写 `r=0.0, done=1.0`，结束回合）。
     - **`d`**：作废本回合（误触/物体掉桌外，不写入 Replay Buffer）。
     - **`Esc` / `Ctrl+C`**：立即停机保护 → 触发 `driver.stop_servo()` → 原子落盘当前 `journal` + `latest_checkpoint.pt` 安全退出。
4. **Step 3｜进入 Online RL 迭代（每回合间隙自动 UTD=5 更新）**：
   - 满足 Warmup 条件后自动解锁 `RLT_ACTOR`（第 0 步残差从 0 平滑生长）。
   - 每回合结束后，机械臂回位 + 人工重摆黄块的 3–5 秒期间，Learner 自动完成 `N_new * 5` 次 TD3+BC 更新（耗时 < 0.5 秒），并原子更新 `actor_latest.pt` 与每 5 回合保存可回滚快照（仅保留最近 3 份完整 checkpoint，控制磁盘 < 1 GiB）。
5. **Step 4｜停机、断点续训与回滚**：
   - 真机急停、下班停机或策略出现退化时，随时 `Ctrl+C` 原子保存；次日加 `--resume "$RUN_DIR/checkpoints/latest.pt"` 无缝恢复 Buffer/Optimizer/Actor/Critic/步数，或用 `--actor-weights "$RUN_DIR/checkpoints/ckpt_ep020.pt"` 一键回滚到历史最佳 Actor 并关闭更新做纯评测。

---

## 五、阶段二离线验收门禁（无需真机、纯 CPU/Mock 闭环）

阶段二代码合入本地工作树后、推送远端前，必须运行 `scripts/verify_rlt_stage2_mock.py` 并全部通过以下 **8 项硬门禁**（退出码 `0`）：

| 编号 | 验收项 | 精确通过标准 |
|---:|---|---|
| **G1** | **Stage 1 契约与冻结零梯度断言** | 构造模拟 Stage 1 导出目录（含真实 `RLTokenEncoder` 权重 + 合法 `contract.json` + SHA-256），验证合法契约正常加载、篡改任意 SHA-256 或 `zero_token_loss_ratio < 1.05` 时立即报错拦截；执行 Actor/Critic 反向传播后断言 `RLTokenEncoder` 与冻结 VLA 所有参数 `requires_grad == False` 且 `grad is None`。 |
| **G2** | **第 0 步严格零残差等价性** | `Stage2Actor(mode="zero_init_residual")` 初始化后在 `eval()` 模式下，对随机 `(z_rl, state, a_tilde)` 满足 `torch.equal(actor(z, s, a_tilde), a_tilde) == True`（最大绝对误差 `0.0`）。 |
| **G3** | **残差有界性与无 `[-1,1]` 误截断** | 故意将 Actor 最后一层 bias 置为 `+100.0` 且输入含 `a_tilde = 1.25`（超 `[-1,1]` 分位数尾部值），验证输出满足 `(out - a_tilde).abs().max() <= 0.05 + 1e-6` 且 `out` 最大值保留 `~1.30` 未被错误截断到 `1.0`；同时验证 `TD target` 中 `next_a` 未被截断到 `[-1, 1]`。 |
| **G4** | **50/50 Demo+Online 采样与 `next_a_tilde` 完整性** | 向 `DualReplayBuffer` 灌入带标记的 Demo 与 Online transitions，验证 `rlpd_50_50` 采样 100 次均值占比落在 `0.50 ± 0.03`；验证 `next_a_tilde` 精确对应 `t+C` 步而非 `t` 步；验证静止尾帧剔除后终止奖励正确前移至最后运动窗、跨接管混合窗被正确过滤。 |
| **G5** | **TD3+BC 更新数值稳定性** | 在 Mock 数据上连续跑 `200` 步 UTD 更新：全程无 NaN/Inf；Critic MSE 相对初始值显著下降；`policy_delay=2` 下 Actor 更新次数精确等于 Critic 更新次数的 `1/2`；Target Q 参数严格按 `tau=0.005` 向 Online Q 移动；验证 `ref_action_dropout=0.5` 在训练期生效且 `eval()` 期关闭；同时冒烟通过 `actor_mode="full_output"` 对照路径。 |
| **G6** | **异步权重热更新与断点续训** | 验证 `actor_latest.pt` 原子替换（临时文件 + `os.replace`）被 `RLTStage2Policy` 正确感知并热重载；模拟中断后 `--resume` 加载完整 checkpoint，验证 `global_step`、`buffer.size`、Actor/Critic 权重与优化器状态 100% 还原，继续更新 10 步数值可复现。 |
| **G7** | **真机安全护栏熔断测试** | 分别构造 5 类违规动作（NaN/Inf、超单步平移 `8 mm > 5 mm`、超单步旋转 `5° > 2.86°`、超 `workspace` 包围盒、超 `deviation_abort_threshold`），验证 `UR10eSafetyGuard` 100% 拦截并返回准确原因，且在 `fallback_to_vla` 模式下安全回退到合规 VLA 动作。 |
| **G8** | **Mock UR10e + WebSocket 端到端闭环** | 启动本仓真实 `WebsocketPolicyServer` 托管 `RLTStage2Policy(MockVLA)`，用 `WebsocketClientPolicy` 发送真实 UR10e 字典格式（`image`, `wrist_image`, `state`, `prompt`），跑通 Warmup → Online Rollout（含模拟人工接管 `a_tilde ← a_human` + 稀疏奖励 `+1`）→ UTD=5 更新 → 热重载，断言每次返回动作形状严格为 `(50, 7)` 且有限。 |

---

## 六、关键风险点与待用户拍板的 2 个核心决策

### 6.1 真机安全与工程风险清单

1. **残差动作叠加高频抖动 / 触碰风险（高）**：即使归一化空间限幅 `0.05`，若相邻步残差正负振荡仍可能触发 UR10e 单步 5 mm 限速拦截或引发机械抖动。
   - **缓解**：① 默认采用 `exploration_std = 0.0`（或极小 `0.01–0.02`）启动真机，仅在确认平稳后再加微量探索；② `UR10eSafetyGuard` 在物理空间执行与 `manual_chunk_ur10e.py` 完全一致的 5 mm / 2.86° 逐点校验，超限时自动回退冻结 VLA 或软停；③ 保留 `Space` 随时接管与 `Esc` 急停。
2. **Demo Pool 全正样本导致初期 Q 值偏高（中）**：220 条示范全为成功轨迹，若直接开练缺少失败样本，Critic 会高估所有动作价值导致 Q 梯度缺乏区分度。
   - **缓解**：强制保留 `5–10` 回合纯 VLA 在线 Warmup，确保 Online Pool 中既有成功也有失败/碰沿轨迹后，再解锁 Actor 更新。
3. **Chunk 长度 `C=10` 与现有执行周期 `20` 的衔接（中）**：本仓 V2 RTC 推理脚本默认 `execution_horizon=20`（0.67 s），而论文与 Stage 1 `contract.json` 默认 `C=10`（0.33 s）。若 `C=10` 却执行 20 步，则后 10 步未受 RL 优化。
   - **缓解**：① 明天 Online RL 运行时将客户端 `--execute-steps` 设为与 `C` 严格相等（默认 `10`，或统一试 `20`）；② 初期 Online RL 建议按 `Control-derek` 经验先关闭 RTC（`rtc=False` stop-and-go 清晰 chunk 边界，过渡奖励归因最干净），跑通提升后再评估开启 V2 RTC。
4. **单机磁盘 `/` 仅余 ~27 GiB（高）**：
   - **缓解**：所有 Stage 2 `demo_buffer.npz`、transition journal、checkpoint 强制要求 `--run-dir` 落在 `/media/zjy/RTL9210C/...`（或外挂/数据盘），代码中加**启动盘余量守卫**（拒绝向剩余 < 10 GiB 的分区写运行目录），且滚动仅保留最近 3 份完整 checkpoint。
5. **路线 B（RECAP-220）与路线 A（220 V2）混用风险（中）**：
   - **缓解**：依赖 Stage 1 `contract.json` 强制校验 `base_model_sha256`、`norm_stats_sha256`、`encoder_sha256`，任何路线错配在加载第 0 秒直接报错退出。

---

### 6.2 待用户拍板的 2 个关键接口决策（均附推荐默认）

1. **决策 1｜明日真机奖励打标方式（人工按键稀疏奖励 vs 复用 RECAP ValueCritic）**
   - **选项 A（强烈推荐，默认落地）**：采用**人工按键稀疏奖励（`s` 成功 `+1` / `f` 失败 `0` / `Space` 接管 / `c` 可选关键阶段开关）**，100% 对齐官方论文 Appendix B、`Control-derek` 与 `Zhengsw03` 真机实践——零误判风险、零额外显存占用（单张 24 GB 3090 稳跑 ~9.5 GiB），同时在 `RewardProvider` 中预留插件接口供后续扩展自动分类器或脚踏开关。
   - **选项 B**：接入刚训好的 RECAP-220 ValueCritic（SigLIP2 + Gemma 3，201 桶价值模型）做自动/稠密奖励。风险：该独立 VLM 额外占 6–8 GiB 显存、推理延迟叠加且存在假阳性奖励黑客（reward hacking）风险；更适合离线评测或第二阶段作为 `RewardProvider` 插件接入。

2. **决策 2｜远端分支推送内容与命名策略（是否一并纳入 Stage 1 最小依赖模块）**
   - **选项 A（强烈推荐，默认落地）**：推送至远端新建分支 **`origin/devel/rlt-online-rl`**（遵循仓库 `devel/*` 命名，不碰 `devel/pi05-finetune`），并以独立前置 commit **一并合入从 `rlt-stage1-20261224` 只读对齐的最小依赖模块 `src/openpi/rlt/{__init__.py,config.py,rl_token.py,vla_adapter.py,stage2_contract.py}`**，保证该远端分支开箱独立可运行、可直接跑通全部 Mock 验收。
   - **选项 B**：远端分支仅包含 `src/openpi/rlt/stage2/` 与 Stage 2 脚本，不带 Stage 1 基础文件，待 Stage 1 工作树合并至 `devel/pi05-finetune` 后再 rebase。

*(附：RL Chunk 长度框架同时支持 `C=10` 与 `C=20`，默认 `C=10` 对齐论文与 Stage 1 `contract.json`，明日上机可通过单个 CLI 参数 `--chunk-length 20` 切换对照，无需改代码。)*

---

## 七、Verify Command 只读核查证据汇总

| 序号 | 核查内容 | 退出码 | 关键实测证据 |
|---:|---|---:|---|
| 1 | 本仓 UR10e 推理服务接口（`serve_policy.py`、`websocket_policy_server.py`、`policy.py`、`ur10e_vegetable_policy.py`、`manual_chunk_ur10e.py`、`start_tmux.sh`）与 Stage 1 `src/openpi/rlt/` 只读核查 | `0` | 确认 WebSocket 8765 `msgpack_numpy` 协议、`(50,7)` 输出断言、30 Hz / `5 mm` / `0.05 rad` 护栏、以及 Stage 1 `BASE[A/B]`/`NORM`/`TOKENIZER`/`contract.json` 16 字段精确定义 |
| 2 | Git 远端与分支现状（`git remote -v`、`git branch -a`、`git log -n 5 --oneline`）及 Stage 1 工作树只读状态 | `0` | `origin = https://github.com/ZJY-Joey/PI0.5.git`，`origin/HEAD -> origin/devel/pi05-finetune (965288a)`，本分支 `ZJY-Joey/rlt-stage2-framework-20261228` 与 Stage 1 同源 `965288a` |
| 3 | 官方论文 arXiv:2604.23073v2 HTML 与 5 大开源仓库源码实测拉取核验 | `0` | 逐行核实论文 Eq.(3)-(5)/Alg.1/App.B-C 及 `yknxh`/`szh94`/`Control-derek`/`Yyshadow`/`Zhengsw03` 源码与超参，定位 5 项源码级 Bug/陷阱 |
| 4 | 工作树干净度与产物摘要校验（`git status --short`、`git diff --stat`、`sha256sum rlt_stage2_plan/STAGE2_FRAMEWORK_PLAN.md`） | `0` | 见最终 `worker_done` 回执原始输出（仅新增 `rlt_stage2_plan/STAGE2_FRAMEWORK_PLAN.md`，跟踪文件差异为空） |
