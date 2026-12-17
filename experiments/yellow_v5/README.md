# 黄块入槽 V5 仿真

这套代码保存了两条实际使用的 π0.5 训练流程。机械臂先在 MuJoCo 中自主执行。仿真器记录可还原的物理状态，规则专家从候选时刻回溯接管。通过回放验证的纠偏分支进入 DAgger 训练池，自主执行的原始结果单独计分。

| 版本 | DAgger 流程 | 可用于 RECAP 的记录 |
| --- | --- | --- |
| `mix4k` | 从 Mix 4000 续训，保留 4610 的手动检查点，随后为 5000 至 8000，每 500 步一次 | 保存完整自主轨迹，包含两轮 RECAP 和配对评估 |
| `mix3k` | 从 Mix 3000 续训至 8000，每 500 步一次 | 只保留纠偏需要的稀疏观测，标记为 `usable_for_value=False`。如需 RECAP，需另采完整自主轨迹 |

## 代码入口

- [loop](loop) 负责场景登记、策略执行、专家接管、恢复分支、窗口采样和 AdamW 续训。具体规则见 [branch.py](loop/branch.py) 和 [recovery.py](loop/recovery.py)。每轮以至少 100 条通过校验的主纠偏为目标，自主尝试次数可变。
- [sim](sim) 提供物理回放和轨迹核验。[through_8000](through_8000) 在每段训练和采集后核验检查点、场景和数据池。4k 实验在已完成 5000 步的基础上使用这段续训流程。
- [recap_rounds_v2/chain.py](recap_rounds_v2/chain.py) 等待 8k 采集结束并取得运行锁，按固定验证场景选择 V5 DAgger 权重，然后执行两轮 RECAP。另有 [逐帧标注](recap_value_v2) 和 [增量价值模型检查](recap_fit_v2) 工具。
- [paired100](paired100) 对选中的 DAgger、第一轮和第二轮 RECAP 使用相同的 100 个留出场景。原实验校验选中步数为 6000、500、500。可单独补测 8000 步，`analyze.py --with8k` 会核对场景、初始观测和随机种子后合并。
- 核心实现见 [openpi.training.recap](../../src/openpi/training/recap) 和 [训练说明](../../examples/ur10e_recap/README.md)。

训练只用 D 组，V 组的 16 个固定场景用于选权，H 组留作最终评估。DAgger 全局批次为 32，其中原仿真示范、专家纠偏和真机示范分别占 23、6、3 个窗口，损失权重为 70%、20%、10%。从 4k 版的 6500 步、3k 版的 3500 步开始，6 个纠偏窗口由历史和最新一轮各占 3 个。

| RECAP 轮次 | 补采自主回合 | 最佳 DAgger | 其他历史权重 | 第一轮 RECAP |
| --- | --- | --- | --- | --- |
| 第一轮 | 最佳 DAgger 补采 500 条 | 40% | 60% | 0% |
| 第二轮 | 第一轮入选策略补采 300 条 | 35% | 35% | 30% |

表中比例只作用于自主回合的价值训练帧和策略窗口。每轮重新拟合 201 档价值模型，以本轮新增的有效训练窗口校准优势阈值，目标正例约 40%。两轮策略微调均从同一入选 DAgger 权重启动，各更新 1000 步，在 500 和 1000 步中选优。第二轮使用累计数据重新标注。

## 还原代码目录

使用含提交 `67c9c690cac9e2f56af2fdc8606ebdc0041750a0` 的完整 Git 克隆。以下命令只向仓库外的新目录写代码和仓库已有的仿真模型描述，现有目录会被拒绝。准备过程只需要 Python、Git 和 tar，不会启动训练。

```bash
work=$(mktemp -d)
python3 experiments/yellow_v5/stage.py mix4k "$work/mix4k"
python3 experiments/yellow_v5/stage.py mix3k "$work/mix3k"
```

DAgger 的 `repo/` 从上述提交和两份补丁生成，支持从 V4 Mix 恢复优化器。脚本校验训练入口与采样模块的 SHA-256。3k 版额外应用 [mix3k.patch](patches/mix3k.patch)，输出 `dagger_loop/`、`dagger_sim/` 和 `dagger_pipeline/`。4k 版的 `recap_rounds_v2/code/` 使用当前提交中的 RECAP 实现，只接受 V5 DAgger 父权重。两个 Python 导入环境分别由各自的 `env.sh` 设置。

## 运行前提与检查

实际训练依赖外部实验目录。仓库不附带模型检查点、优化器状态、数据集、场景样本、运行日志或验证凭据。仅准备代码后，启动脚本会因缺少这些输入而停止。

1. 指定 `YELLOW_V5_HOST`、`YELLOW_V5_RUN`（运行目录的绝对路径）和 `YELLOW_V5_ACTIVATE`（绝对路径的 Bash 环境脚本）。激活脚本需提供 Python 3.12、项目的 PyTorch 与 Transformers 环境、MuJoCo 3.5.0、PyAV、`PI05_STORAGE`、`YELLOW_ROOT` 和 `YELLOW_CACHE`。额外的仿真 Python 依赖路径可用 `YELLOW_V5_SIM_DEPS` 指定。正式任务沿用设备 4 至 7。
2. 提供对应 Mix 权重与 `m3.json` 或 `m4.json` 校验清单、原始示范缓存、`screen.csv`、`starts/splits.csv` 和场景文件。3k 版还校验 `provenance/` 中的配置和验证集，预检使用 `YELLOW_V5_MIX4K_RUN` 指向原 4k 实验。4k 版依赖原始 `bootstrap31.json`、4610 步检查点和 `checkpoint_now/verified.json`。
3. 按实际部署重新验证输入、代码和环境。保留启动入口的预检记录、`active.sha256` 或 `dagger-active.sha256`、各阶段的 `pipeline.sha256` 和评估的 `frozen.sha256` 校验。路径或代码变化后需重新核验。准备脚本不会生成通过凭据。
4. CPU 功能测试见 [RECAP 训练说明](../../examples/ur10e_recap/README.md)。在准备好的 4k 运行目录中，加载 `recap_rounds_v2/env.sh`，将 `$RUN/recap_value_v2` 加入 `PYTHONPATH` 后可运行 `python "$RUN/recap_fit_v2/check_fit.py"`。这个测试用临时样本检查冷启动、增量拟合和优势标签。`check_rounds.py` 的完整测试另需历史回合与父权重。
