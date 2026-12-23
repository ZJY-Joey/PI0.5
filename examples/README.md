# 示例与数据工具

## UR10e

| 环节 | 青菜入篮 | 黄块入槽 |
| --- | --- | --- |
| 任务实验 | [训练配置与启动](../experiments/ur10e_vegetable/README.md) | [训练配置与启动](../experiments/ur10e_yellow_block/README.md) |
| 数据导出 | [固定布局、All157 和旧三阶段](ur10e_vegetable/README.md) | [第一槽 RTC 划分](ur10e_yellow_block/prepare_rtc.py) |
| 仿真与回放 | [篮筐、干扰物、批量评估](ur10e_basket/README.md) | [插槽与工位回放](ur10e_slot/README.md) |
| 部署入口 | [篮筐启动器](ur10e_basket/start_tmux.sh) | [插槽启动器](ur10e_slot/start_tmux.sh) |

[采集与遥操作](ur10e_capture/README.md)依赖外部驱动和相机服务。两个任务共享[图像处理](../src/openpi/shared/ur10e_cameras.py)和 [LeRobot 写入器](../src/openpi/training/ur10e_export.py)，原始回合的准入与划分由任务代码决定。

两个部署入口各自选择配置、权重和回位参数，复用 [tmux 会话管理](ur10e_common/tmux.sh)和[原有客户端](ur10e_basket/manual_chunk_ur10e.py)。只查看参数时使用 `--help`。直接启动会调用外部服务，`--quit` 会请求机器人停止。仿真使用的网格、夹爪和许可证保留在各自场景目录，打包单个场景时保留其相对路径。

## 上游示例与工具

- [ALOHA 仿真](aloha_sim/README.md)与[真机](aloha_real/README.md)
- [DROID 推理](droid/README.md)与[训练](droid/README_train.md)
- [LIBERO](libero/README.md)、[UR5](ur5/README.md)和[最小客户端](simple_client/README.md)
- [JAX 权重转 PyTorch](convert_jax_model_to_pytorch.py)与[转换命令](../README.md#converting-jax-models-to-pytorch)
