# changan 移动硬盘版
在移动盘的 VLA/pi05/openpi 目录运行以下命令。run-python 会定位当前检出的代码，指定同盘权重缓存，并在 changan 上使用原有系统盘 Python 环境及 MuJoCo 3.5.0 依赖目录。

```bash
./run-python examples/ur10e_slot/run_scene.py --pocket sw --recover
MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false ./run-python examples/ur10e_slot/test_pi05_slot.py --checkpoint checkpoints/pretrained/pi05_base --sizes 33 --pockets sw --steps 5 --out "../results/ur10e_slot/smoke-$(date +%Y%m%d-%H%M%S)"
```

权重实体在项目同级的 cache/openpi/openpi-assets/checkpoints/pi05_base。项目内的 checkpoints/pretrained/pi05_base 使用相对链接。数据放在同级 datasets，运行输出放在同级 results。拔盘前结束使用这些目录的进程并安全卸载。

## 换到另一台兼容 Linux GPU 主机
从硬盘上的 openpi 仓库执行。需要 uv 和可用的 NVIDIA 驱动。首次同步依赖需要联网或已有完整的 uv 缓存。MuJoCo 3.5.0 用独立目录覆盖策略环境中的旧版，保持原项目锁文件可用。
```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/openpi"
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.11
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --target "$HOME/.venvs/openpi-sim-deps" --no-deps 'mujoco==3.5.0'
./run-python -c 'import jax,mujoco,openpi; print(jax.devices(), mujoco.__version__, openpi.__file__)'
```
