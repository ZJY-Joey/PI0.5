# Source from a staged run directory. Keep the original host, path and GPU checks explicit.
loop_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || return 1
export RUN="${loop_dir%/*}"
[[ "$RUN" == "${YELLOW_V5_RUN:?}" && "$(hostname)" == "${YELLOW_V5_HOST:?}" ]] || return 1
case "${loop_dir##*/}" in
  loop)        sim_dir="$RUN/sim";        seed=m4 ;;
  dagger_loop) sim_dir="$RUN/dagger_sim"; seed=m3 ;;
  *) return 1 ;;
esac
[[ -s "$RUN/$seed.json" && -d "$sim_dir" ]] || return 1
source "${YELLOW_V5_ACTIVATE:?}" || return 1
mix_root="${PI05_STORAGE:?}/outputs/ur10e_vegetable/yellow_block_v4/pi05_ur10e_yellow_v4_mix/yellow-block-v4-mix"
if [[ "$seed" == m3 ]]; then
  export M3="$mix_root/3000"
else
  export M4="$mix_root/4000"
fi
export CUDA_VISIBLE_DEVICES=4,5,6,7
export PYTHONPATH="$loop_dir:$sim_dir:$RUN/repo/src:$RUN/repo/packages/openpi-client/src:$RUN/repo:$RUN/repo/examples/ur10e_yellow_v4:$RUN/repo/examples/ur10e_slot${YELLOW_V5_SIM_DEPS:+:$YELLOW_V5_SIM_DEPS}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=6 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export WANDB_MODE=disabled
cd "$sim_dir" || return 1
