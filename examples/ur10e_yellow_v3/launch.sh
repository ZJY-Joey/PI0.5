#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source remote.env
gpu=$1
case "$gpu" in
  6) variant=sim ;;
  7) variant=mix ;;
  *) exit 2 ;;
esac
config=pi05_ur10e_yellow_v3_$variant
run=yellow-block-v3-$variant
checkpoint_base="$PI05_STORAGE/outputs/ur10e_vegetable/yellow_block_v3_calibrated"
root="$checkpoint_base/$config/$run"
weights="$PI05_STORAGE/cache/openpi/openpi-assets/checkpoints/pi05_base_torch"
exec 8>"ppu0$gpu.lock"; flock -n 8 || exit 3
status(){ echo "$(date -Is) $* pid=$$" > "ppu0$gpu.status.tmp";mv "ppu0$gpu.status.tmp" "ppu0$gpu.status"; }
trap 'status failed_line_$LINENO' ERR
if test -s "$root/test_11000.json"; then status already_finished; exit 0;fi
status waiting_for_dataset
until test -s preflight.ok;do sleep 5;done
sha256sum -c --quiet preflight.ok;test -s manifest.json;test -s "$weights/model.safetensors"
status waiting_for_ppu
exec 9>"$PI05_CODE/datasets/.action_expert_ppu_${gpu}.lock"
while true; do
 if flock -n 9;then
   reading=$(/usr/local/cuda/bin/nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
   IFS=, read -r used util <<<"$reading"
   if [[ $used =~ ^[[:space:]]*[0-9]+$ && $util =~ ^[[:space:]]*[0-9]+$ ]] && ((used<500 && util==0));then break;fi
   flock -u 9
 fi
 sleep 30
done
status kernel_check
export CUDA_VISIBLE_DEVICES="$gpu"
python -u - <<'PY'
import torch
assert torch.cuda.device_count()==1
torch.manual_seed(42)
x=torch.randn(32,32,dtype=torch.bfloat16,device="cuda")
assert torch.isfinite(x@x).all()
from openpi.training.yellow_v3 import weighted_rtc

# Exercise the same prefix mask, per-step weights, reduction and backward kernels
# as training. The PPU runtime exposes the torch.cuda interface.
class Probe:
    def sample_rtc_delay(self, n, device):
        return torch.full((n,), 5, device=device)

    def __call__(self, obs, actions, **kwargs):
        return actions.square()

a = torch.ones((32,50,7),device="cuda")
a[24:] = 3
a.requires_grad_()
w = torch.ones((32,50),device="cuda")
w[:,10] = 0
loss = weighted_rtc(Probe(),None,a,w,mixed=True)
loss.backward()
torch.cuda.synchronize()
assert abs(loss.item() - 3.) < 1e-5 and torch.isfinite(a.grad).all()
assert not a.grad[:,:5].any() and not a.grad[:,10].any()
print(torch.cuda.get_device_name(0),torch.__version__, "RTC probe passed", loss.item())
PY
resume=()
for ck in "$root"/[0-9]*;do
 if test -s "$ck/model.safetensors" && test -s "$ck/optimizer.pt";then resume=(--resume);break;fi
done
status training
python -u openpi/scripts/train_pytorch.py "$config" --exp-name "$run" --pytorch-weight-path "$weights" \
 --checkpoint-base-dir "$checkpoint_base" --no-wandb-enabled "${resume[@]}"
for s in 5000 7000 9000 11000; do
 for f in model.safetensors metadata.pt optimizer.pt;do test -s "$root/$s/$f";done
done
test -s "$root/test_11000.json"
status completed
