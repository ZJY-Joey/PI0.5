#!/usr/bin/env bash
set -e
source /mnt/data/nas/B_zone_nas/mayukai/jiayi/pi05_ur10e_vegetable/environment/activate-pi05.sh
cd "$PI05_CODE/openpi/examples/ur10e_vegetable"
raw="$PI05_STORAGE/data/pi_recording/training_raw"
output="$PI05_STORAGE/data/pi_recording/lerobot/vegetable_v21_h10"
# This receipt is published only after validation of all raw folders on myk.
while ! test -s "$PI05_STORAGE/sync_checksums/native.done"; do sleep 30; done
test "$(wc -l < "$PI05_STORAGE/sync_checksums/native.done")" -eq 166
if ! test -f "$output/COMPLETE"; then
    python -u export.py "$raw" "$output" episode_manifest.json
fi
python -u verify.py "$output"
