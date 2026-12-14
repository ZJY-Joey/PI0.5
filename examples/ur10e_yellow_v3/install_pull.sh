#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unit=pi05-yellow-block-v3-1-pull
dir="$HOME/.config/systemd/user"
install -Dm644 pull.py "$HOME/.local/share/$unit/pull.py"
mkdir -p "$dir"
cat > "$dir/$unit.service" <<'UNIT'
[Unit]
Description=Verify and retrieve completed yellow-block V3 checkpoints
[Service]
Type=oneshot
ExecStart=/usr/bin/python3 %h/.local/share/pi05-yellow-block-v3-1-pull/pull.py
TimeoutStartSec=infinity
UNIT
cat > "$dir/$unit.timer" <<'UNIT'
[Unit]
Description=Poll MYK for yellow-block V3 checkpoints
[Timer]
OnActiveSec=5s
OnUnitInactiveSec=60s
AccuracySec=1s
[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now "$unit.timer"
