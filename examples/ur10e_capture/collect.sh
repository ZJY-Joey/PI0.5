#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "用法：$0 [<task> <object>] [--prompt <任务描述>] [--teleop avp|gello] [--data-root <目录>]"
  echo "默认使用 GELLO，任务为把黄色长方块放进槽盒。"
  exit 0
fi

if (( $# == 0 )) || [[ "$1" == --* ]]; then
  set -- place_in_tray yellow_rectangular_block --teleop gello \
    --prompt "Put the yellow rectangular block into the tray." "$@"
else
  if (( $# < 2 )); then
    echo "自定义任务需提供 <task> 和 <object>，可用 --help 查看用法。" >&2
    exit 2
  fi
  task="$1"
  object="$2"
  shift 2
  set -- "$task" "$object" --teleop gello "$@"
fi
exec "$TELEOP_ROOT/scripts/collect.sh" "$@"
