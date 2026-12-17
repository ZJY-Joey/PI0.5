#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
for i in $(seq 1 450);do
 if grep -q '^END ' controller.log;then break;fi
 if ! kill -0 "$(cat controller.pid)" 2>/dev/null;then break;fi
 sleep 10
done
sha256sum --quiet --check frozen.sha256
nice -n 10 python3 -B -u audit.py --complete
echo VERIFIED_ALL
