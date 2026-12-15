#!/bin/bash
# One-off dependency chain. Blind photos remain on the workstation until sealing succeeds.
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
until grep -q 'done GPU 5' new5.log;do sleep 40;done
date
bash bridge.sh 5 >bridge-run.log 2>&1 & bridge_pid=$!
until grep -q 'done GPU 7' new7.log;do sleep 40;done
test -e shift/sealed.json || python -u seal.py shift
wait "$bridge_pid"
date
