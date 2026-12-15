#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
test -e confirm/sealed.json && test -e sheet/images/v3-test-047.jpg || exit 3
export MINIMUM_FREE=5600
pids=()
for g in 4 5 6 7;do
    python -u guard.py "$g" python -u bound.py evaluate_fix.py confirm "$((g-4))" 4 >> "confirm/eval-$g.log" 2>&1 &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
test "$rc" -eq 0 && python collect.py confirm
