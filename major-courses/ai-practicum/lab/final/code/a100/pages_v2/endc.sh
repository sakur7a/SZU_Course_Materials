#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
for g in 4 5 6 7;do until grep -q "done GPU $g" "run-c$g.log";do sleep 25;done;done
test -e confirm/sealed.json || python -u seal_c.py confirm
