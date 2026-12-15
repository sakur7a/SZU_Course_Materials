#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
until grep -q 'done GPU 4' old4.log && grep -q 'done GPU 6' old6.log;do
  sleep 40
done
date
if ! test -f repeat/sealed.json; then python -u seal.py repeat;fi
bash score.sh repeat
date
