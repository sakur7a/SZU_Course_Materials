#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
tag=$1
case "$tag" in repeat) gpu1=4; gpu2=6; export MINIMUM_FREE=5900;;shift) gpu1=5;gpu2=7;export MINIMUM_FREE=5700;;*) exit 2;;esac
test -e "$tag/sealed.json"
if [[ "$tag" == shift ]]; then test -f sheet/images/v2-test-159.jpg;fi
run() {
  python -u guard.py "$1" python -u bound.py evaluate.py "$tag" "$2" 2 >>"$tag/eval-$2.log" 2>&1
}
run "$gpu1" 0 & a=$!
run "$gpu2" 1 & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
test "$rc" == 0
python collect.py "$tag"
