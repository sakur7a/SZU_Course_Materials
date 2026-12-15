#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
g=$1
case "$g" in 4|5|6|7);;*)exit 3;; esac
export MINIMUM_FREE=5800
for ((i=g-4;i<16;i+=4));do
 case $((i%3)) in
 0) order="quota random prior";;
 1) order="prior quota random";;
 2) order="random prior quota";;
 esac
 for arm in $order;do
    file="confirm/$i-$arm.log"
    if test -e "$file" && grep -q '^LOCKED ' "$file";then continue;fi
    echo "GPU $g $i $arm $(date -Is)"
    python -u guard.py "$g" python -u bound.py confirm.py "$i" "$arm" >> "$file" 2>&1
 done
done
echo "done GPU $g"
