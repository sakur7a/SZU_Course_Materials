#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
g=$1
case "$g" in 5) start=0;; 7) start=1;;*)exit 3;;esac
export MINIMUM_FREE=5800
for ((i=start;i<12;i+=2));do
  if ((i%4==0 || i%4==3)); then order="feedback random matched";else order="random feedback matched";fi
  for arm in $order;do
    file="shift/$i-$arm.log"
    if [ -e "$file" ] && grep -q '^LOCKED ' "$file";then continue;fi
    echo "GPU $g $i $arm $(date -Is)"
    python -u guard.py "$g" python -u bound.py shift.py "$i" "$arm" >> "$file" 2>&1
  done
done
echo "done GPU $g"
