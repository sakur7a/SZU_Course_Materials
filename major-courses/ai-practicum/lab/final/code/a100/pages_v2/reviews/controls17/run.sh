#!/bin/bash
set -eo pipefail
umask 077
cd /home/course/course/runner/ai_loop
source env.sh
cd pages_v2
A=reviews/controls17
g="$1"
case "$g" in 4|5|6|7);;*) exit 2;; esac
export MINIMUM_FREE=5950
for ((i=g-4;i<16;i+=4));do
 case $((i%3)) in
   0) order="proportion sparse lottery";;
   1) order="sparse lottery proportion";;
   2) order="lottery proportion sparse";;
 esac
 for arm in $order;do
   f=$A/$i-$arm.log
   if [ -f "$f" ] && grep -q '^LOCKED ' "$f";then continue;fi
   echo "GPU $g $i $arm $(date -Is)"
   python -u guard.py "$g" python -u bound.py "$A/study.py" "$i" "$arm" >> "$f" 2>&1
 done
done
echo "DONE GPU $g $(date -Is)"
