#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
g=$1
case "$g" in 4|6);;*)exit 3;;esac
for i in {0..7};do
  arm=random
  if (( (g/2+i)%2 )); then arm=feedback;fi
  file="repeat/$i-$arm.log"
  echo "GPU $g $i $arm $(date -Is)"
  python -u guard.py "$g" python -u bound.py repeat.py "$i" "$arm" > "$file" 2>&1
done
echo "done GPU $g"
