#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop; source env.sh; cd pages_v2;umask 077
A=reviews/controls17
trap 'touch "$A/audit.stop"' EXIT
rm -f "$A/audit.stop"
python -u "$A/watch.py" >> "$A/audit.log" 2>&1 &
audit=$!
run(){
 local op=$1
 local pids=()
 for g in 4 5 6 7; do
   if [ "$op" = fit ];then
    bash "$A/run.sh" "$g" >>"$A/gpu-$g.log" 2>&1 &
   else
    MINIMUM_FREE=5950 python -u guard.py "$g" python -u bound.py "$A/measure.py" "$g" >>"$A/score-$g.log" 2>&1 &
   fi
   pids+=($!)
 done
 local failed=0
 for id in "${pids[@]}"; do wait "$id" || failed=1;done
 return "$failed"
}
run fit
if [ ! -e "$A/sealed.json" ];then python -u "$A/lock.py";fi
run eval
touch "$A/audit.stop";wait "$audit"
python "$A/pack.py"
echo 'Study verified'
