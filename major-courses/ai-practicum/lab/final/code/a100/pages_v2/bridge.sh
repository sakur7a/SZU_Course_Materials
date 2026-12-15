#!/bin/bash
set -eo pipefail
cd /home/course/course/runner/ai_loop;source env.sh;cd pages_v2
g=$1
case "$g" in 4|5|6|7);;*)exit 2;;esac
export WORKSHEET_GPU=$g MINIMUM_FREE=5800
python -u guard.py "$g" python -u bound.py bridge.py >>bridge.log 2>&1
python -u guard.py "$g" ./paddle-bound -u bound.py api_deploy.py >>deploy.log 2>&1
echo 'BRIDGE VERIFIED'
