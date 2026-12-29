#!/bin/bash
# Start after the separate training/validation job on the same card.
set -eo pipefail
umask 077
cd "$(dirname "$0")/../../.."
source env.sh
cd pages_v2
A=reviews/dec17
g=$1
case "$g" in 4|5|6|7);;*)exit 2;;esac
export MINIMUM_FREE=5950 WORKSHEET_GPU=$g
python -u guard.py "$g" ./paddle-bound -u "$A/cross.py" >>"$A/cross.log" 2>&1
echo "finished cross $g"
