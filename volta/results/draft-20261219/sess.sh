#!/bin/bash
# sess.sh TAG MODEL "FLAGS" [full|quick|gsm] : one exclusive server session on :8103 (run via gpu_run.sh)
TAG=$1; MODEL=$2; FLAGS=$3; MODE=${4:-full}
D=${LAB:-/tmp/basalt-volta-lab}/draft; LOG=$D/srv-$TAG.log; OUT=$D/res.jsonl
[ $(date -u +%H%M) -ge 0350 ] && [ $(date -u +%H%M) -lt 0500 ] && { echo TOO-LATE; exit 4; }
ss -ltnH "sport = :8103" | grep -q . && { echo PORT8103-BUSY; exit 2; }
pgrep -x basalt >/dev/null && { echo BASALT-RUNNING; pgrep -a -x basalt; exit 3; }
cd ${BASALT_DIR:-.}
export BASALT_PLE_GGUF=${ENGRAM_GGUF:-models/engram-BF16.gguf} CUDA_VISIBLE_DEVICES=0
echo "== $TAG $(date -u) model=$MODEL flags=$FLAGS bin=$(md5sum bin/basalt | cut -c1-12)" | tee -a $D/sessions.txt
setsid bin/basalt serve $MODEL --host 127.0.0.1 --port 8103 --ple-io direct --kv int8 --max-running 2 --max-context 262144 --vision dynamic $FLAGS > $LOG 2>&1 < /dev/null &
PG=$!
trap 'kill -- -$PG 2>/dev/null; for i in 1 2 3 4 5 6 7 8 9 10; do sleep 1; kill -0 -- -$PG 2>/dev/null || break; done; kill -9 -- -$PG 2>/dev/null; echo "== end $TAG $(date -u)" | tee -a $D/sessions.txt' EXIT
for i in $(seq 1 100); do sleep 3; curl -sf -m 3 http://127.0.0.1:8103/v1/models >/dev/null && break; kill -0 $PG 2>/dev/null || { echo DIED-START; tail -15 $LOG; exit 1; }; done
grep -E "loaded|kv |placed|draft|mtp|dflash|dmtp|spec|adapt" $LOG | grep -v "^\[server\] live" | head -20 | cut -c1-250
if [ "$MODE" = gsm ]; then
  timeout 900 python3 $D/acc8103.py draft-$TAG 100 2>&1 | tail -3
else
  timeout 1000 python3 $D/dbench.py http://127.0.0.1:8103 $LOG $OUT $MODE $TAG 2>&1 | grep SUMMARY
fi
grep -i -E "error|warn" $LOG | grep -v fallback | head -5 | cut -c1-250
