#!/bin/bash
# lapsess.sh TAG BIN "VAR=x VAR2=y" "EXTRA serve flags" SUITE : one server session on :8121 (run under gpu_run.sh).
# SUITE: comma list of draft,decode,multi,gsm,needle,smoke.  Kills only its own process group.
TAG=$1; BIN=$2; ENVS=$3; EXTRA=$4; SUITE=${5:-decode}
D=/opt/basalt-volta-lab/lap; O=$D/res-$TAG.txt; LOG=$D/srv-$TAG.log; J=$D/res-$TAG.jsonl; PORT=8121
[ "$(date -u +%H%M)" \> "0850" ] && [ "$(date -u +%H%M)" \< "1200" ] && { echo "past 08:50 UTC; not starting"; exit 7; }
if ss -ltnH "sport = :$PORT" | grep -q .; then echo "port $PORT busy"; exit 6; fi
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU busy"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; exit 5; fi
cd /opt/basalt-volta; : > $LOG
echo "== $TAG bin=$BIN $(sha1sum $BIN | cut -c1-12) env=[$ENVS] extra=[$EXTRA] suite=$SUITE $(date -u)" >> $O
env BASALT_PLE_GGUF=/opt/llama-qwen4/models/engram-BF16.gguf CUDA_VISIBLE_DEVICES=0 $ENVS setsid $BIN serve models/Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 --port $PORT --kv int8 --max-running ${MR:-3} --max-context 262144 --drafter mtp --ple-io direct --decode-timing $EXTRA >> $LOG 2>&1 < /dev/null &
PID=$!
stop() { kill -- -$PID 2>/dev/null; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 1; done; kill -9 -- -$PID 2>/dev/null; }
trap stop EXIT
( while kill -0 $PID 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ "$a" -lt 1500 ] && { echo "memguard kill" >> $LOG; kill -9 -- -$PID; }; sleep 1; done ) &
for i in $(seq 1 150); do sleep 2; curl -sf -m 3 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $PID 2>/dev/null || { echo DIED-START >> $O; tail -20 $LOG >> $O; exit 1; }; done
echo "ready after $((i*2))s" >> $O
for s in ${SUITE//,/ }; do
  echo "$s $(date -u +%T)" > $D/stage-$TAG
  case $s in
    draft) python3 -I $D/lapbench.py $PORT $LOG $J $TAG draft ${REPS:-3} >> $O 2>&1 ;;
    decode) python3 -I $D/lapbench.py $PORT $LOG $J $TAG decode ${REPS:-3} >> $O 2>&1 ;;
    multi) python3 -I $D/lapbench.py $PORT $LOG $J $TAG multi ${REPS:-3} >> $O 2>&1 ;;
    gsm) sed "s/8093/$PORT/" /opt/basalt-volta/volta/tools/acc8093.py > $D/acc$PORT.py; python3 -I $D/acc$PORT.py lap-$TAG 100 2>&1 | tail -2 >> $O ;;
    greedy) sed "s/8093/$PORT/" /opt/basalt-volta/volta/tools/acc8093.py > $D/acc$PORT.py; python3 -I $D/acc$PORT.py lap-$TAG 1 2>&1 | tail -1 >> $O ;;
    needle) python3 -I /opt/llama-qwen4/scripts/bench.py http://127.0.0.1:$PORT qwen4-35b-a3b x ask /opt/llama-qwen4/bench/q6_needle230k.json think 2>&1 | python3 -c "import json,sys;t=sys.stdin.read()
try:
 d=json.loads(t[t.index(\"{\"):]);s=d[\"summary\"];print(\"needle230k n\",s[\"prompt_n\"],\"pp\",s[\"pp_tps\"],\"tg\",s[\"tg_tps\"],repr(d[\"content\"][-60:]))
except Exception: print(\"needle FAIL\",t[-300:])" >> $O 2>&1 ;;
  esac
done
grep -a "done " $LOG | sed "s/^\[server\] //" | cut -c1-200 >> $O
echo "DONE $(date -u +%T)" >> $O
