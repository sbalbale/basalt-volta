#!/bin/bash
# serve.sh KV MODEL SLOTS [BIN] : start basalt on :8099 (web :8100) with the standard comparison flags; writes pid to srv.pid
KV=$1; MODEL=$2; SLOTS=$3; BIN=${4:-${BASALT_DIR:-.}/bin/basalt}; L=${LAB:-/tmp/basalt-volta-lab}/kvfp4
cd ${BASALT_DIR:-.}
# the GPU must be empty (another server outside the lock makes the load fail): wait up to 10 min
for i in $(seq 1 60); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 1000 ] && break; sleep 10; done
[ "$u" -lt 1000 ] || { echo "GPU-BUSY ${u}MiB"; exit 1; }
export BASALT_PLE_GGUF=${ENGRAM_GGUF:-models/engram-BF16.gguf}
CUDA_VISIBLE_DEVICES=0 setsid $BIN serve $MODEL --host 127.0.0.1 --port 8099 --max-running $SLOTS --max-context 262144 \
  --ple-io direct --kv $KV --drafter mtp --vision dynamic --web-host 0.0.0.0 --web-port 8100 > $L/serve.log 2>&1 < /dev/null &
echo $! > $L/srv.pid; P=$!
# memguard: only this server
( while kill -0 $P 2>/dev/null; do a=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo); [ "$a" -lt 1500 ] && { echo "$(date +%T) memguard kill $P" >> $L/serve.log; kill -9 $P; }; sleep 1; done ) &
for i in $(seq 1 120); do sleep 3; curl -sf -m 3 http://127.0.0.1:8099/v1/models >/dev/null && { grep -q "\] loaded " $L/serve.log && { echo UP; exit 0; }; grep -q "out of memory" $L/serve.log && { echo LOAD-FAILED; grep -m2 "out of memory" $L/serve.log | cut -c1-200; exit 1; }; }; kill -0 $P 2>/dev/null || { echo DIED-START; tail -15 $L/serve.log; exit 1; }; done
echo TIMEOUT; exit 1
