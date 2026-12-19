#!/bin/bash
# qrun.sh KV BENCH [MODEL] [BIN] : one GPU session (under gpu_run.sh): serve KV on 8099 (Q4 pack, 2 slots, standard flags),
# run quality bench BENCH (ruler|kld) into qres/<KV>/<BENCH> for at most QMAX seconds (resumable), stop.
KV=$1; B=$2; MODEL=${3:-models/Qwen4-35B-A3B-NVFP4.basalt}; BIN=${4:-${BASALT_DIR:-.}/bin/basalt}; L=${LAB:-/tmp/basalt-volta-lab}/kvfp4
T=${QTAG:-$KV}; OUT=$L/qres/$T; mkdir -p $OUT $L/qlogs
$L/serve.sh $KV $MODEL 2 $BIN || { $L/stop.sh; exit 1; }
cd ${QUALITY_BENCH_DIR:-quality-bench}; export QB_KEY=x
common=(--url http://127.0.0.1:8099/v1 --model qwen4-35b-a3b --key-env QB_KEY --seed 1234 --concurrency 2)
case $B in
  ruler) timeout ${QMAX:-1080} venv/bin/python ruler.py "${common[@]}" --out $OUT/ruler --plan "${RULER_PLAN:-32k:8,128k:4,230k:3}" ${RULER_LENGTHS:+--lengths "$RULER_LENGTHS"} --limit 0 ;;
  kld)   timeout ${QMAX:-1080} venv/bin/python kld.py "${common[@]}" --out $OUT/kld --mode chat --chunks ${KLD_CHUNKS:-16} --limit 0 ;;
esac >> $L/qlogs/$T-$B.log 2>&1
echo "rc=$? $(date -u +%T)" >> $L/qlogs/$T-$B.log
cp $L/serve.log $L/qlogs/serve-$T-$B-$(date -u +%H%M).log
$L/stop.sh
