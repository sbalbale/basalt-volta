#!/bin/bash
# cmp.sh TAG KV MODEL SLOTS [BIN] [noneedle]: one GPU session (run under gpu_run.sh): serve on 8099, smoke, bvcheck (+needle230k), streams, GSM8K 100
TAG=$1; KV=$2; MODEL=$3; SLOTS=$4; BIN=${5:-/opt/basalt-volta/bin/basalt}; L=/opt/basalt-volta-lab/kvfp4; ts=$(date -u +%Y%m%d-%H%M)
out=$L/out/cmp-$TAG-$ts.txt; export OUTF=$L/out/bv-$TAG-$ts.txt
{ echo "== $TAG kv=$KV model=$MODEL slots=$SLOTS bin=$(md5sum $BIN | cut -c1-12) $(date -u)"
  $L/serve.sh $KV $MODEL $SLOTS $BIN || { $L/stop.sh; exit 1; }
  EL=$(grep -o "engine log: .*" $L/serve.log | cut -d" " -f3 | head -1); N0=$(wc -l < $EL); echo "enginelog $EL from $N0"
  $L/smoke.sh
  grep -E "loaded|kv |placed" $L/serve.log | head -4
  bash $L/bvcheck.sh $6; cat $OUTF
  echo "== needle repeat (prefix cached: decode at depth with a settled cache)"; for r in 1 2; do python3 -I /opt/llama-qwen4/scripts/bench.py http://127.0.0.1:8099 qwen4-35b-a3b x ask /opt/llama-qwen4/bench/q6_needle230k.json think 2>&1 | tail -1 | cut -c1-120; grep "pp=222206" $L/serve.log | tail -1 | cut -c1-200; done
  echo "== streams"; $L/multi3.sh 1; $L/multi3.sh 2; [ "$SLOTS" -ge 3 ] && $L/multi3.sh 3
  echo "== gsm8k"; python3 $L/acc.py $TAG 100 2>&1 | tail -3
  echo "== hit/pcie"; grep "s1 done\|s2 done\|s3 done" $L/serve.log | tail -6
  echo "== engine slots"; tail -n +$N0 $EL | grep -E "expert cache auto|elastic KV|expert cache [0-9]+ slots|decode expert cache hit rate|prompt path borrows" | grep -v "lends" > $L/out/eng-$TAG-$ts.txt
  grep -E "expert cache auto|elastic KV: [0-9]+ cells backed per|expert cache [0-9]+ slots|about" $L/out/eng-$TAG-$ts.txt | head -5
  python3 - $L/out/eng-$TAG-$ts.txt <<"P"
import re,sys
s=[int(m.group(1)) for l in open(sys.argv[1]) for m in [re.search(r"the expert cache \d+ -> (\d+) slots",l)] if m]
h=[float(m.group(1)) for l in open(sys.argv[1]) for m in [re.search(r"hit rate: ([\d.]+)%",l)] if m]
print("slots min",min(s) if s else None,"max",max(s) if s else None,"last",s[-1] if s else None,"| hit-rate lines",len(h),"mean",round(sum(h)/len(h),1) if h else None)
P
  cp $L/serve.log $L/out/serve-$TAG-$ts.log
} > $out 2>&1
$L/stop.sh; echo $out
