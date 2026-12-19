#!/bin/bash
# Full check against a running server on :8093. Usage: bvcheck.sh [noneedle]
M=qwen4-35b-a3b-strata-256k
O=${RESULTS_DIR:-results}/basalt-$(date +%Y%m%d-%H%M%S).txt; echo $O
B="python3 -I ${BENCH_PY:-bench.py} http://127.0.0.1:8093 qwen4-35b-a3b x"
for i in 1 2; do $B decode 2>&1 | tail -1 | cut -c1-150 >> $O; done
$B prefill 2>&1 | tail -1 | cut -c1-150 >> $O
$B multi 2 2>&1 | tail -1 >> $O
for q in q1_extract q2_code q4_reason q5_tool q9_invoice; do
  echo "## $q" >> $O; $B ask ${BENCH_DIR:-bench}/$q.json think 2>&1 | python3 -c "import json,sys;t=sys.stdin.read()
try:
 d=json.loads(t[t.index(\"{\"):]);s=d[\"summary\"];print(\"tg\",s[\"tg_tps\"],\"wall\",s[\"wall\"],\"|\",(d[\"content\"] or json.dumps(d[\"tool_calls\"]))[:220].replace(chr(10),\" \"))
except Exception: print(\"FAIL\",t[-300:])" >> $O
done
[ "$1" != noneedle ] && { echo "## q6_needle230k" >> $O; $B ask ${BENCH_DIR:-bench}/q6_needle230k.json think 2>&1 | python3 -c "import json,sys;t=sys.stdin.read();d=json.loads(t[t.index(\"{\"):]);s=d[\"summary\"];print(s[\"prompt_n\"],\"pp\",s[\"pp_tps\"],\"tg\",s[\"tg_tps\"],d[\"content\"][:40])" >> $O 2>&1; }
free -g | sed -n 2p >> $O; echo DONE >> $O
