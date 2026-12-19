#!/bin/bash
# runs on the V100 host: smoke.sh "<extra serve flags>"
cd ${BASALT_DIR:-.}
p=$(pgrep -x basalt); [ -n "$p" ] && kill $p && sleep 5
for q in $(ss -ltnpH "sport = :8093" | grep -o "pid=[0-9]*" | cut -d= -f2); do kill $q; done; sleep 2
: > /tmp/memguard.log
([ -n "$BLOCK" ] && export CUDA_LAUNCH_BLOCKING=1; CUDA_VISIBLE_DEVICES=0 setsid nohup bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8093 --max-running 1 --max-context 8192 --ple-io direct $1 > /tmp/volta-serve.log 2>&1 < /dev/null &)
sleep 3; (setsid nohup /tmp/memguard.sh >/dev/null 2>&1 &)
for i in $(seq 1 100); do sleep 3; curl -sf -m 3 http://127.0.0.1:8093/v1/models >/dev/null && break; pgrep -x basalt >/dev/null || { echo DIED-START; tail -8 /tmp/volta-serve.log; exit 1; }; done
for q in "What is the capital of France? Answer in one sentence." "Write a Python function that returns the n-th Fibonacci number."; do
  curl -s -m 900 http://127.0.0.1:8093/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"max_tokens\":${MAXT:-60},\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" | python3 -c "import json,sys;t=sys.stdin.read()
try:
 d=json.loads(t);print('OUT:',repr(d['choices'][0]['message']['content'][:300]));print('USAGE:',d.get('usage'),d.get('timings',''))
except Exception: print('RAW:',t[:400])"
done
pgrep -x basalt >/dev/null && echo alive || echo DIED
grep -v "^\[server\] \(legend\|ready\|engine log\)" /tmp/volta-serve.log | tail -12 | cut -c1-250
cat /tmp/memguard.log
