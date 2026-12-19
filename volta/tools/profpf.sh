#!/bin/bash
cd /opt/basalt-volta
for q in $(ss -ltnpH "sport = :8093" | grep -o "pid=[0-9]*" | cut -d= -f2); do kill $q; done; pgrep -x basalt | xargs -r kill; sleep 3
(setsid nohup nsys profile -t cuda --cuda-graph-trace=node --duration ${DUR:-110} -o /tmp/prof/srv -f true bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8093 --max-running 2 --max-context 262144 --kv int8 --drafter mtp --ple-io direct $1 > /tmp/prof/srv.log 2>&1 < /dev/null &)
for i in $(seq 1 60); do sleep 2; curl -sf -m 3 http://127.0.0.1:8093/v1/models >/dev/null && break; done
python3 -I /opt/llama-qwen4/scripts/bench.py http://127.0.0.1:8093 qwen4-35b-a3b x prefill | tail -1; touch /tmp/prof/pf.done
while pgrep -x nsys >/dev/null; do sleep 3; done
