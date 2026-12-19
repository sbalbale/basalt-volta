#!/bin/bash
cd /opt/basalt-volta
for q in $(ss -ltnpH "sport = :8093" | grep -o "pid=[0-9]*" | cut -d= -f2); do kill $q; done; pgrep -x basalt | xargs -r kill; sleep 3
(setsid nohup nsys profile -t cuda --cuda-graph-trace=node --duration ${DUR:-110} -o /tmp/prof/srv -f true bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8093 --max-running 1 --max-context 8192 --ple-io direct $1 > /tmp/prof/srv.log 2>&1 < /dev/null &)
for i in $(seq 1 60); do sleep 2; curl -sf -m 3 http://127.0.0.1:8093/v1/models >/dev/null && break; done
python3 -I /opt/llama-qwen4/scripts/bench.py http://127.0.0.1:8093 qwen4-35b-a3b x decode | tail -1
while pgrep -x nsys >/dev/null; do sleep 3; done
nsys stats -r cuda_gpu_kern_sum -f csv -o /tmp/prof/ks /tmp/prof/srv.nsys-rep >/dev/null 2>&1
python3 - <<P
import csv
r=list(csv.DictReader(open("/tmp/prof/ks_cuda_gpu_kern_sum.csv")))
for x in r[:22]: print(x["Time (%)"], round(int(x["Total Time (ns)"])/1e6), x["Instances"], round(float(x["Avg (ns)"])/1e3,1), x["Name"][:95])
P
