#!/bin/bash
# multi3.sh N : N concurrent 400-token greedy generations on :8099, prints per-stream and aggregate tok/s
N=${1:-3}; s=$(date +%s.%N)
for i in $(seq 1 $N); do
 curl -s -m 600 http://127.0.0.1:8099/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a detailed essay about the history of topic number $i: bridges, ships, railways, clocks, maps.\"}],\"max_tokens\":400,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" > ${LAB:-/tmp/basalt-volta-lab}/kvfp4/out/m3_$i.json &
done; wait; e=$(date +%s.%N)
python3 - $N $s $e <<"P"
import json,sys,os
n,s,e=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); tot=0
for i in range(1,n+1):
  d=json.load(open(os.environ.get("LAB","/tmp/basalt-volta-lab")+f"/kvfp4/out/m3_{i}.json")); c=d["usage"]["completion_tokens"]; tot+=c
  print(i,c,round(d["timings"].get("predicted_per_second",0),1))
print("aggregate",round(tot/(e-s),1),"tok/s wall",round(e-s,1))
P
