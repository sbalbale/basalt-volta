# dbench.py URL SERVERLOG OUTJSONL MODE(full|quick|gsm) TAG
import json, sys, time, threading, urllib.request, re, statistics as st
URL, LOG, OUT, MODE, TAG = sys.argv[1:6]
B = "/opt/llama-qwen4/bench"
logpos = [0]
def newdone():
    with open(LOG, errors="replace") as f:
        f.seek(logpos[0]); t = f.read(); logpos[0] = f.tell()
    res = []
    for l in t.splitlines():
        if " done " in l and "tg=" in l:
            m = {k: re.search(k + r"=([\d.]+)", l) for k in ("acc", "dl", "hit")}
            tg = re.search(r"tg=(\d+) ([\d.]+)t/s", l)
            res.append({k: float(v.group(1)) for k, v in m.items() if v} | ({"tg_n": int(tg.group(1)), "tg_tps": float(tg.group(2))} if tg else {}))
    return res
def chat(content, mt, think=False, extra=None):
    body = {"model": "x", "messages": [{"role": "user", "content": content}], "max_tokens": mt, "temperature": 0,
            "cache_prompt": False}
    if not think: body["chat_template_kwargs"] = {"enable_thinking": False}
    if extra: body.update(extra)
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=900) as f: d = json.load(f)
    tm = d.get("timings", {}); u = d.get("usage", {})
    return {"n": u.get("completion_tokens"), "pp": u.get("prompt_tokens"), "srv_tg": tm.get("predicted_per_second"),
            "dacc": tm.get("draft_n_accepted"), "dn": tm.get("draft_n"), "wall": round(time.time() - t0, 2),
            "head": (d["choices"][0]["message"].get("content") or "")[:60]}
def rec(phase, **kw):
    kw.update(tag=TAG, phase=phase); open(OUT, "a").write(json.dumps(kw) + "\n"); print(json.dumps(kw), flush=True)
q = {k: json.load(open(f"{B}/{k}.json")) for k in ("q1_extract", "q2_code", "q4_reason", "q5_tool")}
DEC = "Write a detailed, long essay about the history of the printing press and its effects on European society. Do not stop early."
P = [("q1", q["q1_extract"]["content"], False, None), ("q2", q["q2_code"]["content"], False, None),
     ("q4t", q["q4_reason"]["content"], True, None), ("q5", q["q5_tool"]["content"], False, q["q5_tool"].get("extra")),
     ("essay", DEC, False, None)]
newdone()
chat("hi", 8); chat(DEC, 256); newdone()
reps = 3 if MODE == "full" else 1
for rep in range(reps):
    for name, c, th, ex in P:
        r = chat(c, 512, th, ex); rec("single", p=name, rep=rep, **r, log=newdone())
for rep in range(reps):
    res = [None, None]
    def w(i): res[i] = chat(DEC + f" Variant {i}.", 512)
    t0 = time.time(); th = [threading.Thread(target=w, args=(i,)) for i in range(2)]; [t.start() for t in th]; [t.join() for t in th]
    wall = time.time() - t0
    rec("dual", rep=rep, agg=round(sum(x["n"] for x in res) / wall, 1), streams=res, log=newdone())
txt = json.load(open(f"{B}/p20k.json"))["text"]
for rep in range(reps):
    c = f"[run {TAG} {rep} {time.time()}]\n" + txt.replace("Summarize in 3 bullet points what the files above are about.",
        "Describe in detail, file by file, what the files above are about.")
    r = chat(c, 384); rec("long", rep=rep, **r, log=newdone())
# summary
rows = [json.loads(l) for l in open(OUT) if json.loads(l).get("tag") == TAG]
def med(xs): return round(st.median(xs), 1) if xs else None
summ = {"tag": TAG, "phase": "summary"}
for name in [p[0] for p in P]:
    rs = [r for r in rows if r["phase"] == "single" and r["p"] == name]
    summ[name] = med([r["srv_tg"] for r in rs])
    summ[name + "_acc"] = med([r["log"][0].get("acc", 0) for r in rs if r["log"]]); summ[name + "_dl"] = med([r["log"][0].get("dl", 0) for r in rs if r["log"]])
    summ[name + "_hit"] = med([r["log"][0].get("hit", 0) for r in rs if r["log"]])
summ["single_mean"] = round(st.mean([summ[p[0]] for p in P]), 1)
summ["dual"] = med([r["agg"] for r in rows if r["phase"] == "dual"])
lr = [r for r in rows if r["phase"] == "long"]
summ["long"] = med([r["srv_tg"] for r in lr]); summ["long_acc"] = med([r["log"][0].get("acc", 0) for r in lr if r["log"]])
summ["long_dl"] = med([r["log"][0].get("dl", 0) for r in lr if r["log"]]); summ["long_hit"] = med([r["log"][0].get("hit", 0) for r in lr if r["log"]])
open(OUT, "a").write(json.dumps(summ) + "\n"); print("SUMMARY", json.dumps(summ))
