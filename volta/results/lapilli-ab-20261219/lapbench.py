# lapbench.py PORT SRVLOG OUT TAG MODE [REPS]: per-request decode numbers from the server's done line and the engine's
# decode timing line.  MODE: draft (q1 q2 q4t q5 essay code fr zh), decode (essay), multi (2 concurrent essays)
import json, sys, time, threading, urllib.request, re, os
PORT, SRVLOG, OUT, TAG, MODE = sys.argv[1:6]
REPS = int(sys.argv[6]) if len(sys.argv) > 6 else 3
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
B = "/opt/llama-qwen4/bench"
ENG = None
for l in open(SRVLOG, errors="replace"):
    m = re.search(r"engine log: (\S+)", l)
    if m: ENG = m.group(1); break
pos = {"s": os.path.getsize(SRVLOG), "e": os.path.getsize(ENG) if ENG else 0}
def new_lines():
    out = {}
    for k, f in (("s", SRVLOG), ("e", ENG)):
        if not f: out[k] = []; continue
        with open(f, errors="replace") as h:
            h.seek(pos[k]); t = h.read(); pos[k] = h.tell()
        out[k] = t.splitlines()
    return out
def parse(nl):
    r = {"done": [], "timing": []}
    for l in nl["s"]:
        if " done " in l and "tg=" in l:
            d = {k: float(m.group(1)) for k in ("acc", "dl") if (m := re.search(k + r"=([\d.]+)", l))}
            if (m := re.search(r"tg=(\d+) ([\d.]+)t/s", l)): d.update(n=int(m.group(1)), tps=float(m.group(2)))
            r["done"].append(d)
    for l in nl["e"]:
        if "decode timing" in l and "windows" in l:
            d = {}
            if (m := re.search(r"(\d+) windows", l)): d["win"] = int(m.group(1))
            if (m := re.search(r"avg T ([\d.]+)", l)): d["T"] = float(m.group(1))
            if (m := re.search(r"([\d.]+) tokens/window", l)): d["tpw"] = float(m.group(1))
            if (m := re.search(r"([\d.]+) ms/window", l)): d["msw"] = float(m.group(1))
            r["timing"].append(d)
    return r
def chat(content, mt, think=False, extra=None):
    body = {"model": "x", "messages": [{"role": "user", "content": content}], "max_tokens": mt, "temperature": 0,
            "top_k": 1, "cache_prompt": False}
    if not think: body["chat_template_kwargs"] = {"enable_thinking": False}
    if extra: body.update(extra)
    rq = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=1800) as f: d = json.load(f)
    c = d["choices"][0]["message"]
    return {"wall": round(time.time() - t0, 2), "n": d.get("usage", {}).get("completion_tokens"),
            "text": (c.get("content") or "") + "|" + (c.get("reasoning_content") or "")}
def rec(**kw):
    kw["tag"] = TAG
    open(OUT, "a").write(json.dumps(kw) + "\n")
    print(json.dumps({k: v for k, v in kw.items() if k != "text"}), flush=True)
q = {k: json.load(open(f"{B}/{k}.json")) for k in ("q1_extract", "q2_code", "q4_reason", "q5_tool")}
DEC = "Write a detailed, long essay about the history of the printing press and its effects on European society. Do not stop early."
P = [("q1", q["q1_extract"]["content"], False, None), ("q2", q["q2_code"]["content"], False, None),
     ("q4t", q["q4_reason"]["content"], True, None), ("q5", q["q5_tool"]["content"], False, q["q5_tool"].get("extra")),
     ("essay", DEC, False, None),
     ("code", "Write a complete, well-commented C++17 implementation of a red-black tree with insert, erase, find and an "
              "in-order iterator, plus a small test in main().", False, None),
     ("fr", "Écris un long essai détaillé sur l'histoire de l'imprimerie et ses effets sur la société européenne. "
            "Ne t'arrête pas trop tôt.", False, None),
     ("zh", "请写一篇详细的长文，介绍印刷术的历史以及它对欧洲社会的影响。不要过早结束。", False, None)]
chat("hi", 8); chat(DEC, 128); new_lines()
if MODE == "draft":
    for rep in range(REPS):
        for name, c, th, ex in P:
            r = chat(c, 512, th, ex); time.sleep(0.3); rec(p=name, rep=rep, **r, **parse(new_lines()))
elif MODE == "decode":
    for rep in range(REPS):
        r = chat(DEC, 400); time.sleep(0.3); rec(p="essay", rep=rep, **r, **parse(new_lines()))
elif MODE == "multi":
    for rep in range(REPS):
        res = [None, None]
        def w(i): res[i] = chat(DEC + f" Variant {i}.", 400)
        t0 = time.time(); th = [threading.Thread(target=w, args=(i,)) for i in range(2)]; [t.start() for t in th]; [t.join() for t in th]
        wall = time.time() - t0; time.sleep(0.3)
        rec(p="multi2", rep=rep, agg=round(sum(x["n"] for x in res) / wall, 1), text="", **parse(new_lines()))
