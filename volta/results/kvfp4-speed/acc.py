# accuracy probe: greedy outputs for 20 fixed prompts + GSM8K first N (thinking off). usage: acc.py <tag> [N]
import json, re, sys, time, urllib.request
URL, KEY, MODEL = 'http://127.0.0.1:8099/v1/chat/completions', 'x', 'qwen4-35b-a3b'
D = '/opt/strata-main/test/acc'
def chat(msg, mt):
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': msg}], 'max_tokens': mt, 'temperature': 0,
            'top_k': 1, 'top_p': 1, 'reasoning_effort': 'none', 'stream': False}
    r = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
    with urllib.request.urlopen(r, timeout=600) as f:
        return json.load(f)['choices'][0]['message'].get('content') or ''
P = ['Explain how a heat pump works in 4 sentences.', 'Write a Python function that returns the n-th prime number.',
 'What is the capital of Australia, and why is it not Sydney?', 'Translate into French: The meeting was moved to Thursday because of the storm.',
 'List the planets in order from the Sun with one fact each.', 'Write a haiku about a server rack at night.',
 'A train leaves at 3:40 pm and the trip takes 2 h 55 min. When does it arrive? Show the steps.', 'Summarize the causes of World War I in one paragraph.',
 'Write a SQL query: top 5 customers by total order value, from tables customers(id,name) and orders(id,customer_id,amount).',
 'Explain the difference between TCP and UDP for a beginner.', 'Give a JSON object describing a book with title, author, year, and three tags.',
 'What is 17 * 23 + 144 / 12? Show work.', 'Write a short professional email declining a meeting invitation.',
 'Explain what a mixture-of-experts language model is.', 'Write a bash one-liner that finds the 10 largest files under /var.',
 'What are the main differences between DDR4 and DDR5 memory?', 'Explain photosynthesis to a 10-year-old.',
 'Write a regex that matches a US ZIP code (5 digits or ZIP+4).', 'Describe the plot of Romeo and Juliet in three sentences.',
 'Name three sorting algorithms and their average time complexity.']
tag, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
out = {'greedy': [], 'gsm': []}
t0 = time.time()
for p in P: out['greedy'].append(chat(p, 200))
qs = [json.loads(l) for l in open(D + '/data/gsm8k_test.jsonl')][:N]
ok = 0
for q in qs:
    a = chat(q['question'] + "\nSolve it step by step, briefly. End with a final line 'Answer: <number>'.", 700)
    m = re.findall(r'Answer:\s*\**\s*\$?(-?[\d,]*\.?\d+)', a)
    pred = m[-1].replace(',', '').rstrip('.') if m else None
    gold = q['answer'].split('####')[-1].strip().replace(',', '')
    hit = pred is not None and abs(float(pred) - float(gold)) < 1e-6
    ok += hit; out['gsm'].append({'pred': pred, 'gold': gold, 'ok': hit})
out['gsm_acc'] = ok / len(qs); out['secs'] = round(time.time() - t0)
json.dump(out, open(f'/opt/basalt-volta-lab/kvfp4/out/acc-{tag}.json', 'w'), indent=1)
print(tag, 'gsm8k', f'{ok}/{len(qs)}', 'secs', out['secs'])
