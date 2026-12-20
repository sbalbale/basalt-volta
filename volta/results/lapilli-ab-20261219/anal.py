# anal.py PREFIX:ARM [PREFIX:ARM ...]: res-<tag>.jsonl files whose tag starts with PREFIX, grouped as ARM.
import json, sys, glob, collections, statistics as st
D = '/opt/basalt-volta-lab/lap'
arms = collections.OrderedDict()
for a in sys.argv[1:]:
    pre, arm = a.split(':')
    for f in sorted(glob.glob(f'{D}/res-{pre}*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            arms.setdefault(arm, []).append((f.split('res-')[1][:-6], r))
def fmt(xs):
    xs = [x for x in xs if x is not None]
    if not xs: return '-'
    return f'{st.median(xs):.1f}' + (f'[{min(xs):.1f}-{max(xs):.1f}]' if len(xs) > 1 else '')
prompts = []
for arm, rs in arms.items():
    for _, r in rs:
        if r['p'] not in prompts: prompts.append(r['p'])
print('prompt | ' + ' | '.join(f'{a}: tok/s acc% tok/win ms/win' for a in arms))
for p in prompts:
    row = [p]
    for arm, rs in arms.items():
        sel = [r for _, r in rs if r['p'] == p]
        tps = [d.get('tps') for r in sel for d in r['done']] if p != 'multi2' else [r.get('agg') for r in sel]
        acc = [d.get('acc') for r in sel for d in r['done']]
        tpw = [t.get('tpw') for r in sel for t in r['timing']]
        msw = [t.get('msw') for r in sel for t in r['timing']]
        row.append(f'{fmt(tps)} {fmt(acc)} {fmt(tpw)} {fmt(msw)}')
    print(' | '.join(row))
print()
for arm, rs in arms.items():
    ses = collections.defaultdict(list)
    for tag, r in rs: ses[tag].append(r)
    print(arm + ':')
    for tag, rr in ses.items():
        w = [(t['win'], t['msw'], t['T']) for r in rr if r['p'] != 'multi2' for t in r['timing'] if 'msw' in t]
        nw = sum(x[0] for x in w)
        msw = sum(x[0] * x[1] for x in w) / nw if nw else 0
        T = sum(x[0] * x[2] for x in w) / nw if nw else 0
        tps = [d['tps'] for r in rr if r['p'] != 'multi2' for d in r['done'] if 'tps' in d]
        mul = [r['agg'] for r in rr if r['p'] == 'multi2']
        print(f'   {tag}: windows {nw}, avgT {T:.2f}, ms/window {msw:.3f}, mean single tok/s {st.mean(tps) if tps else 0:.1f}, 2-stream agg {st.mean(mul) if mul else 0:.1f}')
print()
for arm, rs in arms.items():
    pts = [(t['T'], t['msw'], t['win']) for _, r in rs if r['p'] != 'multi2' for t in r['timing'] if 'msw' in t and t['win'] >= 20]
    if len(pts) < 3: continue
    W = sum(w for _, _, w in pts); mx = sum(w * (T - 1) for T, _, w in pts) / W; my = sum(w * m for _, m, w in pts) / W
    b = sum(w * (T - 1 - mx) * (m - my) for T, m, w in pts) / max(sum(w * (T - 1 - mx) ** 2 for T, _, w in pts), 1e-9)
    a = my - b * mx
    print(f'{arm}: ms/window ~ {a:.2f} + {b:.2f}(T-1) -> 1 + {b / a:.3f}(T-1); T {min(p[0] for p in pts):.2f}-{max(p[0] for p in pts):.2f}, n={len(pts)}')
