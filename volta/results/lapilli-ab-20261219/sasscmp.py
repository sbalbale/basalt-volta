# sasscmp.py OBJ... : for every kernel with a CS / IDCS bool template argument, compare the SASS of the true and false
# instances with the global-load cache operators normalized away.  EQUAL: the same instructions in the same order apart
# from the loads' cache hints (so the same values computed in the same way).
import re, subprocess, sys, collections
CUOBJ = sys.argv[1]
fns = {}
for obj in sys.argv[2:]:
    out = subprocess.run([CUOBJ, '-sass', obj], capture_output=True, text=True).stdout
    cur = None
    for line in out.splitlines():
        m = re.match(r'\s*Function : (\S+)', line)
        if m:
            cur = m.group(1); fns[cur] = []; continue
        if cur is None: continue
        m = re.match(r'\s*/\*[0-9a-f]{4,}\*/\s*(.*?);', line)
        if m: fns[cur].append(m.group(1).strip())
dem = dict(zip(fns, subprocess.run(['c++filt'], input='\n'.join(fns), capture_output=True, text=True).stdout.splitlines()))
pat = re.compile(r'^(.*(?:expert_kernel|dense_sk_kernel|dense_skv_kernel|dense_skg_kernel|hcv::down|hcv::up|i8p_rows_kernel)<.*), (true|false)>(\(.*)$')
groups = collections.defaultdict(dict)
for m_, d in dem.items():
    m = pat.match(d)
    if m: groups[m.group(1) + m.group(3)][m.group(2)] = m_
def norm(ins):
    r = []
    for i in ins:
        i = re.sub(r'\bLDG(\.[A-Z0-9_]+)*', 'LDG', i)
        r.append(i)
    return r
neq = 0
for k in sorted(groups):
    g = groups[k]
    if 'true' not in g or 'false' not in g: continue
    a, b = fns[g['true']], fns[g['false']]
    ldga = [i for i in a if i.startswith('LDG') or ' LDG' in i]
    hint = collections.Counter(re.search(r'LDG(\.[A-Z0-9_]+)*', i).group(0) for i in a if re.search(r'LDG', i))
    hintb = collections.Counter(re.search(r'LDG(\.[A-Z0-9_]+)*', i).group(0) for i in b if re.search(r'LDG', i))
    na, nb = norm(a), norm(b)
    if na == nb: st = 'EQUAL'
    elif sorted(na) == sorted(nb): st = 'SAME-MULTISET (order differs)'
    else: st = 'DIFFERENT'; neq += 1
    short = re.sub(r'basalt::kernels::|\(anonymous namespace\)::|\(.*', '', k)
    print(f'{st:28s} {short}  n={len(a)}/{len(b)}  cs:{dict(hint)}  plain:{dict(hintb)}')
print('pairs differing beyond the load hints:', neq)
