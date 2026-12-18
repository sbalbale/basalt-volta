#!/usr/bin/env python3
"""tools/volta/rewrite_asm.py - basalt-volta: replace inline-PTX statements that sm_70 cannot assemble with calls to the
software forms in src/volta/volta_compat.cuh.

Each `asm [volatile] ( "template" : outputs : inputs [: clobbers] );` whose template is ONE supported instruction is
rewritten to a volta:: call with the operand expressions put in place of %N. Anything else is left alone and reported,
for a hand port. Files that change get `#include "volta/volta_compat.cuh"` after their first include.

usage: rewrite_asm.py [--dry-run] FILE...
"""
import re
import sys

ASM_START = re.compile(r'\basm\s*(?:volatile\s*|__volatile__\s*)?\(')


def find_stmt_end(src, i):
    """i is just past the opening '(' of asm(. Return index past the matching ')' and an optional ';'."""
    depth, j, n = 1, i, len(src)
    while j < n and depth:
        c = src[j]
        if c == '"':
            j += 1
            while src[j] != '"':
                j += 2 if src[j] == '\\' else 1
        elif c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        j += 1
    return j


def is_scope(s, k):
    """s[k] is ':' — true when it is half of a C++ scope operator (std::x, ::volta::f), not an asm section break"""
    if k + 1 < len(s) and s[k + 1] == ':':
        a, b = k, k + 2
    elif k > 0 and s[k - 1] == ':':
        a, b = k - 1, k + 1
    else:
        return False
    nxt = s[b] if b < len(s) else ''
    if not (nxt.isalnum() or nxt == '_'):
        return False
    j = a - 1
    while j >= 0 and s[j] in ' \t\n':
        j -= 1
    prev = s[j] if j >= 0 else ''
    # a scope follows an identifier, a '>' or an opening/operator character; a section break follows a string or ')'
    return not (prev == '"' or prev == ')' or prev == '')


def split_top(s, sep):
    out, depth, cur, k = [], 0, [], 0
    while k < len(s):
        c = s[k]
        if c == '"':
            e = k + 1
            while s[e] != '"':
                e += 2 if s[e] == '\\' else 1
            cur.append(s[k:e + 1])
            k = e + 1
            continue
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        if c == sep and depth == 0 and not (sep == ':' and is_scope(s, k)):
            out.append(''.join(cur))
            cur = []
        else:
            cur.append(c)
        k += 1
    out.append(''.join(cur))
    return out


def template_text(part):
    lits = re.findall(r'"((?:[^"\\]|\\.)*)"', part)
    rest = re.sub(r'"((?:[^"\\]|\\.)*)"', '', part).strip()
    if rest:
        return None  # macro pieces etc.
    t = ''.join(lits).replace('\\n', '\n').replace('\\t', ' ')
    return t


def parse_operands(part):
    part = part.strip()
    if not part:
        return []
    ops = []
    for o in split_top(part, ','):
        o = o.strip()
        m = re.match(r'^"([^"]*)"\s*\((.*)\)$', o, re.S)
        if not m:
            raise ValueError('operand ' + o)
        ops.append((m.group(1), m.group(2).strip()))
    return ops


def regs(group):
    """'{%0, %1}' -> ['%0','%1']"""
    return [x.strip() for x in group.strip().strip('{}').split(',')]



def rewrite_block(t, expr):
    """multi-instruction idioms: the barrier waits written as a predicate block"""
    def sub(x):
        x = x.strip()
        return expr.get(x, x if re.fullmatch(r'-?\d+', x) else None)
    m = re.fullmatch(r'\{ ?\.reg \.pred (\w+); ?mbarrier\.try_wait\.parity\.shared::cta\.b64 \1, \[(%\d+)\], (%\d+)(?:, %\d+)?; ?selp\.u32 (%\d+), 1, 0, \1; ?\}', t)
    if m:
        bar, par, out = sub(m.group(2)), sub(m.group(3)), sub(m.group(4))
        if None in (bar, par, out):
            return None
        return f'{out} = ::volta::mbar_try_wait_parity({bar}, {par});'
    m = re.fullmatch(r'\{ ?\.reg \.pred (\w+); ?(?:\w+_%=: ?)?mbarrier\.try_wait\.parity\.shared::cta\.b64 \1, \[(%\d+)\], (%\d+)(?:, %\d+)?; ?@\1 bra(?:\.uni)? \w+_%=; ?bra(?:\.uni)? \w+_%=; ?\w+_%=: ?\}', t)
    if m:
        bar, par = sub(m.group(2)), sub(m.group(3))
        if None in (bar, par):
            return None
        return f'::volta::mbar_wait_parity({bar}, {par});'
    m = re.fullmatch(r'\{ ?\.reg \.b8 (\w+), (\w+), (\w+), (\w+); ?mov\.b32 \{\1, \2, \3, \4\}, (%\d+); ?cvt\.rn\.(f16x2|bf16x2)\.e2m1x2 (%\d+), \1; ?cvt\.rn\.\6\.e2m1x2 (%\d+), \2; ?cvt\.rn\.\6\.e2m1x2 (%\d+), \3; ?cvt\.rn\.\6\.e2m1x2 (%\d+), \4; ?\}', t)
    if m:
        w = sub(m.group(5)); ds = [sub(m.group(k)) for k in (7, 8, 9, 10)]
        if w is None or None in ds:
            return None
        fn = 'cvt_' + m.group(6) + '_e2m1x2'
        return ' '.join(f'{d} = ::volta::{fn}(((uint32_t) {w} >> {8*k}) & 0xff);' for k, d in enumerate(ds))
    m = re.fullmatch(r'\{ ?\.reg \.b16 (\w+), (\w+); ?mov\.b32 \{\1, \2\}, (%\d+); ?cvt\.rn\.(f16x2|bf16x2)\.e4m3x2 (%\d+), \1; ?cvt\.rn\.\4\.e4m3x2 (%\d+), \2; ?\}', t)
    if m:
        w, d0, d1 = sub(m.group(3)), sub(m.group(5)), sub(m.group(6))
        if None in (w, d0, d1):
            return None
        fn = 'cvt_' + m.group(4) + '_e4m3x2'
        return f'{d0} = ::volta::{fn}((uint32_t) {w} & 0xffff); {d1} = ::volta::{fn}((uint32_t) {w} >> 16);'
    m = re.fullmatch(r'\{ ?\.reg \.pred (\w+); ?([\w%=]+): ?mbarrier\.try_wait\.parity\.shared(?:::cta)?\.b64 \1, \[(%\d+)\], (%\d+|\d+)(?:, %\d+)?; ?@\1 bra(?:\.uni)? ([\w%=]+); ?bra(?:\.uni)? \2; ?\5: ?\}', t)
    if m:
        bar, par = sub(m.group(3)), sub(m.group(4))
        return None if None in (bar, par) else f'::volta::mbar_wait_parity({bar}, {par});'
    m = re.fullmatch(r'\{ ?\.reg \.pred (\w+); ?([\w%=]+): ?mbarrier\.try_wait\.parity\.shared(?:::cta)?\.b64 \1, \[(%\d+)\], (%\d+|\d+)(?:, %\d+)?; ?@!\1 bra(?:\.uni)? \2; ?\}', t)
    if m:
        bar, par = sub(m.group(3)), sub(m.group(4))
        return None if None in (bar, par) else f'::volta::mbar_wait_parity({bar}, {par});'
    m = re.fullmatch(r'\{ ?\.reg \.b8 (\w+); ?cvt\.rn\.satfinite\.e2m1x2\.f32 \1, (%\d+), (%\d+); ?cvt\.u16\.u8 (%\d+), \1; ?\}', t)
    if m:
        hi, lo, d = sub(m.group(2)), sub(m.group(3)), sub(m.group(4))
        return None if None in (hi, lo, d) else f'{d} = (unsigned short) ::volta::cvt_e2m1x2_f32({hi}, {lo});'
    m = re.fullmatch(r'\{ ?\.reg \.b32 r, z; ?\.reg \.b16 t; ?prmt\.b32 r, (%\d+), 0, 0x4400; ?cvt\.u16\.u32 t, r; ?cvt\.rn\.f16x2\.e4m3x2 (%\d+), t; ?and\.b32 \2, \2, 0x7FFF7FFF; ?mov\.b32 z, 0; ?max\.f16x2 \2, \2, z; ?\}', t)
    if m:
        x, d = sub(m.group(1)), sub(m.group(2))
        return None if None in (x, d) else f'{d} = ::volta::ue4m3_f16x2((uint32_t) {x});'
    m = re.fullmatch(r'\{ ?\.reg \.b8 (\w+), (\w+), (\w+), (\w+); ?cvt\.rn\.satfinite\.e2m1x2\.f32 \1, (%\d+), (%\d+); ?cvt\.rn\.satfinite\.e2m1x2\.f32 \2, (%\d+), (%\d+); ?cvt\.rn\.satfinite\.e2m1x2\.f32 \3, (%\d+), (%\d+); ?cvt\.rn\.satfinite\.e2m1x2\.f32 \4, (%\d+), (%\d+); ?mov\.b32 (%\d+), \{\1, \2, \3, \4\}; ?\}', t)
    if m:
        v = [sub(m.group(k)) for k in range(5, 14)]
        if None in v:
            return None
        parts = ' | '.join(f'(::volta::cvt_e2m1x2_f32({v[2*k]}, {v[2*k+1]}) << {8*k})' for k in range(4))
        return f'{v[8]} = {parts};'
    return None


def rewrite_one(tpl, outs, ins):
    """Return the replacement C++ statement, or None."""
    t = ' '.join(tpl.split()).strip()
    ops = outs + ins
    expr = {}
    for k, (c, e) in enumerate(ops):
        expr['%' + str(k)] = '(' + e + ')'
    if t.startswith('{'):
        return rewrite_block(t, expr)
    if re.fullmatch(r'(?:cp\.async\.(?:commit_group|wait_group \S+|wait_all) ?; ?)+', t):
        return '::volta::cp_async_commit(); ::volta::cp_async_wait();'
    if t.count(';') > 1 or not t.endswith(';'):
        return None
    t = t[:-1].strip()

    def sub(x):
        x = x.strip()
        if x in expr:
            return expr[x]
        if re.fullmatch(r'-?\d+', x):
            return x
        return None

    op, _, args = t.partition(' ')
    a = split_top(args, ',')

    if re.fullmatch(r'cp\.async\.(ca|cg)\.shared\.global(\.L2::\d+B)?', op):
        dst = sub(a[0].strip().strip('[]'))
        src = sub(a[1].strip().strip('[]'))
        nb = sub(a[2])
        if None in (dst, src, nb):
            return None
        extra = ''
        if len(a) == 4:
            z = sub(a[3])
            if z is None:
                return None
            extra = ', ' + z
        return f'::volta::cp_async({dst}, (const void*) {src}, {nb}{extra});'
    if op == 'cp.async.commit_group':
        return '::volta::cp_async_commit();'
    if op in ('cp.async.wait_group', 'cp.async.wait_all'):
        return '::volta::cp_async_wait();'

    m = re.fullmatch(r'ldmatrix\.sync\.aligned\.m8n8\.x([124])(\.trans)?(\.shared(::cta)?)?\.b16', op)
    if m:
        k = int(m.group(1))
        trans = 'true' if m.group(2) else 'false'
        rs = [sub(r) for r in regs(args[:args.rindex('}') + 1])]
        addr = sub(args[args.rindex('[') + 1:args.rindex(']')])
        if None in rs or addr is None or len(rs) != k:
            return None
        return f'::volta::ldmatrix_x{k}<{trans}>({", ".join(rs)}, {addr});'

    m = re.fullmatch(r'mma\.sync\.aligned\.(m16n8k16|m16n8k32|m16n8k8)\.row\.col\.(\w+)\.(\w+)\.(\w+)\.(\w+)', op)
    if m:
        shape, dt, at, bt, ct = m.groups()
        groups = re.findall(r'\{[^}]*\}', args)
        if len(groups) != 4:
            return None
        D, A, B, C = [[sub(r) for r in regs(g)] for g in groups]
        if any(None in g for g in (D, A, B, C)):
            return None
        call = None
        if shape == 'm16n8k16' and dt == 'f32' and at in ('f16', 'bf16') and at == bt and ct == 'f32':
            call = f'::volta::mma_16816_f32<{"true" if at == "bf16" else "false"}>'
        elif shape == 'm16n8k16' and dt == 'f16' and at == 'f16' and bt == 'f16' and ct == 'f16':
            call = '::volta::mma_16816_f16acc'
        elif shape == 'm16n8k8' and dt == 'f32' and at == 'tf32' and ct == 'f32':
            call = '::volta::mma_1688_tf32'
        elif shape == 'm16n8k32' and dt == 's32' and at in ('s8', 'u8') and bt == 's8' and ct == 's32':
            call = f'::volta::mma_16832_s32<{"true" if at == "u8" else "false"}>'
        elif shape == 'm16n8k16' and dt == 's32' and at == 's8' and bt == 's8' and ct == 's32':
            call = '::volta::mma_16816_s32'
        if call is None:
            return None
        cast_in = lambda xs: ['(uint32_t) ' + x for x in xs]
        cvals = C if ct != 'f16' else ['(uint32_t) ' + x for x in C]
        return f'{call}({", ".join(D)}, {", ".join(cast_in(A))}, {", ".join(cast_in(B))}, {", ".join(cvals)});'

    m = re.fullmatch(r'cvt\.rn\.(f16x2|bf16x2)\.(e2m1x2|e4m3x2)', op)
    if m:
        d, s = sub(a[0]), sub(a[1])
        if None in (d, s):
            return None
        fn = f'cvt_{m.group(1)}_{m.group(2)}'
        return f'{d} = ::volta::{fn}((uint32_t) {s});'
    if op == 'mul.rn.bf16x2':
        d, x, y = sub(a[0]), sub(a[1]), sub(a[2])
        return None if None in (d, x, y) else f'{d} = ::volta::mul_bf16x2((uint32_t) {x}, (uint32_t) {y});'
    if op == 'cvt.rn.bf16x2.f32':
        d, hi, lo = sub(a[0]), sub(a[1]), sub(a[2])
        if None in (d, hi, lo):
            return None
        return f'{d} = ::volta::cvt_bf16x2_f32({hi}, {lo});'
    if op == 'cvt.rn.satfinite.e2m1x2.f32':
        d, hi, lo = sub(a[0]), sub(a[1]), sub(a[2])
        if None in (d, hi, lo):
            return None
        return f'{d} = ::volta::cvt_e2m1x2_f32({hi}, {lo});'
    m = re.fullmatch(r'mbarrier\.init\.shared(::cta)?\.b64', op)
    if m:
        bar, n = sub(a[0].strip().strip('[]')), sub(a[1])
        return None if None in (bar, n) else f'::volta::mbar_init({bar}, {n});'
    if re.fullmatch(r'mbarrier\.arrive(\.release\.cta)?\.shared(::cta)?\.b64', op):
        bar = sub(a[-1].strip().strip('[]'))
        return None if bar is None else f'::volta::mbar_arrive({bar});'
    if re.fullmatch(r'mbarrier\.arrive\.expect_tx(\.release\.cta)?\.shared(::cta)?\.b64', op):
        bar, n = sub(a[1].strip().strip('[]')), sub(a[2])
        return None if None in (bar, n) else f'::volta::mbar_arrive_expect_tx({bar}, {n});'
    if re.fullmatch(r'mbarrier\.expect_tx(\.relaxed\.cta)?\.shared(::cta)?\.b64', op):
        bar, n = sub(a[0].strip().strip('[]')), sub(a[1])
        return None if None in (bar, n) else f'::volta::mbar_expect_tx({bar}, {n});'
    if op == 'cp.async.mbarrier.arrive.noinc.shared::cta.b64' or op == 'cp.async.mbarrier.arrive.noinc.shared.b64':
        bar = sub(a[0].strip().strip('[]'))
        return None if bar is None else f'::volta::mbar_arrive({bar});'
    if re.fullmatch(r'cp\.async\.bulk\.shared::(cta|cluster)\.global\.mbarrier::complete_tx::bytes(\.L2::cache_hint)?', op):
        dst, src, n, bar = [sub(x.strip().strip('[]')) for x in a[:4]]
        return None if None in (dst, src, n, bar) else f'::volta::bulk_g2s({dst}, (const void*) {src}, {n}, {bar});'
    if op.startswith('cp.async.bulk.prefetch.L2'):
        return '/* volta: no L2 prefetch */;'
    if op.startswith('fence.proxy.async') or op.startswith('fence.mbarrier_init'):
        return '::volta::fence_async();'
    return None


NEEDS = re.compile(r'mul\.rn\.bf16x2|cp\.async|ldmatrix|mma\.sync|mbarrier|cvt\.rn\.(?:satfinite\.)?(?:f16x2|bf16x2|e2m1x2)\.(?:e2m1x2|e4m3x2|f32)|fence\.proxy|elect\.sync|st\.async|redux')


def process(path, dry):
    src = open(path, encoding='utf-8').read()
    out, pos, changed, left = [], 0, 0, []
    for m in ASM_START.finditer(src):
        if m.start() < pos:
            continue
        end = find_stmt_end(src, m.end())
        body = src[m.end():end - 1]
        parts = split_top(body, ':')
        tpl = template_text(parts[0])
        line = src.count('\n', 0, m.start()) + 1
        if tpl is None or not NEEDS.search(tpl):
            continue
        try:
            outs = parse_operands(parts[1]) if len(parts) > 1 else []
            ins = parse_operands(parts[2]) if len(parts) > 2 else []
            rep = rewrite_one(tpl, outs, ins)
        except Exception as e:  # noqa
            rep = None
        if rep is None:
            left.append((line, ' '.join(tpl.split())[:90]))
            if not STUB:
                continue
            rep = '::volta::unported(__FILE__, __LINE__);  /* basalt-volta: hand port: ' + ' '.join(tpl.split())[:60].replace('*/', '') + ' */'
        semi = end
        while semi < len(src) and src[semi] in ' \t':
            semi += 1
        if semi < len(src) and src[semi] == ';':
            end = semi + 1
            rep_s = rep
        else:
            rep_s = rep.rstrip(';')
        out.append(src[pos:m.start()])
        out.append(rep_s)
        pos = end
        changed += 1
    out.append(src[pos:])
    new = ''.join(out)
    if changed and '#include "volta/volta_compat.cuh"' not in new:
        mi = re.search(r'^#include[^\n]*\n', new, re.M)
        ins_at = mi.end() if mi else 0
        new = new[:ins_at] + '#include "volta/volta_compat.cuh"  // basalt-volta\n' + new[ins_at:]
    if changed and not dry:
        open(path, 'w', encoding='utf-8').write(new)
    return changed, left


STUB = False


def main():
    global STUB
    dry = '--dry-run' in sys.argv
    STUB = '--stub' in sys.argv
    files = [f for f in sys.argv[1:] if f not in ('--dry-run', '--stub')]
    tot = 0
    for f in files:
        c, left = process(f, dry)
        tot += c
        if c or left:
            print(f'{f}: {c} rewritten, {len(left)} left')
        for line, t in left:
            print(f'  LEFT {f}:{line}: {t}')
    print(f'total rewritten: {tot}')


if __name__ == '__main__':
    main()
