import re

def read(n):
    raw = open(f'results/{n}', 'rb').read()
    return raw.decode('utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8').splitlines()

S = {}
for ln in read('v3_static.txt'):
    m = re.match(r'^(\w+)\s+(\d+) \|\s+[\d.]+\s+([\d.]+)', ln)
    if m: S[m[1], int(m[2])] = m[3]

out = ['% fig:psnr (also set ymax=39)']
for v, label, style in [('raw', 'raw 1~SPP', ''), ('temporal', 'temporal only', ''), ('orig', 'original', ''),
        ('full_noclass', '$-$ class test', ''), ('full_clamp', '+ clamp', ''),
        ('full_old', '$-$ propagation', ''), ('full', 'final', '[very thick]')]:
    c = ''.join(f'({n},{S[v, n]})' for n in (1, 2, 4, 8, 16, 32, 64, 128))
    out.append(f'\\addplot{style} coordinates {{{c}}}; \\addlegendentry{{{label}}}')

frac, step, on = {}, None, False
for ln in read('v2_run3_step.txt'):
    h = re.match(r'^== light x([\d.]+):', ln)
    if h: step, on = h[1], False; frac[step] = {}
    if ln.startswith('fraction of the step'): on = True
    p = ln.split()
    if on and len(p) == 11: frac[step][p[0]] = p[1:]

ks = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
for s in ('4.0', '0.25'):
    out.append(f'% fig:step, emitter x{s}')
    out.append('\\addplot[dashed, gray] coordinates {' + ''.join(f'({k},{2.718281828 ** (-k / 128):.3f})' for k in ks) + '};')
    for v, style in [('oracle', ''), ('default', '[very thick]'), ('clamp', ''), ('orig', '')]:
        out.append(f'\\addplot{style} coordinates {{' + ''.join(f'({k},{f})' for k, f in zip(ks, frac[s][v])) + '};')

open('results/plots.tex', 'w').write('\n'.join(out) + '\n')