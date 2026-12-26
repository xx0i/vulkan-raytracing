import re, sys

R = sys.argv[1] if len(sys.argv) > 1 else 'results'

def read(name):
    raw = open(f'{R}/{name}', 'rb').read()
    enc = 'utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8'
    return raw.decode(enc, errors='replace').splitlines()

def parse_static(name):
    rows, energy, in_energy = {}, {}, False
    for ln in read(name):
        m = re.match(r'^(\w+)\s+(\d+) \|' + r'\s+([\d.]+)' * 3 + r' \|' + r'\s+([\d.]+)' * 3, ln)
        if m:
            rows[m[1], int(m[2])] = dict(zip(['rel', 'psnr', 'ssim', 'hrel', 'hpsnr', 'hssim'],
                                             map(float, m.groups()[2:])))
        if ln.startswith('mean radiance vs reference'):
            in_energy = True
        elif in_energy:
            p = ln.split()
            if len(p) == 9: energy[p[0]] = float(p[-1])
            else: in_energy = False
    return rows, energy

def parse_motion(name):
    out, speed = {'slow': {}, 'fast': {}}, None
    for ln in read(name):
        if ln.startswith('== slow'): speed = 'slow'
        elif ln.startswith('== fast'): speed = 'fast'
        m = re.match(r'^(\w+)\s+relMSE\s+[\d.]+ \| PSNR\s+([\d.]+) \| halo PSNR\s+([\d.]+) \| energy ([\d.]+)', ln)
        if m:
            v = tuple(map(float, m.groups()[1:]))
            for s in ([speed] if speed else ['slow', 'fast']):
                out[s][m[1]] = v
    return out

def parse_cap(name):
    static, rec, step = {}, {'4.0': {}, '0.25': {}}, None
    for ln in read(name):
        m = re.match(r'^(\w+)\s*:' + r'\s+([\d.]+)' * 4 + r' \| halo\s+([\d.]+)', ln)
        if m: static[m[1]] = tuple(map(float, m.groups()[1:]))
        h = re.match(r'^light x([\d.]+):', ln)
        if h: step = h[1]
        m = re.match(r'^(\w+)' + r'\s+([\d.]+)' * 5 + r'\s*$', ln)
        if m and step: rec[step][m[1]] = float(m[3])          # k(10%)
    return static, rec

S, E = parse_static('v3_static.txt')
P, _ = parse_static('v2_run4_pose1.txt')
M = parse_motion('v3_motion.txt')
CS, CR = parse_cap('v2_run3_cap.txt')

END = r' \\'
def row(cells, bold=False):
    if bold: cells = [r'\textbf{' + c + '}' for c in cells]
    return ' & '.join(cells) + END

def table(env, caption, label, spec, head, body, resize=False):
    out = [r'\begin{' + env + '}[t]', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\centering\small']
    if resize: out.append(r'\resizebox{\columnwidth}{!}{%')
    out += [r'\begin{tabular}{' + spec + '}', r'\toprule', *head, r'\midrule', *body, r'\bottomrule',
            r'\end{tabular}' + ('}' if resize else ''), r'\end{' + env + '}', '']
    return '\n'.join(out)

# static ablations
def srow(label, v, bold=False):
    a = S[v, 128]
    return row([label, *(f"{S[v, n]['psnr']:.2f}" for n in (1, 8, 128)), f"{a['ssim']:.3f}",
                f"{a['hpsnr']:.2f}", f"{a['rel']:.4f}", f"{E[v]:.3f}"], bold)

body = [srow(r'Raw 1~SPP', 'raw'), srow('Temporal pass only (no spatial filter)', 'temporal'),
        srow('Original pipeline', 'orig'), srow('Final pipeline', 'full', True), r'\midrule',
        r'\multicolumn{8}{l}{\emph{Ablations of the final pipeline}}' + END,
        *(srow(r'\quad ' + l, v) for l, v in [
            (r'$-$ variance propagation and scaling', 'full_old'),
            (r'+ neighborhood clamp', 'full_clamp'),
            (r'$-$ emitter class test', 'full_noclass'),
            (r'$-$ history-aware variance floor', 'full_fixedfloor'),
            (r'+ jittered motion vectors', 'full_legacyvel'),
            (r'+ legacy reprojection', 'full_legacyrepro')])]
static = table('table*', r'Static ablations, pose~0. PSNR in dB on display-referred images; SSIM, halo PSNR, relMSE and energy are at $N{=}128$. Each ablation changes one component of the final pipeline.',
    'tab:static', 'lccccccc',
    [r'Configuration & PSNR $N{=}1$ & PSNR $N{=}8$ & PSNR $N{=}128$ & SSIM & halo PSNR & relMSE & energy' + END], body)

# motion
def mrow(label, v, bold=False):
    cells = [label]
    for s in ('slow', 'fast'):
        if v in M[s]:
            p, h, e = M[s][v]
            cells += [f'{p:.2f}', f'{h:.2f}', f'{e:.3f}']
        else:
            print(f'MISSING in motion file: {v} ({s})')
            cells += ['--'] * 3
    return row(cells, bold)

body = [mrow('Spatial filter only (no history)', 'nohistory'), mrow('Original pipeline', 'orig'),
        mrow('Final pipeline', 'default', True), r'\midrule',
        r'\multicolumn{7}{l}{\emph{Ablations of the final pipeline}}' + END,
        *(mrow(r'\quad ' + l, v) for l, v in [
            (r'$-$ variance propagation and scaling', 'oldfilter'),
            (r'+ neighborhood clamp', 'clamp'),
            (r'$-$ motion-adaptive blend floor', 'noalpha'),
            (r'$-$ history-aware variance floor', 'fixedfloor'),
            (r'$-$ emitter class test', 'noclass'),
            (r'+ temporal class test', 'tclass'),
            (r'+ jittered motion vectors', 'legacyvel'),
            (r'+ legacy reprojection', 'legacyrepro'),
            (r'+ legacy reprojection + clamp', 'legacyrepro_clamp')])]
motion = table('table*', r'Camera motion, pose~0, mean over six poses along the path. PSNR and halo PSNR in dB; energy is the masked mean radiance relative to the reference.',
    'tab:motion', 'lcccccc',
    [r' & \multicolumn{3}{c}{slow (192 frames)} & \multicolumn{3}{c}{fast (48 frames)}' + END,
     r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
     r'Configuration & PSNR & halo PSNR & energy & PSNR & halo PSNR & energy' + END], body)

# pose 1: temporal vs full
body = [row([region, label, f"{P[v, 128][k1]:.2f}", f"{P[v, 128][k2]:.3f}"])
        for region, k1, k2 in [('Box tops', 'hpsnr', 'hssim'), ('Whole frame', 'psnr', 'ssim')]
        for label, v in [('Temporal pass alone', 'temporal'), ('Full pipeline', 'full')]]
pose1 = table('table', r'Pose~1 PSNR (dB) and SSIM at $N=128$ comparing the temporal pass alone against the full pipeline (Section~\ref{sec:limits_eval}).',
    'tab:pose1_summary', 'llcc', [r'Region & Configuration & PSNR (dB) & SSIM' + END], body)

# history cap
body = []
for label, ramp, v, mv in [('128 (default)', '64', 'default', 'default'), ('64', '64', 'cap64', 'cap64'),
                           ('32', '64', 'cap32', 'cap32'), ('16', '64', 'cap16', 'cap16'), None and 0 or ('32', '16', 'capS32', 'capS32'),
                           ('16', '8', 'capS16', 'capS16')]:
    if v == 'capS32': body.append(r'\midrule')
    mot = []
    for s in ('slow', 'fast'):
        if mv in M[s]: mot.append(f'{M[s][mv][0]:.2f}')
        else:
            print(f'MISSING in motion file: {mv} ({s})'); mot.append('--')
    body.append(row([label, ramp, f'{CS[v][0]:.2f}', f'{CS[v][3]:.2f}', f'{CS[v][4]:.2f}', *mot,
                     f"{CR['4.0'][v]:.0f} / {CR['0.25'][v]:.0f}"]))
cap = table('table', r'History-cap sweep, pose~0, clamp off. PSNR in dB; static halo PSNR at $N{=}128$. Recovery is the number of frames to reach 90\% of a brightness step, for $4\times$ / $1/4$.',
    'tab:cap', 'cccccccc',
    [r' & & \multicolumn{3}{c}{static} & \multicolumn{2}{c}{motion} &' + END,
     r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}',
     r'Cap $C$ & ramp end & $N{=}16$ & $N{=}128$ & halo & slow & fast & recovery' + END], body, resize=True)

# denoised rows of the light-sampling table (raw rows are unchanged)
samp = ['% denoised rows for tab:sampling']
for region, data, key in [('Pose 1, box tops', P, 'hpsnr'), ('Pose 1, whole frame', P, 'psnr'),
                          ('Pose 0, whole frame', S, 'psnr')]:
    a, b = data['full', 128][key], data['area_full', 128][key]
    samp.append(row([region, 'denoised PSNR (dB)', f'{a:.2f}', f'{b:.2f}', f'${round(b - a, 2) + 0:.2f}$']))

with open(f'{R}/tables.tex', 'w', encoding='utf-8') as f:
    f.write('\n'.join([static, motion, pose1, cap, '\n'.join(samp)]) + '\n')
print(f'wrote {R}/tables.tex')