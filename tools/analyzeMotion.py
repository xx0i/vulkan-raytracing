import os, sys
import numpy as np
from scipy.ndimage import binary_dilation

D = sys.argv[1] if len(sys.argv) > 1 else 'eval'
EMISSION, HALO_PX, P = 4.0, 40, 6
VARIANTS = ['default', 'clamp', 'noalpha', 'fixedfloor', 'noclass', 
            'legacyrepro', 'legacyvel', 'legacyrepro_clamp', 'orig', 
            'cap16', 'cap32', 'cap64', 'capS16', 'capS32',
            'var', 'varN', 'var2']

def load(name):
    with open(f'{D}/{name}.bin', 'rb') as f:
        w, h = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32).reshape(h, w, 4)

def display(x):
    x = np.clip(x, 0, None); x = x / (1.0 + x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)

def masks(ref):
    emitter = np.all(ref > 0.99 * EMISSION, axis=-1)
    mask = (ref.sum(-1) > 0) & ~emitter
    return mask, binary_dilation(emitter, iterations=HALO_PX) & mask

def score(img, ref, m):
    a, b = img[..., :3], ref
    da, db = display(a), display(b)
    return (np.mean(((a - b) ** 2 / (b ** 2 + 1e-2))[m]),
            10 * np.log10(1.0 / np.mean((da[m] - db[m]) ** 2)))

refs = [load(f'mref_t{j}')[..., :3] for j in range(P)]
ms = [masks(r) for r in refs]

def report(title, prefix):
    v = []
    for j in range(P):
        img = load(f'{prefix}_t{j}')
        m, h = ms[j]
        rel, psnr = score(img, refs[j], m)
        _, hpsnr = score(img, refs[j], h)
        v.append((rel, psnr, hpsnr, img[..., :3][m].mean() / refs[j][m].mean()))
    v = np.array(v)
    print(f"{title:12s} relMSE {v[:, 0].mean():7.4f} | PSNR {v[:, 1].mean():6.2f} | halo PSNR {v[:, 2].mean():6.2f} "
          f"| energy {v[:, 3].mean():.3f} | per-pose PSNR " + " ".join(f"{x:5.2f}" for x in v[:, 1]))

print("== no history (spatial filter only) ==")
report('nohistory', 'm_nohistory')
for s in ['slow', 'fast']:
    print(f"\n== {s} motion ==")
    for v in VARIANTS:
        if not os.path.exists(f'{D}/m_{s}_{v}_t0.bin'):
            continue
        report(v, f'm_{s}_{v}')
        if os.path.exists(f'{D}/m_{s}_{v}_hist_t0.bin'):
            hs = [np.abs(load(f'm_{s}_{v}_hist_t{j}')[..., 3])[ms[j][0]] for j in range(P)]
            print(f"{'':12s} history length: mean {np.mean([h.mean() for h in hs]):6.1f} | "
                  f"10th pct {np.mean([np.percentile(h, 10) for h in hs]):6.1f}")