import os, sys
import numpy as np
from scipy.ndimage import binary_dilation

D = sys.argv[1] if len(sys.argv) > 1 else 'eval'
EMISSION, HALO_PX = 4.0, 40
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
CAPS = [('default', 128), ('cap64', 64), ('cap32', 32), ('capS32', 32), ('cap16', 16), ('capS16', 16)]             # 128 = the final pipeline
STEPS = {'up': 4.0, 'down': 0.25}

def load(name):
    with open(f'{D}/{name}.bin', 'rb') as f:
        w, h = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32).reshape(h, w, 4)

def display(x):
    x = np.clip(x, 0, None); x = x / (1.0 + x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)

def psnr(a, b, m):
    return 10 * np.log10(1.0 / np.mean((display(a)[m] - display(b)[m]) ** 2))

def k_at(thr, fr):                               # frames until the fraction first drops to thr
    pk, pf = 0, 1.0
    for k, f in zip(KS, fr):
        if f <= thr:
            if f > 0 and pf > thr:
                return pk + (k - pk) * (np.log(pf) - np.log(thr)) / (np.log(pf) - np.log(f))
            return float(k)
        pk, pf = k, f
    return float('inf')

ref = (load('ref_a')[..., :3] + load('ref_b')[..., :3]) / 2
emitter = np.all(ref > 0.99 * EMISSION, axis=-1)
mask = (ref.sum(-1) > 0) & ~emitter
halo = binary_dilation(emitter, iterations=HALO_PX) & mask

print("static, pose 0: PSNR (dB) at N = 16 / 32 / 64 / 128, then halo PSNR and energy at N = 128")
for v, c in CAPS:
    n = 'full' if v == 'default' else f'full_{v}'
    if not os.path.exists(f'{D}/{n}_f128.bin'):
        continue
    p = [psnr(load(f'{n}_f{N}')[..., :3], ref, mask) for N in (16, 32, 64, 128)]
    img = load(f'{n}_f128')[..., :3]
    print(f"{v:8s}: " + ' '.join(f'{x:6.2f}' for x in p) +
          f" | halo {psnr(img, ref, halo):6.2f} | energy {img[mask].mean() / ref[mask].mean():.3f}")

for name, s in STEPS.items():
    if not os.path.exists(f'{D}/sref_{name}_a.bin'):
        continue
    new = (load(f'sref_{name}_a')[..., :3] + load(f'sref_{name}_b')[..., :3]) / 2
    m = (new.sum(-1) > 0) & ~np.all(new > 0.99 * EMISSION * s, axis=-1)
    mo, mn = ref[mask].mean(), new[m].mean()
    print(f"\nlight x{s}: recovery against history cap")
    print(f"{'':8s}{'k(50%)':>8s}{'k(10%)':>8s}{'PSNR@16':>9s}{'PSNR@64':>9s}{'PSNR@512':>10s}")
    for v in ['oracle'] + [v for v, _ in CAPS]:
        if not os.path.exists(f'{D}/s_{name}_{v}_k512.bin'):
            continue
        imgs = [load(f's_{name}_{v}_k{k}')[..., :3] for k in KS]
        fr = [(i[m].mean() - mn) / (mo - mn) for i in imgs]
        ps = [psnr(i, new, m) for i in imgs]
        k50, k10 = ('-', '-') if v == 'oracle' else (f'{k_at(0.5, fr):.1f}', f'{k_at(0.1, fr):.1f}')
        print(f"{v:8s}{k50:>8s}{k10:>8s}{ps[4]:9.2f}{ps[6]:9.2f}{ps[9]:10.2f}")