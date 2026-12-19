import os, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else 'eval'
EMISSION = 4.0
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
VARIANTS = ['oracle', 'default', 'clamp', 'temporal', 'orig']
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

old = (load('ref_a')[..., :3] + load('ref_b')[..., :3]) / 2
old_mask = (old.sum(-1) > 0) & ~np.all(old > 0.99 * EMISSION, axis=-1)

for name, s in STEPS.items():
    if not os.path.exists(f'{D}/sref_{name}_a.bin'):
        continue
    new = (load(f'sref_{name}_a')[..., :3] + load(f'sref_{name}_b')[..., :3]) / 2
    m = (new.sum(-1) > 0) & ~np.all(new > 0.99 * EMISSION * s, axis=-1)
    mo, mn = old[old_mask].mean(), new[m].mean()
    print(f"\n== light x{s}: mean radiance {mo:.4f} -> {mn:.4f} (ratio {mn / mo:.3f}, expect about {s}) ==")

    k0 = f'{D}/s_{name}_default_k0.bin'
    if os.path.exists(k0):
        print(f"pre-step check (default, k=0, old reference): {psnr(load(f's_{name}_default_k0')[..., :3], old, old_mask):.2f} dB")

    hdr = f"{'':10s}" + ''.join(f'{k:>7d}' for k in KS)
    P, Lg = {}, {}
    for v in VARIANTS:
        if not os.path.exists(f'{D}/s_{name}_{v}_k{KS[0]}.bin'):
            continue
        imgs = [load(f's_{name}_{v}_k{k}')[..., :3] for k in KS]
        P[v]  = [psnr(i, new, m) for i in imgs]
        Lg[v] = [(i[m].mean() - mn) / (mo - mn) for i in imgs]

    print("\nPSNR (dB) against the new reference, frames after the step\n" + hdr)
    for v in P: print(f'{v:10s}' + ''.join(f'{x:7.2f}' for x in P[v]))
    print("\nfraction of the step still present (1 = nothing adapted, 0 = fully adapted)\n" + hdr)
    for v in Lg: print(f'{v:10s}' + ''.join(f'{x:7.3f}' for x in Lg[v]))