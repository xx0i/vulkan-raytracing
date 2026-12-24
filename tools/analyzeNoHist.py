import numpy as np

def load(n):
    with open(f'eval/{n}.bin', 'rb') as f:
        w, h = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32).reshape(h, w, 4)[..., :3]

def display(x):
    x = np.clip(x, 0, None); x = x / (1.0 + x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)

for tag in ['nohistory', 'nohistory_var']:
    ps = []
    for j in range(6):
        r, x = load(f'mref_t{j}'), load(f'm_{tag}_t{j}')
        m = (r.sum(-1) > 0) & ~np.all(r > 0.99 * 4.0, axis=-1)
        ps.append(10 * np.log10(1.0 / np.mean((display(x)[m] - display(r)[m]) ** 2)))
    print(f"{tag:14s} PSNR {np.mean(ps):.2f}")