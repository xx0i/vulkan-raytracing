import os
import numpy as np
from scipy.ndimage import binary_dilation
from skimage.metrics import structural_similarity

def load(n):
    with open(f'eval/{n}.bin', 'rb') as f:
        w, h = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32).reshape(h, w, 4)[..., :3]

def display(x):
    x = np.clip(x, 0, None); x = x / (1.0 + x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)

def relmse(x, r, m):
    return np.mean(((x - r) ** 2 / (r ** 2 + 0.01))[m])

a, b = load('ref_a'), load('ref_b')
ref = (a + b) / 2
lit = ref.sum(-1) > 0
# emitters are noise-free, so the two reference halves agree exactly on them
emit = np.all(np.abs(a - b) <= 1e-5 * np.abs(b), axis=-1) & lit
m = lit & ~binary_dilation(emit, iterations=2)
dref = display(ref)

print(f"emitter pixels {emit.sum()}, mask {100 * m.mean():.1f}% of frame")
print(f"noise floor relMSE {relmse(a, b, m) / 4:.2e}")
print(f"{'method':12s}{'N':>4s}{'relMSE':>10s}{'PSNR':>8s}{'SSIM':>8s}{'energy':>8s}")
for v in ['raw', 'temporal', 'full', 'full_clamp', 'full_capS16', 'raw_all', 'temporal_all', 'full_all', 'full_var', 'full_varN', 'full_all_var', 'full_all_varN']:
    for N in [1, 2, 4, 8, 16, 32, 64, 128]:
        if not os.path.exists(f'eval/{v}_f{N}.bin'):
            continue
        x = load(f'{v}_f{N}')
        dx = display(x)
        psnr = 10 * np.log10(1.0 / np.mean((dx[m] - dref[m]) ** 2))
        _, S = structural_similarity(dx, dref, data_range=1.0, channel_axis=-1, full=True)
        print(f"{v:12s}{N:4d}{relmse(x, ref, m):10.4f}{psnr:8.2f}{S[m].mean():8.3f}{x[m].mean() / ref[m].mean():8.3f}")