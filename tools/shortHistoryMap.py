import os
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

EMISSION = 4.0
HALO_PX = 40

D = sys.argv[1] if len(sys.argv) > 1 else 'eval'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 128
METHOD = sys.argv[3] if len(sys.argv) > 3 else 'full'
OUT = sys.argv[4] if len(sys.argv) > 4 else 'short_history.png'


def exists(name):
    return os.path.exists(f'{D}/{name}.bin')


def load(name):
    with open(f'{D}/{name}.bin', 'rb') as f:
        w, h = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32).reshape(h, w, 4)


def display(x):
    x = np.clip(x, 0, None)
    x = x / (1.0 + x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


ra, rb = load('ref_a')[..., :3], load('ref_b')[..., :3]
ref = 0.5 * (ra + rb)
geometry = ref.sum(-1) > 0
emitter = np.all(ref > 0.99 * EMISSION, axis=-1)
mask = geometry & ~emitter
halo = binary_dilation(emitter, iterations=HALO_PX) & mask
assert halo.any(), "no halo pixels: is the light in frame?"

hist_name = f'{METHOD}_hist_f{N}'
if not exists(hist_name):
    raise FileNotFoundError(f"Missing {D}/{hist_name}.bin")

h = np.abs(load(hist_name)[..., 3])
short = (h < min(N, 128) - 0.5) & mask

print(
    f"[{METHOD} N={N}] short-history pixels: {short.sum()} ({short.mean():.2%}) | "
    f"percentiles 1/5/50: {np.percentile(h[mask], [1, 5, 50])}"
)

rgb = (display(ref) * 255).astype(np.uint8)
rgb[short] = [255, 0, 255]
Image.fromarray(rgb).save(OUT)
print(f"Saved {OUT}")