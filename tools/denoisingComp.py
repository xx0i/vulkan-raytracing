import numpy as np
from PIL import Image
D = 'eval_pose0'
def load(n):
    with open(f'{D}/{n}.bin', 'rb') as f:
        w, h = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32).reshape(h, w, 4)[..., :3]
def disp(x):
    x = np.clip(x, 0, None); x = x / (1 + x)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (np.clip(y, 0, 1) * 255).astype(np.uint8)
ref = 0.5 * (load('ref_a') + load('ref_b'))
panels = [load('raw_f1'), load('temporal_f8'), load('full_f8'), ref]   # raw | temporal N=8 | final N=8 | reference
tiles = [Image.fromarray(disp(p)).crop((370, 20, 1060, 680)) for p in panels]
w, h = tiles[0].size
out = Image.new('RGB', (w * 4, h))
for i, t in enumerate(tiles): out.paste(t, (i * w, 0))
out.save('DenoisingComp.png')