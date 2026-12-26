import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = sys.argv[1] if len(sys.argv) > 1 else 'eval_pose0'
BOX = (520, 60, 880, 230)           # x0, y0, x1, y1 around the light: adjust after a look
SCALE = 2
ROW_GAP = 0                         # no vertical gap between N=1 and N=128 rows
ROW_EXPOSURES = (1.35, 0.85)        # approximate per-row exposure to match top/bottom brightness
PAD_X, PAD_Y = 6, 4


def load(name):
    with open(f'{D}/{name}.bin', 'rb') as f:
        w, h = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32).reshape(h, w, 4)


def load_font(size=24):
    for path in (
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        'C:/Windows/Fonts/arialbd.ttf',
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT = load_font(24)


def display(x, exposure=1.0):
    x = np.clip(x * exposure, 0, None)
    x = x / (1.0 + x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def draw_badge(draw, text, pos=(0, 0), fill=(255, 255, 0), bg=(0, 0, 0)):
    x, y = pos
    bbox = draw.textbbox((x, y), text, font=FONT)
    # Extend slightly on right/bottom to match the crisp rectangular label backing
    rect = (bbox[0], bbox[1], bbox[2] + PAD_X, bbox[3] + PAD_Y)
    draw.rectangle(rect, fill=bg)
    draw.text((x, y), text, font=FONT, fill=fill)


def panel(img, label, exposure=1.0):
    x0, y0, x1, y1 = BOX
    toned = display(img[y0:y1, x0:x1, :3], exposure=exposure)
    a = (np.clip(toned, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(a).resize(((x1 - x0) * SCALE, (y1 - y0) * SCALE), Image.NEAREST)
    draw = ImageDraw.Draw(im)
    draw_badge(draw, label, pos=(0, 0))
    return im


ref = 0.5 * (load('ref_a') + load('ref_b'))
rows = []
for row_idx, n in enumerate((1, 128)):
    exp = ROW_EXPOSURES[row_idx]
    cols = [
        panel(ref, 'reference', exposure=exp),
        panel(load(f'full_f{n}'), f'final, N={n}', exposure=exp),
        panel(load(f'full_noclass_f{n}'), f'no class test, N={n}', exposure=exp),
    ]
    w, h = cols[0].size
    row = Image.new('RGB', (3 * w, h), (0, 0, 0))
    for i, c in enumerate(cols):
        row.paste(c, (i * w, 0))
    rows.append(row)

total_h = sum(r.height for r in rows) + ROW_GAP * (len(rows) - 1)
out = Image.new('RGB', (rows[0].width, total_h), (0, 0, 0))
y = 0
for r in rows:
    out.paste(r, (0, y))
    y += r.height + ROW_GAP

out.save('results/halo_classtest.png')