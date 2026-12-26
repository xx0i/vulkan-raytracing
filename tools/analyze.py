import os, sys
import numpy as np
from skimage.metrics import structural_similarity as ssim
from scipy.ndimage import binary_dilation, binary_erosion
from PIL import Image, ImageDraw

args = [a for a in sys.argv[1:] if not a.startswith('--')]
D = args[0] if args else 'eval'

stamp = open(f'{D}/stamp.txt').read().strip() if os.path.exists(f'{D}/stamp.txt') else ''
print('folder stamp:', stamp or '(none)')
USE_ROI = 'pose=1' in stamp

FAST = '--fast' in sys.argv           # skip SSIM (slow) while iterating
SUMMARY = '--summary' in sys.argv     # N = 1, 8, 128 only: compact table for the paper
EMISSION = 4.0                        # light emission.rgb * emission.a
HALO_PX = 40                          # width of the band around the light
CP = [1, 8, 128] if SUMMARY else [1, 2, 4, 8, 16, 32, 64, 128]
ORDER = [
    'raw', 'area_raw',                                         # raw 1 SPP: solid-angle vs area light sampling
    'temporal', 'temporal_clamp', 'temporal_orig',
    'full', 'full_clamp', 'full_fixedfloor', 'full_noclass',   # new default and its ablations
    'full_legacyvel', 'full_legacyrepro',
    'orig', 'orig_legacylen', 'area_full',                     # original pipeline, Catmull-Rom ablation, area sampling
    'full_cap16', 'full_cap32', 'full_cap64',
    'full_capS16', 'full_capS32',
    'full_var', 'full_varN', 'full_var2', 'full_old'
]
LUM = np.array([0.2126, 0.7152, 0.0722])

ROI_POLYS = [   [(577, 201), (680, 165), (862, 184), (805, 231)], [(310, 467), (483, 394), (619, 478), (432, 596)],]   # (x0, y0, x1, y1) in pixels; [] = use the halo band

def poly_mask(h, w):
    img = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(img)
    for p in ROI_POLYS:
        d.polygon(p, fill=255)
    return np.array(img) > 0

def exists(name): return os.path.exists(f'{D}/{name}.bin')

def load(name):
    with open(f'{D}/{name}.bin', 'rb') as f:
        w, h = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=np.float32).reshape(h, w, 4)

def display(x):                       # linear HDR -> what the screen shows
    x = np.clip(x, 0, None); x = x / (1.0 + x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)

ra, rb = load('ref_a')[..., :3], load('ref_b')[..., :3]
ref = 0.5 * (ra + rb)

refLum = ref @ LUM
geometry = ref.sum(-1) > 0
emitter  = np.all(ref > 0.99 * EMISSION, axis=-1)
mask = geometry & ~emitter

inner = binary_erosion(mask, iterations=4)
print("temporal mean ratio, edge pixels excluded:",
      [f"{load(f'temporal_f{n}')[..., :3][inner].mean() / ref[inner].mean():.3f}" for n in CP])

floor = np.mean(((ra - rb) ** 2 / (ref ** 2 + 1e-2))[mask]) / 4

if USE_ROI:
    halo = binary_erosion(poly_mask(*mask.shape), iterations=3) & mask
else:
    halo = binary_dilation(emitter, iterations=HALO_PX) & mask
assert halo.any(), "empty region of interest"

vis = (np.clip(display(ref), 0.0, 1.0) * 255).astype(np.float32)

# Subtle blue tint on valid evaluation mask (geometry & ~emitter)
vis[mask, 0] = np.clip(vis[mask, 0] * 0.8, 0, 255)
vis[mask, 1] = np.clip(vis[mask, 1] * 0.85, 0, 255)
vis[mask, 2] = np.clip(vis[mask, 2] * 0.8 + 45.0, 0, 255)

# Stronger amber/red highlight on the halo ROI so it stands out clearly
vis[halo, 0] = np.clip(vis[halo, 0] * 0.5 + 125.0, 0, 255)
vis[halo, 1] = np.clip(vis[halo, 1] * 0.7 + 40.0, 0, 255)
vis[halo, 2] = np.clip(vis[halo, 2] * 0.4, 0, 255)

# Optional: draw raw ROI_POLYS rectangles in green if set
draw = ImageDraw.Draw(pil_img := Image.fromarray(vis.astype(np.uint8), mode='RGB'))
if USE_ROI:
    for p in ROI_POLYS:
        draw.polygon(p, outline=(0, 255, 0))

preview_path = os.path.join(D, 'roi_preview.png')
pil_img.save(preview_path)

def relmse(img, region):
    return np.mean(((img[..., :3] - ref) ** 2 / (ref ** 2 + 1e-2))[region])

def evaluate(img, regions):
    da, db = display(img[..., :3]), display(ref)
    smap = None if FAST else ssim(da, db, channel_axis=2, data_range=1.0, full=True)[1]
    return [(relmse(img, m),
             10 * np.log10(1.0 / np.mean((da[m] - db[m]) ** 2)),
             np.nan if smap is None else smap[m].mean()) for m in regions]

print(f"mask covers {mask.mean():.1%} of the frame ({emitter.sum()} emitter pixels excluded)")
print(f"halo covers {halo.mean():.1%} of the frame")
print(f"reference noise floor ~ {floor:.2e} relMSE")

raw1, tmp1 = load('raw_f1'), load('temporal_f1')

ratio = raw1[..., :3][mask].mean() / ref[mask].mean()
if abs(ratio - 1) > 0.02:
    sys.exit(f"raw_f1 averages {ratio:.2f}x the reference: captures and references are from different poses or runs")

if emitter.any():
    print("emitter value in temporal_f1:", tmp1[emitter, :3].mean(), "(expect 4.0)")
print("temporal_f1 vs raw_f1 relative diff:",
      np.mean(np.abs(tmp1[..., :3] - raw1[..., :3])[mask]) / np.mean(raw1[..., :3][mask]))

methods = [m for m in ORDER if exists(f'{m}_f1')]

print(f"\n{'method':16s} {'N':>4s} | {'relMSE':>8s} {'PSNR':>6s} {'SSIM':>6s} | {'halo relMSE':>11s} {'PSNR':>6s} {'SSIM':>6s}")
for method in methods:
    for n in CP:
        (r, p, s), (rh, ph, sh) = evaluate(load(f'{method}_f{n}'), [mask, halo])
        print(f"{method:16s} {n:4d} | {r:8.4f} {p:6.2f} {s:6.3f} | {rh:11.4f} {ph:6.2f} {sh:6.3f}")
    print()

print("mean radiance vs reference (1.0 = unbiased), columns are N =", CP)
for method in methods:
    row = [f"{load(f'{method}_f{n}')[..., :3][mask].mean() / ref[mask].mean():.3f}" for n in CP]
    print(f"{method:16s} " + " ".join(row))

print("\nfraction of pixels whose history is shorter than expected in a static scene:")
for method in [m for m in methods if exists(f'{m}_hist_f1')]:
    row = []
    for n in CP:
        h = np.abs(load(f'{method}_hist_f{n}')[..., 3])
        row.append(f"{np.mean(h[mask] < min(n, 128) - 0.5):.3%}")
    print(f"{method:16s} " + " ".join(row))

print("\nmean history length at N=128 (static scene):")
for m in ['orig', 'orig_legacylen']:
    if exists(f'{m}_hist_f128'):
        h = np.abs(load(f'{m}_hist_f128')[..., 3])[mask]
        print(f"  {m:16s} mean {h.mean():6.1f} | 5th/50th/95th pct {np.percentile(h, [5, 50, 95])}")

if exists('area_raw_f1'):
    def p999(img, region):
        return np.percentile(np.abs(img[..., :3] @ LUM - refLum)[region], 99.9)
    print(f"\nsolid-angle vs area light sampling, raw 1 SPP (mean over N = {CP})")
    for label, region in [('whole', mask), ('halo', halo)]:
        sa = np.mean([relmse(load(f'raw_f{n}'), region) for n in CP])
        ar = np.mean([relmse(load(f'area_raw_f{n}'), region) for n in CP])
        sa9 = np.mean([p999(load(f'raw_f{n}'), region) for n in CP])
        ar9 = np.mean([p999(load(f'area_raw_f{n}'), region) for n in CP])
        print(f"  {label:6s} relMSE: solid-angle {sa:8.4f} | area {ar:8.4f} | area/solid-angle {ar / sa:5.2f}x"
              f"  ||  99.9th pct luminance error: {sa9:7.3f} vs {ar9:7.3f}")

if exists('ref_area'):
    a = load('ref_area')[..., :3]
    print("\nbias check, long area-sampled mean vs solid-angle reference:")
    print(f"  mean ratio  whole {a[mask].mean() / ref[mask].mean():.4f} | halo {a[halo].mean() / ref[halo].mean():.4f}   (expect 1.000)")
    print(f"  relMSE between the two means {np.mean(((a - ref) ** 2 / (ref ** 2 + 1e-2))[mask]):.2e}"
          f"   (noise alone: about {2 * floor:.2e} or a bit more, since the area sampler is noisier)")