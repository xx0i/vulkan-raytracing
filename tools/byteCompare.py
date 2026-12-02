import sys, glob, os
import numpy as np

d1, d2 = sys.argv[1], sys.argv[2]
names = sorted({os.path.basename(p) for d in (d1, d2) for p in glob.glob(f'{d}/*.bin')})

def f32(path): # skip the 8-byte header (w, h)
    return np.fromfile(path, dtype=np.float32)[2:]

bad = 0
for n in names:
    p, q = os.path.join(d1, n), os.path.join(d2, n)
    if not (os.path.exists(p) and os.path.exists(q)):
        print(f"{n:30s} MISSING in one folder"); bad += 1; continue
    if np.array_equal(np.fromfile(p, dtype=np.uint8), np.fromfile(q, dtype=np.uint8)):
        print(f"{n:30s} IDENTICAL")
    else:
        d = np.abs(f32(p) - f32(q))
        print(f"{n:30s} DIFFERENT  max diff {d.max():.3e}, {np.mean(d > 0):.2%} of values differ")
        bad += 1
print(f"\n{len(names) - bad}/{len(names)} identical")