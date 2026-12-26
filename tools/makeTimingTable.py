import csv

d = {(r['res'], r['config']): r for r in csv.DictReader(open('results/bench.csv'))}
RES = ['1280x720', '1920x1080', '2560x1440', '3840x2160']

def cell(res, k):
    r = d.get((res, 'default'))
    return f"{float(r[k + '_mean']):.3f} $\\pm$ {float(r[k + '_std']):.3f}" if r else '--'

for label, k in [('Ray Tracing Pass', 'rt'), ('Compute Pass', 'cs'),
                 ('ImGui / Composite Pass', 'ui'), ('Total GPU Time (ms)', 'total')]:
    print(' & '.join([label] + [cell(r, k) for r in RES]) + r' \\')
print(' & '.join([r'Throughput (1000/t)'] +
      [f"$\\sim${1000 / float(d[r, 'default']['total_mean']):.1f} FPS" if (r, 'default') in d else '--'
       for r in RES]) + r' \\')

for r in RES:
    if (r, 'default') in d:
        f = lambda c, k: float(d[r, c][k + '_mean'])
        print(f"% {r}: compute old {f('old_filter', 'cs'):.3f} -> new {f('default', 'cs'):.3f} ms; "
              f"ray tracing solid-angle {f('default', 'rt'):.3f} vs area {f('area_sampling', 'rt'):.3f} ms")