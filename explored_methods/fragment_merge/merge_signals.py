"""Merge-rule signals for every pair of C1 clusters in one run: verified cross-cluster matches from
colmap.db, labelled by whether both clusters' registered images share the same majority GT scene."""
import argparse, os, sqlite3
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--project', required=True)
ap.add_argument('--run', required=True)
ap.add_argument('--out', required=True, help='csv path')
ap.add_argument('--min-inliers', type=int, default=15)
args = ap.parse_args()
P = args.project
run = os.path.join(P, args.run)
gt = pd.read_csv(os.path.join(P, 'data/train_labels.csv'))
sub = pd.read_csv(os.path.join(run, 'submission_c1.csv'))
truth = {(r.dataset, r.image): r.scene for r in gt.itertuples()}
M = 2147483647

rows = []
for ds in sorted(sub.dataset.unique()):
    labels = pd.read_csv(os.path.join(run, ds, 'c1_labels.csv'))
    labels = labels[labels.cluster != 'outliers']
    reg = sub[(sub.dataset == ds) & (sub.scene != 'outliers')]
    info = {}
    for cl, g in labels.groupby('cluster'):
        r = reg[reg.scene == cl]
        maj = pd.Series([truth[(ds, n)] for n in r.image]).value_counts().index[0] if len(r) else None
        info[cl] = dict(size=len(g), reg=len(r), major=maj)
    cl_of = dict(zip(labels.image, labels.cluster))
    con = sqlite3.connect(os.path.join(run, ds, 'colmap.db'))
    names = dict(con.execute('select image_id, name from images'))
    tvg = con.execute('select pair_id, rows from two_view_geometries where rows > 0').fetchall()
    con.close()
    stats = {}
    for pid, n in tvg:
        a, b = cl_of.get(names[pid // M]), cl_of.get(names[pid % M])
        if a is None or b is None or a == b:
            continue
        k = tuple(sorted((a, b)))
        s = stats.setdefault(k, dict(pairs=0, strong=0, inl=0, maxinl=0))
        s['pairs'] += 1
        s['strong'] += n >= args.min_inliers
        s['inl'] += n
        s['maxinl'] = max(s['maxinl'], n)
    cls = sorted(info)
    for i, a in enumerate(cls):
        for b in cls[i + 1:]:
            s = stats.get((a, b), dict(pairs=0, strong=0, inl=0, maxinl=0))
            ia, ib = info[a], info[b]
            same = None if ia['major'] is None or ib['major'] is None else \
                (ia['major'] == ib['major'] and ia['major'] != 'outliers')
            rows.append(dict(dataset=ds, a=a, b=b, size_a=ia['size'], size_b=ib['size'],
                             reg_a=ia['reg'], reg_b=ib['reg'], major_a=ia['major'], major_b=ib['major'],
                             same=same, **s, strong_norm=s['strong'] / np.sqrt(ia['size'] * ib['size'])))

df = pd.DataFrame(rows)
df.to_csv(args.out, index=False)
pd.set_option('display.width', 250, 'display.max_rows', 500)
print(df.sort_values('strong_norm', ascending=False)[
    ['dataset', 'a', 'b', 'size_a', 'size_b', 'reg_a', 'reg_b', 'same', 'pairs', 'strong', 'maxinl', 'strong_norm']]
    .to_string(index=False))
