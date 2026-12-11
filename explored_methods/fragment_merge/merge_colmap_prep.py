"""Build a GT-oracle merged cluster cache for c1_sfm.py: clusters whose registered images share the
same majority GT scene are joined into one cluster, so COLMAP maps their union with all existing matches.
Only datasets where at least one merge happens are written. Ceiling test, not a pipeline stage."""
import argparse, os, shutil
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--project', required=True)
ap.add_argument('--run', required=True, help='e.g. results/e2e_final/seed0')
ap.add_argument('--out', required=True, help='e.g. results/merge_colmap/seed0')
ap.add_argument('--signals', default=None, help='merge_signals.py csv: merge by rule instead of GT oracle')
ap.add_argument('--t1', type=int, default=80, help='rule: max inliers of one cross pair >= t1')
ap.add_argument('--t2', type=float, default=4.5, help='rule: cross pairs / sqrt(|A||B|) < t2')
args = ap.parse_args()
P = args.project
run, out = os.path.join(P, args.run), os.path.join(P, args.out)
gt = pd.read_csv(os.path.join(P, 'data/train_labels.csv'))
sub = pd.read_csv(os.path.join(run, 'submission_c1.csv'))
truth = {(r.dataset, r.image): r.scene for r in gt.itertuples()}

def oracle_groups(ds, reg):
    """GT oracle: clusters with the same majority GT scene."""
    major = {}
    for cl, g in reg.groupby('scene'):
        major[cl] = pd.Series([truth[(ds, n)] for n in g.image]).value_counts().index[0]
    groups = {}
    for cl, sc in major.items():
        if sc != 'outliers':
            groups.setdefault(sc, []).append(cl)
    return groups

def rule_groups(ds):
    """Union-find over cluster pairs that pass the rule; no labels used."""
    d = sig[(sig.dataset == ds) & (sig.maxinl >= args.t1) & (sig.strong_norm < args.t2)]
    parent = {}
    find = lambda x: x if parent.setdefault(x, x) == x else find(parent[x])
    for a, b in zip(d.a, d.b):
        parent[find(a)] = find(b)
    groups = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    return groups

sig = pd.read_csv(args.signals) if args.signals else None
written = []
for ds in sorted(sub.dataset.unique()):
    labels = pd.read_csv(os.path.join(run, ds, 'c1_labels.csv'))
    reg = sub[(sub.dataset == ds) & (sub.scene != 'outliers')]
    if sig is not None:
        groups = rule_groups(ds)
    else:
        groups = oracle_groups(ds, reg)
    rename = {cl: '+'.join(sorted(cls)) for cls in groups.values() if len(cls) > 1 for cl in cls}
    if not rename:
        continue
    os.makedirs(os.path.join(out, ds), exist_ok=True)
    labels['cluster'] = labels.cluster.map(lambda c: rename.get(c, c))
    labels.to_csv(os.path.join(out, ds, 'c1_labels.csv'), index=False)
    shutil.copy(os.path.join(run, ds, 'colmap.db'), os.path.join(out, ds, 'colmap.db'))
    written.append(ds)
    print(ds, sorted(set(rename.values())))

gt[gt.dataset.isin(written)].to_csv(os.path.join(out, 'gt.csv'), index=False)
print('datasets:', written)
