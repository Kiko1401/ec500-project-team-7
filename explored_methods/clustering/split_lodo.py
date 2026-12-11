"""Leave-one-dataset-out choice of the split ratio, on cached B0 view graphs, clustering F only (no SfM).

Fixed: weight count, resolution 0.1, min inliers 15, min size 3, no merge, split min size 10.
For each held-out dataset, the ratio with the best mean F on the other 12 is chosen and scored on it.
Usage: python split_lodo.py <project> <graphs.pkl> <out_dir>
"""
import os, pickle, sys
import pandas as pd

P, GRAPHS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(P, 'code', 'c1'))
from c1_cluster import OUTLIER, cluster_leiden, clustering_scores, edge_weight

RATIOS = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
graphs = pickle.load(open(GRAPHS, 'rb'))
rows = []
for r in RATIOS:
    for ds, (names, edges, gt) in graphs.items():
        e = edges[edges.inliers >= 15].reset_index(drop=True)
        lab = cluster_leiden(list(names), e, edge_weight(e, 'count', 1), 0.1, 3, 0.0,
                             split_ratio=r, split_min_size=10)
        s = clustering_scores({names[i]: lab.get(i, OUTLIER) for i in names}, gt)
        rows.append({'split_ratio': r, 'dataset': ds, **s})
df = pd.DataFrame(rows)

folds = []
for ds in sorted(df.dataset.unique()):
    train = df[df.dataset != ds].groupby('split_ratio').F.mean()
    best = train.idxmax()
    held = df[(df.dataset == ds) & (df.split_ratio == best)].iloc[0]
    folds.append({'held_out': ds, 'chosen_ratio': best, 'train_mean_F': round(train.max(), 4),
                  'held_out_F': round(held.F, 4)})
folds = pd.DataFrame(folds)

os.makedirs(OUT, exist_ok=True)
df.to_csv(os.path.join(OUT, 'grid.csv'), index=False)
folds.to_csv(os.path.join(OUT, 'lodo.csv'), index=False)
pd.set_option('display.width', 200)
print('Mean F over 13 datasets per ratio:')
print(df.groupby('split_ratio').F.mean().round(4).to_string())
print('\nLODO folds:')
print(folds.to_string(index=False))
print('\nChosen ratio counts:', folds.chosen_ratio.value_counts().to_dict())
print('LODO mean held-out F:', round(folds.held_out_F.mean(), 4))
