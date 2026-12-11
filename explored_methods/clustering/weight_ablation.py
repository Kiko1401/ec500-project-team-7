"""Edge-weight ablation with Leiden, from graph_ablation.py (C1_Extended_Analysis.tar.gz): weight family only.
Cached B0 view graphs, no matching or SfM. Functions weights/predict/assess copied verbatim; resolution 0.1 added."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, precision_recall_fscore_support

root = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / 'code/c1'))
from c1_cluster import load_view_graph, cluster_leiden, cluster_components, clustering_scores

def weights(e, mode):
    n=np.log1p(e.inliers.to_numpy(float)); r=e.ratio.to_numpy(float); c=e.coverage.to_numpy(float)
    return {'count':e.inliers.to_numpy(float),'log':n,'log_ratio':n*r,'log_coverage':n*c,'full':n*r*c}[mode]

def predict(ids,e,mode='full',method='Leiden',resolution=1.,seed=0):
    w=weights(e,mode); keep=np.isfinite(w)&(w>0); e=e.loc[keep].reset_index(drop=True); w=w[keep]
    if e.empty: return {}
    return cluster_leiden(ids,e,w,resolution=resolution,min_size=3,seed=seed)

def assess(ids,names,gt,lab):
    y=[gt[names[i]] for i in ids]; z=[str(lab[i]) if i in lab else 'outliers' for i in ids]
    s=clustering_scores(dict(zip([names[i] for i in ids],z)),gt)
    return dict(ARI=adjusted_rand_score(y,z),NMI=normalized_mutual_info_score(y,z),P=s['P'],R=s['R'],cluster_F=s['F'],clusters=s['n_clusters'])

gtall = pd.read_csv(root/'data/train_labels.csv'); rows = []; skipped = []
for dsdir in sorted((root/'results/b0').iterdir()):
    ds = dsdir.name; db = dsdir/'cache'/ds/'colmap.db'
    if not db.is_file(): continue
    gt = dict(zip(*gtall.loc[gtall.dataset==ds,['image','scene']].values.T)); names, e = load_view_graph(str(db)); ids = list(names)
    if not ids or set(names.values()) != set(gt):
        skipped.append(f'{ds}: db {len(ids)} vs GT {len(gt)} images'); continue
    e15 = e[e.inliers>=15].reset_index(drop=True)
    for res in [1.0, 0.1]:
        for m in ['count','log','log_ratio','log_coverage','full']:
            for s in range(3):
                rows.append(dict(dataset=ds, resolution=res, weight=m, seed=s, **assess(ids,names,gt,predict(ids,e15,m,'Leiden',res,s))))
df = pd.DataFrame(rows); df.to_csv(out/'weight_per_seed.csv', index=False)
met = ['ARI','NMI','P','R','cluster_F','clusters']
per = df.groupby(['resolution','weight','dataset'])[met].mean().reset_index()
summ = per.groupby(['resolution','weight']).agg({**{k:'mean' for k in met[:-1]}, 'clusters':'sum'}).reset_index()
seedsd = df.groupby(['resolution','weight','seed']).cluster_F.mean().groupby(['resolution','weight']).agg(lambda x: x.max()-x.min()).rename('F_seed_range')
summ = summ.merge(seedsd.reset_index(), on=['resolution','weight']); summ.to_csv(out/'weight_summary.csv', index=False)
print('datasets:', per.dataset.nunique(), '| skipped:', skipped or 'none')
pd.set_option('display.width', 200); print(summ.round(4).to_string(index=False))
