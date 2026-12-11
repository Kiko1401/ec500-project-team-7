"""Split the final score per dataset into mAA and clustering score, and measure scene fragmentation."""
import io, contextlib, os, sys
import pandas as pd
P = os.path.expanduser('~/missions/81-scene-clustering')
sys.path.append(os.path.join(P, 'code', 'third_party', 'imc25_utils'))
sys.path.append(os.path.join(P, 'code', 'imc25_utils'))
import metric
run = os.path.join(P, sys.argv[1])
sub_csv = os.path.join(run, 'submission_c1.csv')
kw = dict(gt_csv=os.path.join(P, 'data/train_labels.csv'), user_csv=sub_csv,
          thresholds_csv=os.path.join(P, 'data/train_thresholds.csv'), mask_csv=None, inl_cf=0, strict_cf=-1, verbose=False)
res = {}
for mode in ['harmonic', 'mAA', 'clusterness']:
    with contextlib.redirect_stdout(io.StringIO()):
        f, per = metric.score(combo_mode=mode, **kw)
    res[mode] = per[0]
gt = pd.read_csv(kw['gt_csv']); sub = pd.read_csv(sub_csv)
print(f"{'dataset':34s} {'final':>6s} {'mAA':>6s} {'clust':>6s}  gt_scenes  pred_clusters  best-cluster share per gt scene")
for ds in sorted(res['harmonic']):
    g = gt[gt.dataset == ds]; s = sub[sub.dataset == ds].set_index('image')
    scenes = [x for x in g.scene.unique() if x != 'outliers']
    pred = [x for x in s.scene.unique() if x != 'outliers']
    share = {}
    for sc in scenes:
        imgs = g[g.scene == sc].image
        lab = s.loc[s.index.intersection(imgs), 'scene']
        lab = lab[lab != 'outliers']
        share[sc] = f"{lab.value_counts().iloc[0] if len(lab) else 0}/{len(imgs)}"
    print(f"{ds:34s} {100*res['harmonic'][ds]:6.1f} {100*res['mAA'][ds]:6.1f} {100*res['clusterness'][ds]:6.1f}  {len(scenes):9d}  {len(pred):13d}  {share}")
