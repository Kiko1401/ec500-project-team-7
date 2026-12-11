"""Run the full pipeline from raw images: matching, clustering, SfM, official metric.

    python -m scenecluster.run --data examples --out out --seeds 0

--data holds train/<dataset>/<images>, train_labels.csv and train_thresholds.csv (the competition layout).
Output: <out>/matches/<dataset>/colmap.db, <out>/seed<k>/<dataset>/..., <out>/summary.json
"""
import argparse, json, os, shutil, sys

import numpy as np
import pandas as pd
import torch

from . import cluster, matching, merge, orient, sfm

# One place for the final setting. Clustering: Leiden on inlier counts with the split step.
CLUSTER_ARGS = ['--weight', 'count', '--resolution', '0.1', '--min-inliers', '15',
                '--split-ratio', '0.3', '--split-min-size', '10']
# SfM: COLMAP incremental mapping inside each cluster.
SFM_ARGS = ['--mapper-opt', 'mapper.filter_max_reproj_error=2.0']
# Orientation: turn an image upright when another orientation has at least ROT_GAIN times the inliers and ROT_MIN inliers.
ROT_GAIN, ROT_MIN = 1.5, 30


def call_main(module, argv):
    old = sys.argv
    sys.argv = [module.__name__] + argv
    try:
        module.main()
    finally:
        sys.argv = old


def merge_fragments(sd, datasets):
    """Stage 2b: rewrite each <sd>/<dataset>/c1_labels.csv with fragments of one scene joined (no labels used)."""
    for ds in datasets:
        lab_csv = os.path.join(sd, ds, 'c1_labels.csv')
        lab = pd.read_csv(lab_csv)
        new, merged = merge.merge_labels(os.path.join(sd, ds, 'colmap.db'), dict(zip(lab.image, lab.cluster)))
        pd.DataFrame({'image': list(new), 'cluster': list(new.values())}).to_csv(lab_csv, index=False)
        print(f'{ds}: fragment merge {merged or "none"}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--reuse-matches', action='store_true', help='skip matching when <out>/matches/<dataset>/colmap.db exists')
    ap.add_argument('--exhaustive-below', type=int, default=20, help='datasets with at most this many images match all pairs')
    ap.add_argument('--keypoints', type=int, default=8192)
    ap.add_argument('--resize', type=int, default=1024)
    ap.add_argument('--rotations', default=None, help='json {dataset: {image: quarter turns}}: use these instead of detecting rotated images')
    ap.add_argument('--no-rotation-fix', action='store_true', help='skip the orientation stage')
    ap.add_argument('--matching-only', action='store_true', help='stop after stage 1 (databases in <out>/matches)')
    ap.add_argument('--no-merge', action='store_true', help='skip the fragment merge (stage 2b)')
    args = ap.parse_args()

    rot = json.load(open(args.rotations)) if args.rotations else {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train = os.path.join(args.data, 'train')
    datasets = sorted(d for d in os.listdir(train) if os.path.isdir(os.path.join(train, d)))
    for ds in datasets:
        out_ds = os.path.join(args.out, 'matches', ds)
        if args.reuse_matches and os.path.isfile(os.path.join(out_ds, 'colmap.db')):
            continue
        if args.rotations:
            turns = rot.get(ds, {})
        elif args.no_rotation_fix:
            turns = {}
        else:
            fn = sorted(os.path.join(train, ds, f) for f in os.listdir(os.path.join(train, ds)) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
            turns = orient.detect_rotations(fn, device, ROT_GAIN, ROT_MIN)
            print(f'{ds}: {len(turns)} of {len(fn)} images turned upright', flush=True)
            os.makedirs(out_ds, exist_ok=True)
            json.dump(turns, open(os.path.join(out_ds, 'rotations.json'), 'w'), indent=1)
        matching.run_dataset(os.path.join(train, ds), out_ds, device, args.exhaustive_below, args.keypoints, args.resize, turns)

    if args.matching_only:
        return
    gt = os.path.join(args.data, 'train_labels.csv')
    finals = {}
    for seed in args.seeds:
        sd = os.path.join(args.out, f'seed{seed}')
        for ds in datasets:
            os.makedirs(os.path.join(sd, ds), exist_ok=True)
            shutil.copy(os.path.join(args.out, 'matches', ds, 'colmap.db'), os.path.join(sd, ds, 'colmap.db'))
        call_main(cluster, ['--cache', sd, '--data', args.data, '--b0-csv', 'none'] + CLUSTER_ARGS)
        if not args.no_merge:
            merge_fragments(sd, datasets)
        call_main(sfm, ['--cache', sd, '--data', args.data, '--gt', gt, '--threads', str(args.threads),
                        '--seed', str(seed)] + SFM_ARGS)
        with open(os.path.join(sd, 'scores_c1.json')) as f:
            finals[seed] = json.load(f)['final_score']

    summary = {'final_score_per_seed': finals, 'mean': float(np.mean(list(finals.values())))}
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('\nFINAL SCORE per seed:', {k: round(v, 2) for k, v in finals.items()}, 'mean', round(summary['mean'], 2))


if __name__ == '__main__':
    main()
