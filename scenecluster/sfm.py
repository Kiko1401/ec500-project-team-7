"""C1 stage 2: run SfM separately inside each C1 cluster and score with the official metric.

B0 lets COLMAP decide the scenes (one incremental_mapping over all images).
B0+C1 instead runs incremental_mapping once per C1 cluster (from c1_labels.csv), reusing
the matches already verified in B0's colmap.db, so no GPU is needed.

Labelling rule: an image SfM cannot register inside its cluster is labelled an outlier (default).
--keep-unregistered keeps its cluster label instead (pose = nan). On 8 SCC datasets the default
scores 58.11 vs 57.21 and detects 67/122 true outliers vs 5/122.

Usage:
    python c1/c1_cluster.py --cache cache/run1/cache --data data      # writes c1_labels.csv
    python c1/c1_sfm.py     --cache cache/run1/cache --data data --gt cache/run1/gt_subset.csv
"""
import argparse, json, os, queue, shutil, sys, time

import numpy as np
import pandas as pd
import pycolmap

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, '..', 'third_party', 'imc25_utils'), os.path.join(HERE, '..', 'imc25_utils')):
    if os.path.isdir(_p):
        sys.path.append(_p)
import metric  # noqa: E402

NAN_R = ';'.join(['nan'] * 9)
NAN_T = ';'.join(['nan'] * 3)


def arr_to_str(a):
    return ';'.join(f'{x:.09f}' for x in np.asarray(a).reshape(-1))


def poses_from_reconstruction(rec):
    out = {}
    for im in rec.images.values():
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        out[im.name] = (cfw.rotation.matrix(), np.asarray(cfw.translation))
    return out


def set_opt(opts, key, value):
    obj = opts
    *path, leaf = key.split('.')
    for p in path:
        obj = getattr(obj, p)
    setattr(obj, leaf, value)


def _mean_reproj(rec):
    try:
        return float(rec.compute_mean_reprojection_error())
    except Exception:
        return float('inf')


def sfm_cluster(db_path, image_dir, names, work, threads, overrides=None, best_of=1, seed=0, mapper='incremental', attempt=0):
    """Return ([{name: (R, t)}, ...], model sizes) from the models built from `names` only, largest first.

    mapper 'incremental' runs COLMAP incremental mapping best_of times with different random seeds,
    'global' runs one global mapping (GLOMAP), 'both' runs all of them. The pick is the run whose
    largest model has the most registered images, then the lowest mean reprojection error.
    No labels are used.
    """
    runs = []
    if mapper in ('incremental', 'both'):
        runs += [('incremental', i) for i in range(best_of)]
    if mapper in ('global', 'both'):
        runs.append(('global', 0))
    best, best_key, sizes = [], None, []
    for n_run, (kind, i) in enumerate(runs):
        w = work if len(runs) == 1 else f'{work}_try{n_run}'
        shutil.rmtree(w, ignore_errors=True)
        os.makedirs(w)
        if kind == 'incremental':
            opts = pycolmap.IncrementalPipelineOptions()
            opts.max_num_models = 25
        else:
            opts = pycolmap.GlobalPipelineOptions()
        opts.min_model_size = 3
        opts.image_names = list(names)
        opts.num_threads = threads
        if len(runs) > 1 or attempt:
            opts.random_seed = seed * 1000 + n_run + 100 * attempt
        if kind == 'incremental':
            for k, v in (overrides or {}).items():
                set_opt(opts, k, v)
        run = pycolmap.incremental_mapping if kind == 'incremental' else pycolmap.global_mapping
        try:
            maps = run(database_path=db_path, image_path=image_dir, output_path=w, options=opts)
        except Exception as e:   # a failed run only loses its own candidate
            print(f'{kind} mapping failed on {os.path.basename(work)}: {e}', flush=True)
            maps = {}
        if len(runs) > 1:
            shutil.rmtree(w, ignore_errors=True)
        if not maps:
            continue
        recs = sorted(maps.values(), key=lambda r: r.num_reg_images(), reverse=True)
        key = (recs[0].num_reg_images(), -_mean_reproj(recs[0]))
        if best_key is None or key > best_key:
            best, best_key = [poses_from_reconstruction(r) for r in recs], key
            sizes = [r.num_reg_images() for r in recs]
    return best, sizes


def _child(q, args, kwargs):
    q.put(sfm_cluster(*args, **kwargs))


def sfm_cluster_safe(*args, retries=2, **kwargs):
    """sfm_cluster in a child process. pycolmap sometimes dies with a segmentation fault, which would
    end the whole run. A crashed child is retried with another random seed, then the cluster gets no poses."""
    import multiprocessing as mp
    ctx = mp.get_context('fork')
    for attempt in range(retries + 1):
        q = ctx.Queue()
        p = ctx.Process(target=_child, args=(q, args, {**kwargs, 'attempt': attempt}))
        p.start()
        result = None
        while True:
            try:
                result = q.get(timeout=2)
                break
            except queue.Empty:
                if not p.is_alive():   # the child is gone: take a last result if it was sent in time
                    try:
                        result = q.get(timeout=1)
                    except queue.Empty:
                        pass
                    break
        p.join()
        if p.exitcode == 0 and result is not None:
            return result
        print(f'mapping child failed (exit {p.exitcode}) on {os.path.basename(args[3])}, attempt {attempt + 1}', flush=True)
    return [], []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True, help='folder with <dataset>/colmap.db and c1_labels.csv')
    ap.add_argument('--data', required=True, help='competition data folder')
    ap.add_argument('--gt', required=True, help='ground-truth csv restricted to these datasets')
    ap.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--keep-unregistered', action='store_true',
                    help='keep the C1 cluster label for images SfM could not register (default: mark them outliers)')
    ap.add_argument('--out', default=None, help='submission csv (default <cache>/submission_c1.csv)')
    ap.add_argument('--seed', type=int, default=None, help='COLMAP random seed (default: COLMAP default)')
    ap.add_argument('--mapper-opt', action='append', default=[], metavar='KEY=JSON',
                    help='COLMAP option override, e.g. mapper.filter_max_reproj_error=2.0 (repeatable)')
    ap.add_argument('--extra-models', type=int, default=0, metavar='MIN',
                    help='also output every further model of a cluster with at least MIN images as its own scene (0 = off)')
    ap.add_argument('--mapper', choices=['incremental', 'global', 'both'], default='incremental')
    ap.add_argument('--best-of', type=int, default=1, help='run the mapper N times per cluster and keep the best model')
    args = ap.parse_args()
    overrides = {k: json.loads(v) for k, v in (o.split('=', 1) for o in args.mapper_opt)}
    if args.seed is not None:
        pycolmap.set_random_seed(args.seed)

    rows, log = [], {}
    for ds in sorted(os.listdir(args.cache)):
        lab_csv = os.path.join(args.cache, ds, 'c1_labels.csv')
        if not os.path.isfile(lab_csv):
            continue
        labels = pd.read_csv(lab_csv)
        db = os.path.join(args.cache, ds, 'colmap.db')
        image_dir = os.path.join(args.data, 'train', ds)
        log[ds] = {}
        for cl, grp in labels.groupby('cluster'):
            names = grp.image.tolist()
            if cl == 'outliers':
                rows += [(ds, 'outliers', n, NAN_R, NAN_T) for n in names]
                continue
            t0 = time.time()
            models, sizes = sfm_cluster_safe(db, image_dir, names,
                                        os.path.join(args.cache, ds, 'c1_models', cl), args.threads,
                                        overrides, args.best_of, args.seed or 0, args.mapper)
            keep = models[:1] + [m for m in models[1:] if args.extra_models and len(m) >= args.extra_models]
            # an image can sit in several models: the largest one wins
            owner = {n: (cl if k == 0 else f'{cl}_m{k}', m[n]) for k, m in reversed(list(enumerate(keep))) for n in m}
            for n in names:
                if n in owner:
                    scene, (R, t) = owner[n]
                    rows.append((ds, scene, n, arr_to_str(R), arr_to_str(t)))
                else:   # not registered: outlier (default) or keep the cluster label (--keep-unregistered)
                    rows.append((ds, cl if args.keep_unregistered else 'outliers', n, NAN_R, NAN_T))
            poses = owner
            log[ds][cl] = {'images': len(names), 'registered': len(poses),
                           'models': sizes, 'seconds': round(time.time() - t0, 1)}
            print(f'{ds} {cl}: {len(poses)}/{len(names)} registered, models {sizes}, '
                  f'{time.time() - t0:.0f}s', flush=True)

    sub = pd.DataFrame(rows, columns=['dataset', 'scene', 'image', 'rotation_matrix', 'translation_vector'])
    out = args.out or os.path.join(args.cache, 'submission_c1.csv')
    sub.to_csv(out, index=False)

    final, per_ds = metric.score(gt_csv=args.gt, user_csv=out,
                                 thresholds_csv=os.path.join(args.data, 'train_thresholds.csv'),
                                 mask_csv=None, inl_cf=0, strict_cf=-1, verbose=True)
    res = {'final_score': float(final[0]), 'dataset_scores': {k: float(v) for k, v in per_ds[0].items()},
           'clusters': log}
    with open(os.path.join(args.cache, 'scores_c1.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: res[k] for k in ('final_score', 'dataset_scores')}, indent=2))


if __name__ == '__main__':
    main()
