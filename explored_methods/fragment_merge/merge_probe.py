"""Idea 1 probe: merge C1 fragments of the same true scene after SfM, then re-score.

Fragments are grouped with the ground truth (oracle decision). Three versions:
  a  relabel only (no alignment)            -> checks that a bad alignment is neutral
  b  align each fragment with GT centres    -> ceiling of merging
  c  align each fragment with VGGT          -> the real method
Only camera centres matter to the metric, so rotations are carried along unchanged in shape.

    python merge_probe.py --project ~/missions/81-scene-clustering --run results/e2e_final/seed0 \
        --out results/merge_probe/seed0 --datasets amy_gardens fbk_vineyard ...
"""
import argparse, contextlib, io, json, os, sys, time

import numpy as np
import pandas as pd


def parse(s, shape):
    return np.array([float(v) for v in s.split(';')]).reshape(shape)


def fmt(a):
    return ';'.join(f'{v:.9f}' for v in np.asarray(a).ravel())


def umeyama(src, dst):
    """Similarity (s, R, t) with dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var_s if var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def umeyama_ransac(src, dst, iters=500, seed=0):
    """Robust similarity: sample 3 cameras, keep the model with most inliers (threshold relative to dst spread)."""
    n = len(src)
    if n < 3:
        return None
    if n <= 4:
        return umeyama(src, dst)
    rng = np.random.default_rng(seed)
    spread = np.linalg.norm(dst - dst.mean(0), axis=1).mean()
    thr = 0.1 * spread
    best, best_in = None, -1
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            s, R, t = umeyama(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        k = int((err < thr).sum())
        if k > best_in:
            best_in, best = k, err < thr
    if best is None or best.sum() < 3:
        return umeyama(src, dst)
    return umeyama(src[best], dst[best])


def centres(df):
    return np.stack([-parse(r, (3, 3)).T @ parse(t, 3) for r, t in zip(df.rotation_matrix, df.translation_vector)])


def apply_merge(frag, sim_frag_to_common, sim_anchor_to_common):
    """Move a fragment's cameras into the anchor's frame: x_anchor = S_a^-1 (S_f (x_frag))."""
    sf, Rf, tf = sim_frag_to_common
    sa, Ra, ta = sim_anchor_to_common
    M = Ra.T @ Rf                       # rotation frag world -> anchor world
    out = []
    for r, t in zip(frag.rotation_matrix, frag.translation_vector):
        R, tv = parse(r, (3, 3)), parse(t, 3)
        C = -R.T @ tv
        Cc = sf * Rf @ C + tf                    # into common frame
        Ca = Ra.T @ (Cc - ta) / sa               # into anchor frame
        Rn = R @ M.T
        out.append((fmt(Rn), fmt(-Rn @ Ca)))
    return out


def vggt_centres(paths, turns, model, device):
    import torch
    from PIL import Image
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    tmp = []
    tmpdir = os.path.join(os.path.dirname(__file__), '_tmp_upright')
    os.makedirs(tmpdir, exist_ok=True)
    for p in paths:   # feed upright images, as the pipeline's rotation fix does
        k = turns.get(os.path.basename(p), 0)
        if k % 4:
            q = os.path.join(tmpdir, os.path.basename(p))
            Image.fromarray(np.rot90(np.array(Image.open(p).convert('RGB')), k % 4).copy()).save(q)
            tmp.append(q)
        else:
            tmp.append(p)
    imgs = load_and_preprocess_images(tmp, mode='pad').to(device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        pred = model(imgs)
    extr, _ = pose_encoding_to_extri_intri(pred['pose_enc'], imgs.shape[-2:])
    E = extr[0].float().cpu().numpy()
    return np.stack([-e[:, :3].T @ e[:, 3] for e in E])


def score(metric, P, csv, datasets):
    sub = pd.read_csv(csv)
    gt = pd.read_csv(os.path.join(P, 'data/train_labels.csv'))
    tmp_dir = os.path.dirname(csv)
    g = os.path.join(tmp_dir, '_gt_subset.csv')
    gt[gt.dataset.isin(datasets)].to_csv(g, index=False)
    u = os.path.join(tmp_dir, '_sub_subset.csv')
    sub[sub.dataset.isin(datasets)].to_csv(u, index=False)
    res = {}
    for mode in ['harmonic', 'mAA', 'clusterness']:
        with contextlib.redirect_stdout(io.StringIO()):
            _, per = metric.score(gt_csv=g, user_csv=u, thresholds_csv=os.path.join(P, 'data/train_thresholds.csv'),
                                  mask_csv=None, inl_cf=0, strict_cf=-1, verbose=False, combo_mode=mode)
        res[mode] = {k: round(float(v), 2) for k, v in per[0].items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--matches', default='results/e2e_final/matches', help='folder with <ds>/rotations.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', nargs='+', required=True)
    ap.add_argument('--cap', type=int, default=60, help='most images per fragment given to VGGT')
    args = ap.parse_args()
    P = os.path.expanduser(args.project)
    sys.path.append(os.path.join(P, 'code', 'third_party', 'imc25_utils'))
    sys.path.append(os.path.join(P, 'code', 'imc25_utils'))
    import metric
    out = os.path.join(P, args.out)
    os.makedirs(out, exist_ok=True)

    sub = pd.read_csv(os.path.join(P, args.run, 'submission_c1.csv'))
    gt = pd.read_csv(os.path.join(P, 'data/train_labels.csv'))
    import torch
    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained('facebook/VGGT-1B').to('cuda').eval()

    versions = {v: sub.copy() for v in ['a', 'b', 'c']}
    log = {}
    for ds in args.datasets:
        s = sub[(sub.dataset == ds) & (sub.scene != 'outliers')]
        g = gt[gt.dataset == ds].set_index('image')
        rot_f = os.path.join(P, args.matches, ds, 'rotations.json')
        turns = json.load(open(rot_f)) if os.path.isfile(rot_f) else {}
        # true scene of each predicted cluster = majority label of its registered images
        major = {cl: grp.image.map(g.scene).value_counts().idxmax() for cl, grp in s.groupby('scene')}
        log[ds] = {}
        for scene in sorted(set(major.values()) - {'outliers'}):
            frags = sorted([cl for cl, m in major.items() if m == scene], key=lambda c: -(s.scene == c).sum())
            frags = [c for c in frags if (s.scene == c).sum() >= 3]
            if len(frags) < 2:
                continue
            anchor = frags[0]
            entry = {'anchor': anchor, 'anchor_images': int((s.scene == anchor).sum()), 'merged': {}}
            # (b) GT alignment: similarity from each fragment's centres to GT centres (only images of this scene)
            gt_sims = {}
            for cl in frags:
                f = s[s.scene == cl]
                f = f[f.image.map(g.scene) == scene]
                Cg = centres(pd.DataFrame({'rotation_matrix': g.loc[f.image, 'rotation_matrix'].values,
                                           'translation_vector': g.loc[f.image, 'translation_vector'].values}))
                gt_sims[cl] = umeyama_ransac(centres(f), Cg)
            # (c) VGGT alignment: one joint VGGT run over up to `cap` images per fragment
            pick = {}
            for cl in frags:
                f = s[s.scene == cl]
                idx = np.linspace(0, len(f) - 1, min(args.cap, len(f))).round().astype(int)
                pick[cl] = f.iloc[np.unique(idx)]
            joint = pd.concat(pick.values())
            t0 = time.time()
            Cv = vggt_centres([os.path.join(P, 'data/train', ds, n) for n in joint.image], turns, model, 'cuda')
            torch.cuda.empty_cache()
            entry['vggt_images'], entry['vggt_s'] = len(joint), round(time.time() - t0, 1)
            pos = dict(zip(joint.image, range(len(joint))))
            v_sims = {cl: umeyama_ransac(centres(pick[cl]), Cv[[pos[n] for n in pick[cl].image]]) for cl in frags}
            for cl in frags[1:]:
                if gt_sims[cl] is None or v_sims[cl] is None or gt_sims[anchor] is None or v_sims[anchor] is None:
                    entry['merged'][cl] = 'skipped: under 3 cameras'
                    continue
                m = (versions['a'].dataset == ds) & (versions['a'].scene == cl)
                frag = sub[m]
                for v in 'abc':
                    versions[v].loc[m, 'scene'] = anchor
                versions['b'].loc[m, ['rotation_matrix', 'translation_vector']] = apply_merge(frag, gt_sims[cl], gt_sims[anchor])
                versions['c'].loc[m, ['rotation_matrix', 'translation_vector']] = apply_merge(frag, v_sims[cl], v_sims[anchor])
                entry['merged'][cl] = int(m.sum())
            log[ds][scene] = entry
            print(ds, scene, entry, flush=True)

    result = {'log': log, 'scores': {}}
    base_csv = os.path.join(out, 'submission_base.csv')
    sub.to_csv(base_csv, index=False)
    result['scores']['base'] = score(metric, P, base_csv, args.datasets)
    for v, df in versions.items():
        f = os.path.join(out, f'submission_{v}.csv')
        df.to_csv(f, index=False)
        result['scores'][v] = score(metric, P, f, args.datasets)
        print('scored', v, flush=True)
    json.dump(result, open(os.path.join(out, 'merge_probe.json'), 'w'), indent=2)
    print(f"{'dataset':30s} " + ' '.join(f'{k:>22s}' for k in ['base', 'a relabel', 'b GT align', 'c VGGT align']))
    for ds in args.datasets:
        row = []
        for k in ['base', 'a', 'b', 'c']:
            r = result['scores'][k]
            row.append(f"{r['harmonic'][ds]:6.1f} ({r['mAA'][ds]:5.1f}/{r['clusterness'][ds]:5.1f})")
        print(f'{ds:30s} ' + ' '.join(f'{x:>22s}' for x in row))


if __name__ == '__main__':
    main()
