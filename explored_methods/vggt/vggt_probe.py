"""Probe: run VGGT on one C1 cluster, report runtime, memory, per-image confidence and
relative-rotation error against ground truth for the images of the cluster's main true scene.

    python vggt_probe.py --project ~/missions/81-scene-clustering --run results/e2e_final/seed0 \
        --dataset imc2024_lizard_pond --cluster cluster4 --out results/vggt_probe/lizard_cluster4
"""
import argparse, json, os, time

import numpy as np
import pandas as pd
import torch

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def rot_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', required=True)
    ap.add_argument('--run', required=True, help='run folder with <dataset>/c1_labels.csv, relative to project')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--cluster', required=True)
    ap.add_argument('--out', required=True, help='output folder, relative to project')
    args = ap.parse_args()

    P = os.path.expanduser(args.project)
    lab = pd.read_csv(os.path.join(P, args.run, args.dataset, 'c1_labels.csv'))
    names = lab[lab.cluster == args.cluster].image.tolist()
    gt = pd.read_csv(os.path.join(P, 'data', 'train_labels.csv'))
    gt = gt[gt.dataset == args.dataset].set_index('image')
    paths = [os.path.join(P, 'data', 'train', args.dataset, n) for n in names]

    device = 'cuda'
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    t0 = time.time()
    model = VGGT.from_pretrained('facebook/VGGT-1B').to(device).eval()
    t_load = time.time() - t0

    images = load_and_preprocess_images(paths).to(device)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t1 = time.time()
    with torch.no_grad(), torch.autocast('cuda', dtype=dtype):
        pred = model(images)
    torch.cuda.synchronize()
    t_inf = time.time() - t1
    extr, intr = pose_encoding_to_extri_intri(pred['pose_enc'], images.shape[-2:])
    extr = extr[0].float().cpu().numpy()                     # (N, 3, 4) camera from world
    conf = pred['depth_conf'][0].float().cpu().numpy()       # (N, H, W)
    conf_img = conf.reshape(len(names), -1).mean(1)

    rows = []
    for n, c in zip(names, conf_img):
        rows.append({'image': n, 'gt_scene': gt.loc[n, 'scene'], 'mean_depth_conf': round(float(c), 3)})
    df = pd.DataFrame(rows).sort_values('mean_depth_conf', ascending=False)

    # relative rotation error on pairs of images from the cluster's main true scene
    scenes = df[df.gt_scene != 'outliers'].gt_scene.value_counts()
    main_scene = scenes.index[0] if len(scenes) else None
    errs = []
    if main_scene is not None:
        idx = [i for i, n in enumerate(names) if gt.loc[n, 'scene'] == main_scene]
        Rg = {i: np.array([float(v) for v in gt.loc[names[i], 'rotation_matrix'].split(';')]).reshape(3, 3) for i in idx}
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                Rp = extr[j, :, :3] @ extr[i, :, :3].T
                Rt = Rg[j] @ Rg[i].T
                errs.append(rot_angle(Rp.T @ Rt))
    errs = np.array(errs)

    summary = {
        'dataset': args.dataset, 'cluster': args.cluster, 'images': len(names),
        'gt_scenes': df.gt_scene.value_counts().to_dict(),
        'input_shape': list(images.shape),
        'model_load_s': round(t_load, 1), 'inference_s': round(t_inf, 2),
        'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2),
        'main_scene': main_scene, 'pairs': int(len(errs)),
        'rel_rot_err_median_deg': round(float(np.median(errs)), 2) if len(errs) else None,
        'rel_rot_err_under_5deg': round(float((errs < 5).mean()), 3) if len(errs) else None,
        'rel_rot_err_under_10deg': round(float((errs < 10).mean()), 3) if len(errs) else None,
    }
    out = os.path.join(P, args.out)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'per_image.csv'), index=False)
    np.save(os.path.join(out, 'extrinsics.npy'), extr)
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
