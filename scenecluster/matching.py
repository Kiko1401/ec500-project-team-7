"""Stage 1: image pairs, ALIKED features, LightGlue matches, COLMAP database.

Per dataset it writes <out>/<dataset>/colmap.db with geometrically verified matches.
The settings are the ones of the B0 baseline: DINOv2 shortlist, ALIKED 4096 keypoints at 1024 px,
LightGlue with at least 25 matches per pair.
"""
import gc, os, shutil, sys, time

import cv2
import h5py
import kornia.feature as KF
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from lightglue import ALIKED
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', 'third_party', 'imc25_utils'))
import database  # noqa: E402

# database.py uses ndarray.tostring()/np.fromstring, removed in NumPy 2.
database.array_to_blob = lambda a: a.tobytes()
database.blob_to_array = lambda b, dtype, shape=(-1,): np.frombuffer(b, dtype=dtype).reshape(*shape)
from database import COLMAPDatabase  # noqa: E402
from h5_to_db import add_keypoints, add_matches  # noqa: E402
from .rotation import kpts_rotated_to_original  # noqa: E402

DINO_MODEL = 'facebook/dinov2-base'


def load_torch_image(fname, device='cpu', k=0):
    """Image as a 1x3xHxW float tensor in [0, 1], turned by k counter-clockwise quarter turns."""
    img = cv2.cvtColor(cv2.imread(fname, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return torch.rot90(torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)[None], k, dims=(2, 3)).to(device)


def global_descriptors(fnames, device, rotations):
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).eval().to(device)
    out = []
    for f in tqdm(fnames, desc='dino'):
        with torch.inference_mode():
            inputs = processor(images=load_torch_image(f, k=rotations.get(os.path.basename(f), 0)), return_tensors='pt', do_rescale=False).to(device)
            h = model(**inputs).last_hidden_state[:, 1:]
            out.append(F.normalize(h.max(dim=1)[0], dim=1, p=2).cpu())
    return torch.cat(out, dim=0)


def shortlist_pairs(fnames, device, rotations, sim_th=0.3, min_pairs=20, exhaustive_if_less=20):
    n = len(fnames)
    if n <= exhaustive_if_less:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    descs = global_descriptors(fnames, device, rotations)
    dm = torch.cdist(descs, descs, p=2).numpy()
    ar = np.arange(n)
    pairs = set()
    for i in range(n - 1):
        to_match = ar[dm[i] <= sim_th]
        if len(to_match) < min_pairs:
            to_match = np.argsort(dm[i])[:min_pairs]
        pairs.update(tuple(sorted((i, int(j)))) for j in to_match if j != i)
    return sorted(pairs)


def detect_aliked(fnames, feature_dir, device, rotations, num_features=4096, resize_to=1024):
    extractor = ALIKED(max_num_keypoints=num_features, detection_threshold=0.05, resize=resize_to).eval().to(device)
    with h5py.File(f'{feature_dir}/keypoints.h5', 'w') as f_kp, h5py.File(f'{feature_dir}/descriptors.h5', 'w') as f_desc:
        for path in tqdm(fnames, desc='aliked'):
            k = rotations.get(os.path.basename(path), 0)
            with torch.inference_mode():
                feats = extractor.extract(load_torch_image(path, device, k))
            kpts = feats['keypoints'].reshape(-1, 2).cpu().numpy()
            if k:   # keypoints were found in the upright image: map them back to the file's frame
                h, w = cv2.imread(path, cv2.IMREAD_COLOR).shape[:2]
                kpts = kpts_rotated_to_original(kpts, k, w, h)
            f_kp[os.path.basename(path)] = kpts
            f_desc[os.path.basename(path)] = feats['descriptors'].reshape(len(kpts), -1).cpu().numpy()


def match_lightglue(fnames, pairs, feature_dir, device, min_matches=25):
    matcher = KF.LightGlueMatcher('aliked', {'width_confidence': -1, 'depth_confidence': -1,
                                              'mp': 'cuda' in str(device)}).eval().to(device)
    with h5py.File(f'{feature_dir}/keypoints.h5', 'r') as f_kp, h5py.File(f'{feature_dir}/descriptors.h5', 'r') as f_desc, \
            h5py.File(f'{feature_dir}/matches.h5', 'w') as f_match:
        for i, j in tqdm(pairs, desc='lightglue'):
            k1, k2 = os.path.basename(fnames[i]), os.path.basename(fnames[j])
            kp1, kp2 = (torch.from_numpy(f_kp[k][...]).to(device) for k in (k1, k2))
            d1, d2 = (torch.from_numpy(f_desc[k][...]).to(device) for k in (k1, k2))
            with torch.inference_mode():
                _, idxs = matcher(d1, d2, KF.laf_from_center_scale_ori(kp1[None]), KF.laf_from_center_scale_ori(kp2[None]))
            if len(idxs) >= min_matches:
                f_match.require_group(k1).create_dataset(k2, data=idxs.cpu().numpy().reshape(-1, 2))


def build_database(images_dir, feature_dir, database_path):
    if os.path.isfile(database_path):
        os.remove(database_path)
    db = COLMAPDatabase.connect(database_path)
    db.create_tables()
    fname_to_id = add_keypoints(db, feature_dir, images_dir, '', 'simple-pinhole', False)
    add_matches(db, feature_dir, fname_to_id)
    db.commit()
    db.close()
    pycolmap.match_exhaustive(database_path)   # geometric verification of the imported matches


def run_dataset(images_dir, out_dir, device, exhaustive_if_less=20, num_features=4096, resize_to=1024, rotations=None):
    """Write <out_dir>/colmap.db for the images in images_dir. Return seconds per step.

    Datasets with at most `exhaustive_if_less` images match every pair. `rotations` maps an image
    name to the quarter turns that make it upright."""
    rotations = rotations or {}
    os.makedirs(out_dir, exist_ok=True)
    fnames = sorted(os.path.join(images_dir, f) for f in os.listdir(images_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    feat = os.path.join(out_dir, 'features')
    os.makedirs(feat, exist_ok=True)
    t = {}
    t0 = time.time(); pairs = shortlist_pairs(fnames, device, rotations, exhaustive_if_less=exhaustive_if_less); t['pairs'] = time.time() - t0
    t0 = time.time(); detect_aliked(fnames, feat, device, rotations, num_features=num_features, resize_to=resize_to); t['features'] = time.time() - t0
    t0 = time.time(); match_lightglue(fnames, pairs, feat, device); t['matches'] = time.time() - t0
    t0 = time.time(); build_database(images_dir, feat, os.path.join(out_dir, 'colmap.db')); t['verify'] = time.time() - t0
    shutil.rmtree(feat, ignore_errors=True)
    gc.collect()
    print(f'{os.path.basename(out_dir)}: {len(fnames)} images, {len(pairs)} pairs, '
          + ', '.join(f'{k} {v:.0f}s' for k, v in t.items()), flush=True)
    return t
