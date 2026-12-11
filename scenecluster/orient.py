"""Stage 0: find images that are turned by 90, 180 or 270 degrees.

Each image is described and matched at its 4 orientations. DINOv2 descriptors pick its 3 most similar
neighbours (rotation-aware). ALIKED + LightGlue + fundamental-matrix RANSAC count verified inliers
between every orientation of the image and its neighbours. The orientation with the most inliers wins
only when it has at least `min_count` inliers and `min_gain` times the inliers of the original
orientation. A second pass repeats the count against neighbours that are already upright.
Returns {file name: quarter turns}, the same convention as np.rot90 (see rotation.py).
"""
import os

import cv2
import kornia.feature as KF
import numpy as np
import torch
import torch.nn.functional as F
from lightglue import ALIKED
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from .matching import DINO_MODEL, load_torch_image

N_NEIGHBOURS = 3


def choose_rotation(counts, min_gain, min_count):
    counts = np.asarray(counts, dtype=float)
    best = int(np.argmax(counts))
    if best != 0 and counts[best] >= min_count and counts[best] >= min_gain * max(counts[0], 1):
        return best
    return 0


def _inliers(kp1, kp2, idxs):
    if len(idxs) < 8:
        return 0
    i = idxs.cpu().numpy()
    p1 = kp1[i[:, 0]].cpu().numpy().astype(np.float64)
    p2 = kp2[i[:, 1]].cpu().numpy().astype(np.float64)
    try:
        _, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
    except cv2.error:
        return 0
    return 0 if mask is None else int(mask.sum())


@torch.inference_mode()
def detect_rotations(fnames, device, min_gain=4.0, min_count=30, num_features=4096, resize_to=1024):
    n = len(fnames)
    names = [os.path.basename(f) for f in fnames]
    if n < 4:
        return {}
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    dino = AutoModel.from_pretrained(DINO_MODEL).eval().to(device)
    extractor = ALIKED(max_num_keypoints=num_features, detection_threshold=0.05, resize=resize_to).eval().to(device)
    matcher = KF.LightGlueMatcher('aliked', {'width_confidence': -1, 'depth_confidence': -1,
                                              'mp': 'cuda' in str(device)}).eval().to(device)
    D = np.zeros((n, 4, dino.config.hidden_size), np.float32)
    feats = {}
    for i, f in enumerate(tqdm(fnames, desc='orient features')):
        img = load_torch_image(f)
        for k in range(4):
            r = torch.rot90(img, k, dims=(2, 3))
            h = dino(**processor(images=r, return_tensors='pt', do_rescale=False).to(device)).last_hidden_state[:, 1:].max(dim=1)[0]
            D[i, k] = F.normalize(h, dim=1).cpu().numpy()[0]
            out = extractor.extract(r.to(device))
            kp = out['keypoints'].reshape(-1, 2)
            feats[(i, k)] = (kp, out['descriptors'].reshape(len(kp), -1))
    S = np.einsum('ikd,jd->ijk', D, D[:, 0]).max(2)
    np.fill_diagonal(S, -np.inf)
    nbrs = np.argsort(-S, 1)[:, :N_NEIGHBOURS]

    def pass_(prev):
        est = {}
        for i in tqdm(range(n), desc='orient match'):
            counts = []
            for k in range(4):
                total = 0
                for j in nbrs[i]:
                    (kp1, d1), (kp2, d2) = feats[(i, k)], feats[(int(j), prev.get(int(j), 0))]
                    _, idxs = matcher(d1, d2, KF.laf_from_center_scale_ori(kp1[None]), KF.laf_from_center_scale_ori(kp2[None]))
                    total += _inliers(kp1, kp2, idxs)
                counts.append(total)
            est[i] = choose_rotation(counts, min_gain, min_count)
        return est

    est = pass_(pass_({}))
    del feats, dino, extractor, matcher
    torch.cuda.empty_cache()
    return {names[i]: k for i, k in est.items() if k}
