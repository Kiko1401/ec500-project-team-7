"""Orientation helpers: images flagged as rotated are turned upright before feature extraction,
and the keypoints are mapped back to the pixel frame of the original image.
k counts counter-clockwise quarter turns, the same as np.rot90(img, k)."""
import numpy as np


def rotate_image(img, k):
    """Rotate an HxW(xC) array by k*90 deg counter-clockwise (same as np.rot90)."""
    return np.ascontiguousarray(np.rot90(img, k % 4))


def kpts_rotated_to_original(xy, k, width, height):
    """Map keypoints (N,2: x=col, y=row) found in rot90(img, k) back to the original image.
    width, height: size of the ORIGINAL image. Uses pixel-index geometry, so it is exact
    for integer pixels and correct to sub-pixel accuracy for detector outputs."""
    xy = np.asarray(xy, dtype=np.float64).copy()
    k = k % 4
    W, H = width, height
    # Undo one CCW quarter turn at a time. For rot90 with k=1 applied to an image of size
    # (h, w): rotated pixel (row=i, col=j) comes from original (row=j, col=w-1-i).
    sizes = [(W, H)]
    for _ in range(k):
        w, h = sizes[-1]
        sizes.append((h, w))          # size after each turn
    for step in range(k, 0, -1):
        w, h = sizes[step - 1]        # size BEFORE this turn
        x_r, y_r = xy[:, 0].copy(), xy[:, 1].copy()
        xy[:, 0] = (w - 1) - y_r
        xy[:, 1] = x_r
    return xy.astype(np.float32)
