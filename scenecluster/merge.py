"""Fragment merge: join C1 clusters that are pieces of one scene, before SfM. No labels are used.

For clusters A and B, from the verified pairs in colmap.db:
    m = inliers of the strongest image pair linking A and B
    d = pairs with at least MIN_INLIERS inliers linking A and B / sqrt(|A| |B|)
A and B are merged when m >= M_MIN and d < D_MAX, closed transitively (union-find).
True fragments share a few strongly overlapping pairs (high m, low d); look-alike scenes share
many moderate pairs (high d). Thresholds chosen by leave-one-dataset-out on the training data.
"""
import sqlite3
from collections import Counter

import numpy as np

MAX_IMAGE_ID = 2147483647
M_MIN, D_MAX, MIN_INLIERS = 80, 4.5, 15


def pair_signals(db_path, labels):
    """labels: {image name: cluster name or 'outliers'} -> {(A, B): (m, d)} for every linked cluster pair."""
    cl_of = {n: c for n, c in labels.items() if c != 'outliers'}
    size = Counter(cl_of.values())
    con = sqlite3.connect(db_path)
    names = dict(con.execute('SELECT image_id, name FROM images'))
    rows = con.execute('SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0').fetchall()
    con.close()
    stats = {}
    for pid, n in rows:
        a, b = cl_of.get(names[pid // MAX_IMAGE_ID]), cl_of.get(names[pid % MAX_IMAGE_ID])
        if a is None or b is None or a == b:
            continue
        s = stats.setdefault(tuple(sorted((a, b))), [0, 0])   # [max inliers, strong pairs]
        s[0] = max(s[0], n)
        s[1] += n >= MIN_INLIERS
    return {(a, b): (m, strong / np.sqrt(size[a] * size[b])) for (a, b), (m, strong) in stats.items()}


def merge_labels(db_path, labels):
    """Return (new labels, list of merged groups). A merged cluster is named 'clusterA+clusterB'."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for (a, b), (m, d) in pair_signals(db_path, labels).items():
        if m >= M_MIN and d < D_MAX:
            parent[find(a)] = find(b)
    groups = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    rename = {c: '+'.join(sorted(g)) for g in groups.values() if len(g) > 1 for c in g}
    return {n: rename.get(c, c) for n, c in labels.items()}, sorted(set(rename.values()))
