"""C1: explicit view-graph scene clustering (Team 7, EC500 FA26).

Reads the COLMAP database that B0 writes after geometric verification (colmap.db),
builds a weighted view graph (node = image, edge = verified pair) and partitions it
into scenes + outliers BEFORE SfM.

Usage:
    python c1/c1_cluster.py --cache cache/run1/cache --data data
    python c1/c1_cluster.py --cache ... --data ... --resolution 0.5 --min-inliers 30

For every dataset folder <cache>/<dataset>/colmap.db it writes <cache>/<dataset>/c1_labels.csv
and prints a clustering-only comparison of B0 vs connected components vs C1 against
the ground truth (see `clustering_scores` for what the numbers mean).
"""
import argparse, os, sqlite3, sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

MAX_IMAGE_ID = 2**31 - 1
# COLMAP TwoViewGeometry::ConfigurationType. 0 UNDEFINED, 1 DEGENERATE and 7 WATERMARK are not real views.
VALID_CONFIGS = {2, 3, 4, 5, 6, 8}
OUTLIER = -1


# --------------------------------------------------------------------------------------
# 1. View graph from colmap.db
# --------------------------------------------------------------------------------------
def pair_id_to_image_ids(pair_id):
    id2 = pair_id % MAX_IMAGE_ID
    return (pair_id - id2) // MAX_IMAGE_ID, id2


def grid_coverage(xy, width, height, cells=4):
    """Fraction of a cells x cells grid that contains at least one point (spatial spread)."""
    if len(xy) == 0:
        return 0.0
    gx = np.clip((xy[:, 0] / width * cells).astype(int), 0, cells - 1)
    gy = np.clip((xy[:, 1] / height * cells).astype(int), 0, cells - 1)
    return len(set(zip(gx.tolist(), gy.tolist()))) / cells**2


def load_view_graph(db_path):
    """Return (names, edges). names: {image_id: filename}.
    edges: DataFrame with one row per verified pair: i, j, inliers, raw, ratio, coverage."""
    con = sqlite3.connect(db_path)
    names = dict(con.execute('SELECT image_id, name FROM images'))
    size = {iid: (w, h) for iid, w, h in con.execute(
        'SELECT i.image_id, c.width, c.height FROM images i JOIN cameras c ON i.camera_id = c.camera_id')}
    kpts = {}
    for iid, rows, cols, blob in con.execute('SELECT image_id, rows, cols, data FROM keypoints'):
        if rows:
            kpts[iid] = np.frombuffer(blob, np.float32).reshape(rows, cols)[:, :2]
    raw = dict(con.execute('SELECT pair_id, rows FROM matches'))

    out = []
    for pair_id, rows, blob, config in con.execute(
            'SELECT pair_id, rows, data, config FROM two_view_geometries WHERE rows > 0'):
        if config not in VALID_CONFIGS:
            continue
        i, j = pair_id_to_image_ids(pair_id)
        m = np.frombuffer(blob, np.uint32).reshape(rows, 2)
        cov = min(grid_coverage(kpts[i][m[:, 0]], *size[i]),
                  grid_coverage(kpts[j][m[:, 1]], *size[j]))
        n_raw = raw.get(pair_id, rows) or rows
        out.append((i, j, rows, n_raw, rows / n_raw, cov))
    con.close()
    edges = pd.DataFrame(out, columns=['i', 'j', 'inliers', 'raw', 'ratio', 'coverage'])
    return names, edges


def attach_dino(names, edges, npz_path):
    """Add column 'dino': cosine similarity of the DINOv2 CLS descriptors of i and j
    (code/c1/dino_desc.py). Appearance evidence that geometric verification lacks:
    look-alike structures in two scenes can still verify with many inliers."""
    z = np.load(npz_path)
    cls = dict(zip(z['names'], z['cls']))
    a = np.stack([cls[names[k]] for k in edges.i])
    b = np.stack([cls[names[k]] for k in edges.j])
    return edges.assign(dino=(a * b).sum(1))


def drop_doppelgangers(edges, csv_path, threshold):
    """Remove the edges that the Doppelgangers++ classifier (dpp_score_edges.py) scored below `threshold`.
    Edges that were not scored (strong edges) stay."""
    sc = pd.read_csv(csv_path)
    bad = set(zip(sc.i[sc.prob < threshold], sc.j[sc.prob < threshold]))
    keep = [(a, b) not in bad for a, b in zip(edges.i, edges.j)]
    return edges[keep].reset_index(drop=True)


def edge_weight(edges, mode='full', gamma=4.0):
    """'full' = log(1+inliers) * inlier ratio * spatial coverage (proposal C1); 'count' = inliers only;
    'dino_log' / 'dino_count' = log(1+inliers) / inliers, times max(dino, 0) ** gamma (needs attach_dino)."""
    if mode == 'count':
        return edges.inliers.astype(float)
    if mode == 'dino_log':
        return np.log1p(edges.inliers) * edges.dino.clip(lower=0) ** gamma
    if mode == 'dino_count':
        return edges.inliers * edges.dino.clip(lower=0) ** gamma
    return np.log1p(edges.inliers) * edges.ratio * edges.coverage


# --------------------------------------------------------------------------------------
# 2. Clustering
# --------------------------------------------------------------------------------------
def _relabel(groups, min_size):
    """groups: list of sets of image ids -> {image_id: cluster}, small groups -> OUTLIER."""
    labels = {}
    for k, g in enumerate(sorted((g for g in groups if len(g) >= min_size), key=len, reverse=True)):
        for v in g:
            labels[v] = k
    return labels


def cluster_components(ids, edges, min_size=3):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(ids)
    G.add_edges_from(zip(edges.i, edges.j))
    return _relabel(list(nx.connected_components(G)), min_size)


def cluster_leiden(ids, edges, w, resolution=1.0, min_size=3, merge_ratio=0.0, seed=0,
                   split_ratio=0.0, split_min_size=10):
    import igraph as ig
    import leidenalg as la
    ids = list(ids)
    idx = {v: k for k, v in enumerate(ids)}
    g = ig.Graph(n=len(ids), edges=[(idx[a], idx[b]) for a, b in zip(edges.i, edges.j)])
    g.es['weight'] = list(w)
    part = la.find_partition(g, la.RBConfigurationVertexPartition, weights='weight',
                             resolution_parameter=resolution, seed=seed)
    groups = [{ids[k] for k in comm} for comm in part if len(comm) > 0]
    # isolated images become singleton communities -> outliers through min_size
    if merge_ratio > 0:
        groups = merge_communities(groups, edges, w, merge_ratio)
    if split_ratio > 0:
        groups = split_communities(groups, edges, split_ratio, split_min_size)
    return _relabel(groups, min_size)


def split_communities(groups, edges, ratio, min_part):
    """Undo under-splitting of look-alike scenes (e.g. fbk_vineyard). Keep only the edges
    whose inliers reach `ratio` x the best edge of the weaker endpoint. A community whose
    kept edges fall apart into two or more parts of at least `min_part` images is split into
    those parts; smaller pieces join the part they share the most inliers with.
    Neighbouring video frames share 800+ inliers, look-alike frames of another scene < 350."""
    import networkx as nx
    best = pd.concat([edges[['i', 'inliers']].rename(columns={'i': 'v'}),
                      edges[['j', 'inliers']].rename(columns={'j': 'v'})]).groupby('v').inliers.max()
    strong = edges.inliers >= ratio * np.minimum(edges.i.map(best), edges.j.map(best))
    out = []
    for g in groups:
        inside = edges.i.isin(g) & edges.j.isin(g)
        G = nx.Graph()
        G.add_nodes_from(g)
        G.add_edges_from(zip(edges.i[inside & strong], edges.j[inside & strong]))
        comps = list(nx.connected_components(G))
        parts = [set(c) for c in comps if len(c) >= min_part]
        if len(parts) < 2:
            out.append(g)
            continue
        owner = {v: k for k, p in enumerate(parts) for v in p}
        sub = edges[inside]
        for c in (c for c in comps if len(c) < min_part):
            shared = Counter()
            for a, b, n in zip(sub.i, sub.j, sub.inliers):
                if a in c and b in owner:
                    shared[owner[b]] += n
                elif b in c and a in owner:
                    shared[owner[a]] += n
            if shared:
                parts[shared.most_common(1)[0][0]] |= c
            # a piece with no edge to any part is left out -> outliers
        out.extend(parts)
    return out


def merge_communities(groups, edges, w, ratio):
    """Undo over-splitting: merge A and B while the weight between them is at least
    `ratio` x the internal weight of the smaller one. One true scene split in two keeps
    many strong cross edges; two different scenes share only a few false ones."""
    groups = [set(g) for g in groups]
    while True:
        comm = {v: k for k, g in enumerate(groups) for v in g}
        internal, between = Counter(), Counter()
        for a, b, wt in zip(edges.i, edges.j, w):
            ca, cb = comm.get(a), comm.get(b)
            if ca is None or cb is None:
                continue
            if ca == cb:
                internal[ca] += wt
            else:
                between[tuple(sorted((ca, cb)))] += wt
        best, best_score = None, ratio
        for (ca, cb), wt in between.items():
            small = ca if len(groups[ca]) <= len(groups[cb]) else cb
            score = wt / max(internal[small], 1e-9)
            if score >= best_score:
                best, best_score = (ca, cb), score
        if best is None:
            return groups
        ca, cb = best
        groups[ca] |= groups[cb]
        groups.pop(cb)


# --------------------------------------------------------------------------------------
# 3. Clustering-only evaluation (no poses needed)
# --------------------------------------------------------------------------------------
def clustering_scores(pred, gt):
    """pred, gt: {filename: label}; label 'outliers' / OUTLIER = not in any cluster.
    Mirrors the official aggregation, with the cluster for each scene picked by overlap
    instead of mAA:
        P = sum_s |C_s & S| / sum_s |C_s|   (official clustering score)
        R = sum_s |C_s & S| / sum_s |S|     (upper bound of mAA: assumes every clustered image is posed right)
        F = harmonic mean (upper bound of the official score)"""
    clusters = defaultdict(set)
    for f, c in pred.items():
        if c not in (OUTLIER, 'outliers'):
            clusters[c].add(f)
    scenes = defaultdict(set)
    for f, s in gt.items():
        if s != 'outliers':
            scenes[s].add(f)
    inter = csize = ssize = 0
    for s, S in scenes.items():
        best = max(clusters.values(), key=lambda C: (len(C & S), -len(C)), default=set())
        inter += len(best & S)
        csize += len(best)
        ssize += len(S)
    P = inter / csize if csize else 0.0
    R = inter / ssize if ssize else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {'P': P, 'R': R, 'F': F, 'n_clusters': len(clusters)}


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True, help='folder with <dataset>/colmap.db')
    ap.add_argument('--data', required=True, help='competition data folder (train_labels.csv)')
    ap.add_argument('--b0-csv', default=None, help='B0 submission on train (default: <cache>/submission_train.csv)')
    ap.add_argument('--resolution', type=float, default=1.0)
    ap.add_argument('--min-inliers', type=int, default=15)
    ap.add_argument('--min-size', type=int, default=3)
    ap.add_argument('--merge-ratio', type=float, default=0.0)
    ap.add_argument('--split-ratio', type=float, default=0.0,
                    help='split communities on edges >= ratio x the weaker endpoint best edge (0 = off)')
    ap.add_argument('--split-min-size', type=int, default=10, help='smallest part that split-ratio keeps apart')
    ap.add_argument('--weight', choices=['full', 'count', 'dino_log', 'dino_count'], default='full')
    ap.add_argument('--gamma', type=float, default=4.0, help='DINOv2 similarity exponent for dino_* weights')
    ap.add_argument('--dpp', default=None, help='folder with <dataset>.csv from dpp_score_edges.py')
    ap.add_argument('--dpp-threshold', type=float, default=0.5, help='drop scored edges with prob below this')
    ap.add_argument('--dino', default=None, help='folder with <dataset>.npz from dino_desc.py (dino_* weights)')
    args = ap.parse_args()

    gt_all = pd.read_csv(os.path.join(args.data, 'train_labels.csv'))
    b0_csv = args.b0_csv or os.path.join(args.cache, 'submission_train.csv')
    b0_all = pd.read_csv(b0_csv) if os.path.isfile(b0_csv) else None

    rows = []
    for ds in sorted(os.listdir(args.cache)):
        db = os.path.join(args.cache, ds, 'colmap.db')
        if not os.path.isfile(db):
            continue
        names, edges = load_view_graph(db)
        edges = edges[edges.inliers >= args.min_inliers].reset_index(drop=True)
        if args.dpp:
            edges = drop_doppelgangers(edges, os.path.join(args.dpp, f'{ds}.csv'), args.dpp_threshold)
        if args.weight.startswith('dino'):
            edges = attach_dino(names, edges, os.path.join(args.dino, f'{ds}.npz'))
        w = edge_weight(edges, args.weight, args.gamma)
        ids = list(names)

        methods = {
            'components': cluster_components(ids, edges, args.min_size),
            'C1 leiden': cluster_leiden(ids, edges, w, args.resolution, args.min_size, args.merge_ratio,
                                       split_ratio=args.split_ratio, split_min_size=args.split_min_size),
        }
        gt = dict(zip(*gt_all[gt_all.dataset == ds][['image', 'scene']].values.T))
        results = {}
        if b0_all is not None:
            b0 = b0_all[b0_all.dataset == ds]
            results['B0 (COLMAP)'] = clustering_scores(dict(zip(b0.image, b0.scene)), gt)
        for m, lab in methods.items():
            results[m] = clustering_scores({names[i]: lab.get(i, OUTLIER) for i in ids}, gt)

        c1 = methods['C1 leiden']
        pd.DataFrame({'image': [names[i] for i in ids],
                      'cluster': [f'cluster{c1[i]}' if i in c1 else 'outliers' for i in ids]}
                     ).to_csv(os.path.join(args.cache, ds, 'c1_labels.csv'), index=False)

        n_scenes = gt_all[(gt_all.dataset == ds) & (gt_all.scene != 'outliers')].scene.nunique()
        for m, r in results.items():
            rows.append({'dataset': ds, 'scenes': n_scenes, 'method': m, **r})
        print(f'{ds}: {len(ids)} images, {len(edges)} edges', file=sys.stderr)

    if not rows:
        sys.exit(f'no <dataset>/colmap.db found under {args.cache}')
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 120)
    print(df.round(3).to_string(index=False))
    print('\nmean over datasets:')
    print(df.groupby('method')[['P', 'R', 'F']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
