# Explored methods

Experiment scripts behind the analysis in the report. They are not needed to run the pipeline
(see `github-page/` for that). They read the full training data and saved runs such as
`results/e2e_final/seed<k>/`, so they do not run on the example images alone.

## Fragment merge (adopted: 60.89 -> 63.52 over 3 seeds)

| Script | What it did |
|---|---|
| `fragment_merge/merge_probe.py` | Oracle study: fragments grouped by the ground truth, then relabel only, VGGT alignment, or ground-truth alignment (the upper bound, +5.90) |
| `fragment_merge/merge_colmap_prep.py` | Builds merged clusters for a COLMAP re-map: by the ground truth (oracle, +2.14) or by the label-free rule (`--signals`) |
| `fragment_merge/merge_signals.py` | The rule's two signals for every cluster pair: strongest link m and link density d (labels only mark same-scene pairs for evaluation) |
| `fragment_merge/merge_lodo.py` | Leave-one-dataset-out choice of the thresholds (80, 4.5): chosen in 11 of 13 folds |
| `fragment_merge/merge_compare.py` | 13-dataset means per seed, before and after the merge |
| `fragment_merge/export_pairs.py` | Pair data for the merge-rule scatter plot (Figure 1, right) |

The adopted rule itself is `github-page/scenecluster/merge.py`.

## VGGT (rejected)

| Script | What it did |
|---|---|
| `vggt/vggt_sanity.py` | VGGT-1B depth confidence on an image folder, bf16 vs fp32 |
| `vggt/vggt_probe.py` | VGGT on one cluster: runtime, memory, per-image confidence and relative rotation error. Accurate where COLMAP succeeds (ETs median 1.0 deg), fails where COLMAP fails (stairs 44.0 deg), and its confidence does not flag outliers consistently |

## Clustering settings (clustering F only, no SfM)

| Script | What it did | Output |
|---|---|---|
| `clustering/split_lodo.py` | Split-ratio sweep with leave-one-dataset-out: ratios 0.25 to 0.35 tie on all 13 datasets | `results/c1_split_lodo/` |
| `clustering/weight_ablation.py` | Edge weights with Leiden (count, log, log x ratio, log x coverage, full) at resolution 1.0 and 0.1 | `results/c1_weight_ablation/` |

## Score analysis

| Script | What it did |
|---|---|
| `decompose.py` | Splits each dataset's final score into mAA and clustering score, and counts fragmented scene images |

## Elsewhere in this folder

- Dense RoMa matching (C2b, rejected): `code/c2/c2_dense.py`
- Orientation fix (C2a, adopted): `code/c2/c2_rotation.py`
- Doppelgangers++ pair classifier (rejected): `code/c1/dpp_score_edges.py`
- Grid search and LODO for weight, resolution and min inliers: `code/c1/c1_tune.py`
- Global SfM (GLOMAP, rejected) and best-of-N mapping (rejected): `--mapper global`, `--best-of` in `github-page/scenecluster/sfm.py`
