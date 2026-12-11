# Scene clustering with a view graph

EC500 final project, Team 7. The code groups the images of each dataset into scenes and outliers, then estimates camera poses for each scene. It follows the Kaggle Image Matching Challenge 2025 task.

## How it works

0. Orientation: each image is matched at 4 orientations against its 3 most similar neighbours. An image that matches clearly better when turned by 90, 180 or 270 degrees is turned upright before matching, and its keypoints are mapped back to the original frame.
1. Matching: a DINOv2 shortlist picks image pairs. ALIKED finds up to 8,192 keypoints and LightGlue matches them. COLMAP verifies the matches geometrically.
2. Clustering: the verified pairs form a view graph. Leiden community detection splits the graph into scenes, a split step separates scenes that share a few weak links, and small groups become outliers.
   - Fragment merge: two clusters are joined when their strongest linking image pair has at least 80 inliers and the pairs linking them are sparse (fewer than 4.5 per sqrt(|A||B|)). This rejoins pieces of one scene without joining look-alike scenes. No labels are used.
3. SfM: COLMAP incremental mapping runs inside each cluster, with a 2 px reprojection filter. The largest model of a cluster gives the poses; images it does not register become outliers.
4. Score: the official metric of the challenge gives the mean of the mAA and the clustering score.

## Models

No model is trained. DINOv2 (base), ALIKED (n16) and LightGlue (ALIKED) are used with their published pretrained weights, which are downloaded on the first run. The few settings of the pipeline (Leiden resolution, split ratio, merge thresholds) were chosen on the 13 training datasets with leave-one-dataset-out validation and are fixed in `scenecluster/run.py` and `scenecluster/merge.py`.

On the 13 training datasets the final score is 63.52 (mean of COLMAP seeds 0, 1 and 2).

## Install

Tested with Python 3.12 on Linux with an NVIDIA GPU. The code also runs on a CPU, but matching is slow.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The first run downloads the DINOv2, ALIKED and LightGlue weights.

## Run

The example folder has the 76 images of the `imc2023_theather_imc2024_church` dataset (two scenes, a church and a puppet theater), resized to 1024 px, with their labels.

```bash
.venv/bin/python -m scenecluster.run --data examples --out out --seeds 0
```

The command prints the clustering scores, the score of each dataset, and the final score. The folder `out/` keeps the COLMAP databases, the labels, the submission file and `summary.json`.

@@EXPECTED@@

To run the competition data, point `--data` at a folder with `train/<dataset>/<images>`, `train_labels.csv` and `train_thresholds.csv`. Use `--seeds 0 1 2` for the 3-seed mean, and `--no-merge` to skip the fragment merge.

## Layout

| Path | Content |
|---|---|
| `scenecluster/orient.py` | finds rotated images |
| `scenecluster/rotation.py` | maps keypoints of a turned image back |
| `scenecluster/matching.py` | pairs, features, matches, COLMAP database |
| `scenecluster/cluster.py` | view graph and Leiden clustering |
| `scenecluster/merge.py` | fragment merge |
| `scenecluster/sfm.py` | per-cluster mapping and scoring |
| `scenecluster/run.py` | command line, final settings |
| `third_party/imc25_utils/` | database helpers and metric of the challenge (Apache 2.0) |
| `examples/` | example images, labels, thresholds |

## Licenses

The example images come from the `imc2023_theather_imc2024_church` dataset of the challenge. Its license is in `examples/train/imc2023_theather_imc2024_church/LICENSE.txt`. The code in `third_party/` keeps its own Apache 2.0 header.
