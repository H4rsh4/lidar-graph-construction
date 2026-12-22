# Graph construction for point-cloud GNNs on real LiDAR

[![tests](https://github.com/H4rsh4/lidar-graph-construction/actions/workflows/tests.yml/badge.svg)](https://github.com/H4rsh4/lidar-graph-construction/actions/workflows/tests.yml)

A point-cloud GNN first has to decide which points are neighbours. This project holds a DGCNN-style
backbone fixed and swaps only that decision (**k-NN**, **radius ball** or **3D Delaunay**), then
tests it where it gets hard: **34,856 cars, pedestrians and cyclists cut from real KITTI LiDAR
scans**, from close objects with 14,000 returns down to distant ones with a single point.

![A KITTI drive the models never saw: camera, LiDAR and one cyclist drawn with each graph](results/demo/drive_0093_cyclist.gif)

**[Open the interactive viewer](https://h4rsh4.github.io/lidar-graph-construction/)** to play the drive, click any object and rotate its three
graphs, or **[watch the 43-second video](https://h4rsh4.github.io/lidar-graph-construction/video/drive_0093.mp4)**.

On 17,474 held-out KITTI objects, **k-NN and Delaunay graphs tie** (93.4% and 92.9% balanced
accuracy over three seeds) and **the radius graph trails at 88.8%**. Its loss is concentrated in
sparse, distant objects, and most of it comes not from the radius itself but from a detail of
message passing: a point with no neighbour contributes nothing.

## Findings

1. **Radius graphs break on real LiDAR.** One ε, calibrated on dense objects, cannot fit objects
   whose point counts span four orders of magnitude. It leaves 7.8% of test objects with no edge at
   all (73% of objects with 4–9 points, 35% of those with 10–19). Below 50 points, the objects
   that do get edges split into a median of 10–12 disconnected pieces, and almost no edge (0–3%)
   crosses from one LiDAR scan line to the next, because ε is shorter than the gap between lines
   (figure 2). At 40–50 m the radius graph scores 59.8% against k-NN's 85.8%.
2. **Most of that loss is the missing self-loop, not the radius.** An object with no edges gives
   the network a constant input, so all 1,370 of them get the same answer: every seed sent them
   all to *cyclist*, and an earlier run sent them all to *pedestrian*. On the objects that do have
   a graph, radius scores 92.5% against k-NN's 93.5%. Giving every point a self-loop lifts radius
   from 88.8% to 93.3%, level with k-NN. The same change costs k-NN (93.4% → 90.6%) and Delaunay
   (92.9% → 89.8%), mostly on objects with 10–49 points. A self-loop helps only where the graph
   leaves points alone. (The ablation is one seed per graph, but each change is 6–9 times the
   seed-to-seed spread.)
3. **Delaunay fails where it must, and almost nowhere else.** A 3D triangulation needs four
   points that are not all on one plane. All 219 test objects with 1–3 points have no Delaunay
   graph. Being flat almost never mattered: only 2 of the 17,255 objects with four or more points
   (5 and 6 points each) failed that way, because real returns are never exactly coplanar. In all,
   1.3% of objects get no graph. Everywhere else Delaunay stays within about a point of k-NN, and
   it is cheaper: EdgeConv passes **32% fewer messages** (13.6 against 19.9 per point), and a
   training pass on the same objects takes 34% less time ([measured](results/kitti/graph_cost.md)).
4. **About two thirds of KITTI's occlusion penalty is just fewer points.** Largely occluded
   objects score 11.3 points below fully visible ones with k-NN. Re-weighted to the same mix of
   points per object, the gap is 3.8 points; the rest is the partial view itself.
5. **Point count dominates everything else.** With 100 or more points every graph scores at
   least 99%. Below 20 points, cyclist recall falls under 50% for k-NN and Delaunay.

## On a real drive

The demo plays KITTI raw drive `2011_09_26_drive_0093` (433 frames at 10 Hz). That drive belongs to
KITTI's validation split, so none of its scans was used in training. Every Car, Pedestrian and
Cyclist in KITTI's ground-truth tracks is cut out of each scan and classified by the three seed-0
models, k-NN, radius and Delaunay, exactly as in the benchmark. Above each box, one marker per
graph shows the verdict: filled if correct, a ring if wrong, a cross if that graph has no edges and
the model can only give its fixed answer for an empty graph.

The clip above follows a cyclist riding toward the car from 76 m. k-NN and Delaunay connect its
7–23 points and flicker between *cyclist* and *pedestrian*, mostly *pedestrian* between 56 and 40 m,
then hold *cyclist* from about 39 m. The radius graph has no edges for most of the approach, and
its model answers *cyclist* for every empty graph, so it looks right for the wrong reason: the same
model calls sparse cars cyclists too, and in the few frames where its graph does connect some of
the cyclist's points it says *pedestrian*.

| On drive 0093 (2,792 object-frames) | k-NN | Radius | Delaunay |
|---|---|---|---|
| Accuracy | 97.4% | 93.3% | 97.5% |
| Balanced accuracy | 88.0% | 77.1% | 86.8% |
| Object-frames with no graph | 0.0% | 4.3% | 0.1% |

Per-object predictions: [results/demo/drive_0093_objects.csv](results/demo/drive_0093_objects.csv).

## Figures

![Balanced accuracy against LiDAR points per object](results/kitti/accuracy_vs_points.png)

![One distant car, three graphs, rotating](results/kitti/distant_car_graphs.gif)

![One distant car drawn with each graph](results/kitti/distant_car_graphs.png)

Full tables (by points, range, KITTI occlusion and difficulty, per-class recall, objects
with no graph, the self-loop ablation and graph structure):
[results/kitti/tables.md](results/kitti/tables.md). Edges, messages and training time per graph:
[results/kitti/graph_cost.md](results/kitti/graph_cost.md).

**Balanced accuracy (%) by LiDAR points on the object**, mean ± std over 3 seeds:

| Points | Objects | k-NN | Radius | Delaunay | Radius: objects with no graph |
|---|---|---|---|---|---|
| 1–3 | 219 | 57.5 ± 5.3 † | no graph | no graph | 98% |
| 4–9 | 794 | 63.2 ± 1.4 | 41.9 ± 1.6 | 63.7 ± 2.2 | 73% |
| 10–19 | 1,417 | 78.9 ± 1.7 | 55.7 ± 0.7 | 78.0 ± 2.1 | 35% |
| 20–49 | 2,939 | 91.9 ± 0.4 | 80.5 ± 0.9 | 91.7 ± 0.4 | 3% |
| 50–99 | 2,810 | 98.2 ± 0.1 | 94.7 ± 0.5 | 97.6 ± 0.2 | 0% |
| 100+ | 9,295 | ≥ 99.6 | ≥ 99.0 | ≥ 99.4 | 0% |
| **all** | 17,474 | **93.4 ± 0.3** | 88.8 ± 0.5 | 92.9 ± 0.5 | 7.8% |

† Car only: that bin holds 6 pedestrians and 1 cyclist.

**KITTI occlusion label**, raw and re-weighted to the test set's points-per-object mix (k-NN):

| Occlusion | Objects | Median points | Raw | Same points mix |
|---|---|---|---|---|
| fully visible | 8,604 | 168 | 94.7 ± 0.5 | 95.6 ± 0.4 |
| partly occluded | 4,611 | 103 | 97.1 ± 0.0 | 97.8 ± 0.0 |
| largely occluded | 3,495 | 64 | 83.4 ± 1.1 | 91.8 ± 1.3 |

**Self-loop ablation** (balanced accuracy, all objects):

| | k-NN | Radius | Delaunay |
|---|---|---|---|
| no self-loops (3 seeds) | 93.4 ± 0.3 | 88.8 ± 0.5 | 92.9 ± 0.5 |
| self-loop on every point (1 seed) | 90.6 | **93.3** | 89.8 |

## Synthetic corruption vs. real sparsity

The first stage of this project ran the same comparison on ModelNet40 with ModelNet40-C style
corruptions (random point dropout, Gaussian jitter, a half-space cut):

| Graph | Clean | 50% random dropout | Gaussian noise (mean over 5 levels) |
|---|---|---|---|
| k-NN | 89.2 | 83.3 | 82.5 |
| Radius | 87.6 | 74.8 | 77.3 |
| Delaunay | **90.2** | **86.3** | 79.0 |

Accuracy %, one seed each, checkpoint chosen on the test split, so treat these as indicative.
Figures: [results/modelnet40/figures/](results/modelnet40/figures/).

Random dropout made Delaunay look like the robust choice. On real LiDAR that advantage is gone.
Dropping half of a 1,024-point CAD sample still leaves 512 points spread evenly over the whole
shape. A distant real object has 1 to 20 points on two or three scan lines, which is exactly
where Delaunay's four-point minimum and the radius graph's single scale stop working. The radius
graph came last in both settings.

## Method

**Objects.** For every Car, Pedestrian and Cyclist label in KITTI's object benchmark
(`training/label_2`, all 7,481 frames), the points inside the 3D box are cut from the raw Velodyne
scan. Boxes are tested in the rectified camera frame exactly as the KITTI devkit defines them.
The cropping was checked against mmdet3d's `num_lidar_pts`: once that tool's camera field-of-view
filter is applied as well, counts agree to within a few percent. The remaining gap comes from
mmdet3d moving boxes into the LiDAR frame and ignoring the ~1° LiDAR-camera tilt. Each object
keeps KITTI's occlusion and truncation labels, its difficulty and its range.

**Splits.** KITTI's standard frame split: 3,712 training frames (10% of them held out to choose the
checkpoint) and 3,769 validation frames as the test set. No scan contributes to more than one
split, and training and test frames come from different driving sequences. Objects with no
LiDAR return (84 in the test split) are dropped; everything else is kept, down to a single point.

**Input.** Points in the box frame (origin at the box centre, x along the heading), at most 512 per
object (denser objects are subsampled, seeded per object), then scaled to the unit sphere. The
normalisation removes absolute size, which alone separates these classes, so the network has
to use shape.

**Graphs.**
- *k-NN*: k = 20; objects with fewer than 21 points use all their other points.
- *Radius*: one ε, calibrated once on dense training objects to give a mean degree of about 20
  (the same rule as the ModelNet stage), with at most 64 neighbours.
- *Delaunay*: the edges of the 3D Delaunay triangulation (scipy / qhull). It needs at least four
  points that are not all on one plane. Inputs that fail are counted and get no edges; no
  joggling hides the failure.

**Model and training.** Four static EdgeConv layers (64-64-128-256, max aggregation), a 1024-d
max-pooled embedding and an MLP head. That backbone, every hyperparameter and the training
schedule are identical across graphs: Adam (lr 1e-3, weight decay 1e-4), cosine schedule,
40 epochs, batch 64, class-weighted cross-entropy (cars outnumber cyclists 18 to 1), and
distance-preserving augmentation (mirrors and ±15° yaw, which leave every graph unchanged).
Three seeds per graph; all 12 runs trained on one NVIDIA L4 (PyTorch 2.9, bf16 autocast). A
first pass on a laptop RTX 4060 (PyTorch 2.6) agreed within 2 points for k-NN and Delaunay.

**Metric.** Balanced accuracy, the mean recall over the three classes, so chance is 33.3% and a
model that calls everything a car scores 33.3%, not 82%.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate        # or source .venv/bin/activate
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html  # optional, faster

# 1. cut objects out of the scans (KITTI object benchmark: velodyne, label_2, calib, ImageSets)
python scripts/extract_kitti_objects.py --kitti-root /path/to/kitti --out data/kitti_objects.npz

# 2. train every graph for three seeds, then the self-loop ablation
python scripts/run_kitti_study.py --seeds 0 1 2
python scripts/run_kitti_study.py --seeds 0 --tag _selfloop --set graph.self_loops=true

# 3. tables and figures -> results/kitti/
python scripts/analyze_kitti.py
python scripts/animate_distant_car.py
python scripts/benchmark_graph_cost.py   # edges, messages and time per training pass, per graph

python -m pytest tests/      # geometry, degenerate graphs, end-to-end pipeline
```

Extraction reads about 14 GB of scans (15 minutes from a network drive); each training run takes
15–30 minutes on an NVIDIA L4 or a laptop RTX 4060.

The drive demo (needs trained models in `outputs/kitti/`):

```bash
# KITTI raw drive 0093 with its tracks and calibration, from the KITTI raw-data page's download mirror
mkdir -p data/kitti_raw && cd data/kitti_raw
curl -O https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_drive_0093/2011_09_26_drive_0093_sync.zip
curl -O https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_drive_0093/2011_09_26_drive_0093_tracklets.zip
curl -O https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_calib.zip
# unzip all three so that 2011_09_26/2011_09_26_drive_0093_sync/tracklet_labels.xml exists
cd ../..
python scripts/classify_drive.py --drive 93          # every object, every frame, three models
python scripts/render_drive_video.py --drive 93      # -> results/demo/drive_0093.mp4
python scripts/export_drive_viewer.py --drive 93     # -> data/demo/site (static; any web server)
```

Pick any drive from KITTI's validation split; the object devkit's `mapping/train_mapping.txt` says
which drives those are.

The ModelNet40 stage: `python src/train.py --config configs/modelnet40.yaml --graph_type delaunay`,
then `python src/evaluate.py` with the same arguments, and `python scripts/plot_modelnet40.py`.

## Layout

```
configs/          kitti.yaml, modelnet40.yaml
scripts/          extract_kitti_objects.py, run_kitti_study.py, analyze_kitti.py,
                  animate_distant_car.py, benchmark_graph_cost.py, classify_drive.py,
                  render_drive_video.py,
                  export_drive_viewer.py, plot_modelnet40.py
src/data/         kitti.py (labels, calibration, box cropping), kitti_objects.py (splits,
                  preprocessing, cached graphs), kitti_raw.py (raw drives and their tracks),
                  modelnet40.py
src/graphs/       pointset.py (k-NN / radius / Delaunay for one object, with failure status),
                  batched transforms for ModelNet40, alpha_graph.py
src/models/       dgcnn.py (static EdgeConv backbone)
src/              train_kitti.py, drive_classify.py (classify a raw drive),
                  train.py / evaluate.py (ModelNet40)
viewer/           the interactive drive viewer (HTML, JS, three.js)
results/          kitti/, demo/ and modelnet40/: tables, summaries, figures
tests/            unit and end-to-end tests
```

## Limitations

- Objects are cut with ground-truth boxes, so this measures classification of correctly
  localised objects. A detector's crops would add box error on top.
- One backbone. Architectures that build their own neighbourhoods in feature space (dynamic
  graph DGCNN, point transformers) may respond differently.
- One sensor (Velodyne HDL-64E). Sparser 32- and 16-beam LiDARs push more objects into the
  regime where the graphs disagree.

## Data licence

KITTI data and the frames derived from it (the demo GIF, video and viewer) are © KITTI
(Geiger et al., Karlsruhe Institute of Technology and Toyota Technological Institute at Chicago),
licensed CC BY-NC-SA 3.0.
