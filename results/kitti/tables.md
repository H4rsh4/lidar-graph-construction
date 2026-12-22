# KITTI object classification: graph construction under real sparsity

Test set: KITTI val split, 17474 Car / Pedestrian / Cyclist objects with at least one LiDAR return. Balanced accuracy = mean per-class recall (chance 33.3%). Mean ± std over seeds.

## Overall

| Graph | Seeds | Balanced acc. | Accuracy | Degenerate graphs |
|---|---|---|---|---|
| k-NN | 3 | 93.4 ± 0.3 | 97.7 | 0.3% |
| Radius | 3 | 88.8 ± 0.5 | 90.0 | 7.8% |
| Delaunay | 3 | 92.9 ± 0.5 | 97.6 | 1.3% |

## By points per object

| Points per object | Objects | k-NN | Radius | Delaunay |
|---|---|---|---|---|
| 1–3† | 219 | 57.5 ± 5.3 | 1.1 ± 0.7 | 66.7 ± 57.7 |
| 4–9 | 794 | 63.2 ± 1.4 | 41.9 ± 1.6 | 63.7 ± 2.2 |
| 10–19 | 1417 | 78.9 ± 1.7 | 55.7 ± 0.7 | 78.0 ± 2.1 |
| 20–49 | 2939 | 91.9 ± 0.4 | 80.5 ± 0.9 | 91.7 ± 0.4 |
| 50–99 | 2810 | 98.2 ± 0.1 | 94.7 ± 0.5 | 97.6 ± 0.2 |
| 100–199 | 2534 | 99.6 ± 0.4 | 99.0 ± 0.2 | 99.4 ± 0.4 |
| 200–499 | 3037 | 99.8 ± 0.2 | 99.8 ± 0.1 | 99.7 ± 0.3 |
| 500+ | 3724 | 99.8 ± 0.3 | 99.8 ± 0.4 | 99.5 ± 0.5 |

## By range

| Range | Objects | k-NN | Radius | Delaunay |
|---|---|---|---|---|
| 0–10 m | 2482 | 99.2 ± 0.2 | 99.2 ± 0.2 | 98.8 ± 0.4 |
| 10–20 m | 4830 | 98.0 ± 0.3 | 96.7 ± 0.2 | 97.9 ± 0.8 |
| 20–30 m | 3988 | 96.1 ± 0.1 | 91.1 ± 0.3 | 95.9 ± 0.2 |
| 30–40 m | 2727 | 92.5 ± 1.0 | 77.9 ± 1.7 | 91.5 ± 0.2 |
| 40–50 m | 1930 | 85.8 ± 1.5 | 59.8 ± 0.2 | 86.3 ± 2.6 |
| 50+ m | 1517 | 70.6 ± 1.4 | 43.8 ± 1.4 | 69.6 ± 3.1 |

## By kitti occlusion label

| KITTI occlusion label | Objects | k-NN | Radius | Delaunay |
|---|---|---|---|---|
| fully visible | 8604 | 94.7 ± 0.5 | 90.9 ± 0.9 | 94.5 ± 0.9 |
| partly occluded | 4611 | 97.1 ± 0.0 | 90.4 ± 0.5 | 96.5 ± 0.7 |
| largely occluded | 3495 | 83.4 ± 1.1 | 78.1 ± 0.7 | 82.2 ± 1.4 |
| unknown | 764 | 92.5 ± 0.5 | 92.5 ± 0.8 | 91.7 ± 0.9 |

## By kitti difficulty

| KITTI difficulty | Objects | k-NN | Radius | Delaunay |
|---|---|---|---|---|
| below hard | 3773 | 85.1 ± 0.9 | 76.6 ± 0.3 | 84.8 ± 0.9 |
| easy | 4322 | 99.5 ± 0.2 | 96.7 ± 0.6 | 99.4 ± 0.1 |
| hard | 3554 | 85.6 ± 1.0 | 81.6 ± 0.7 | 84.6 ± 1.4 |
| moderate | 5825 | 95.5 ± 0.3 | 88.5 ± 1.2 | 95.2 ± 0.7 |

† Fewer than 20 objects of some class: balanced accuracy averages only the classes that reach that count (for 1–3 points, Car alone).

## Is occlusion just fewer points?

Balanced accuracy per occlusion level, raw and re-weighted to the test set's mix of points per object (strata 1–19, 20–99, 100+ points). A flat 'matched' column means the raw drop is explained by sparsity alone.

| Occlusion | Objects | Median points | k-NN raw | k-NN matched | Radius raw | Radius matched | Delaunay raw | Delaunay matched |
|---|---|---|---|---|---|---|---|---|
| fully visible | 8604 | 168 | 94.7 ± 0.5 | 95.6 ± 0.4 | 90.9 ± 0.9 | 89.3 ± 0.4 | 94.5 ± 0.9 | 95.5 ± 0.7 |
| partly occluded | 4611 | 103 | 97.1 ± 0.0 | 97.8 ± 0.0 | 90.4 ± 0.5 | 88.3 ± 0.4 | 96.5 ± 0.7 | 97.6 ± 0.5 |
| largely occluded | 3495 | 64 | 83.4 ± 1.1 | 91.8 ± 1.3 | 78.1 ± 0.7 | 81.4 ± 1.1 | 82.2 ± 1.4 | 91.7 ± 1.3 |

## Objects with no graph

Without self-loops, an object whose graph has no edges gives the same output whatever its points, so each trained model sends all of them to one class. Which class is arbitrary per seed. Accuracy on objects that do have a graph isolates the graph's quality from that lottery.

| Graph | Objects with no graph | Predicted class for them, per seed | Balanced acc. on objects with a graph |
|---|---|---|---|
| k-NN | 53 (0.3%) | Cyclist 100%, Cyclist 100%, Cyclist 100% | 93.5 ± 0.3 |
| Radius | 1370 (7.8%) | Cyclist 100%, Cyclist 100%, Cyclist 100% | 92.5 ± 0.7 |
| Delaunay | 221 (1.3%) | Car 100%, Cyclist 100%, Car 100% | 93.2 ± 0.4 |

## Recall per class

| Graph | Car (all) | Pedestrian (all) | Cyclist (all) | Car (<20 points) | Pedestrian (<20 points) | Cyclist (<20 points) |
|---|---|---|---|---|---|---|
| k-NN | 98.6 ± 0.3 | 96.8 ± 0.5 | 84.7 ± 1.1 | 91.8 ± 1.9 | 75.9 ± 3.6 | 47.4 ± 4.1 |
| Radius | 90.4 ± 0.6 | 88.5 ± 1.2 | 87.6 ± 2.9 | 42.1 ± 2.5 | 18.6 ± 3.5 | 86.8 ± 2.0 |
| Delaunay | 98.6 ± 1.4 | 96.8 ± 0.6 | 83.4 ± 1.1 | 92.2 ± 7.6 | 78.7 ± 5.7 | 43.6 ± 7.3 |

## Ablation: add a self-loop to every point

Without self-loops a point with no neighbours contributes nothing, so an object whose graph has no edges gets a constant prediction. With them, such an object falls back to a per-point MLP + max-pool (PointNet). Balanced accuracy; seeds per cell in the header.

| Points | k-NN (3) | k-NN + self-loops (1) | Radius (3) | Radius + self-loops (1) | Delaunay (3) | Delaunay + self-loops (1) |
|---|---|---|---|---|---|---|
| 1–3 | 57.5 ± 5.3 | 59.0 | 1.1 ± 0.7 | 60.4 | 66.7 ± 57.7 | 50.9 |
| 4–9 | 63.2 ± 1.4 | 61.0 | 41.9 ± 1.6 | 61.2 | 63.7 ± 2.2 | 62.4 |
| 10–19 | 78.9 ± 1.7 | 72.8 | 55.7 ± 0.7 | 78.8 | 78.0 ± 2.1 | 69.9 |
| 20–49 | 91.9 ± 0.4 | 87.4 | 80.5 ± 0.9 | 91.1 | 91.7 ± 0.4 | 87.1 |
| 50–99 | 98.2 ± 0.1 | 97.0 | 94.7 ± 0.5 | 98.0 | 97.6 ± 0.2 | 96.4 |
| 100–199 | 99.6 ± 0.4 | 99.8 | 99.0 ± 0.2 | 99.8 | 99.4 ± 0.4 | 98.8 |
| 200–499 | 99.8 ± 0.2 | 99.9 | 99.8 ± 0.1 | 100.0 | 99.7 ± 0.3 | 99.0 |
| 500+ | 99.8 ± 0.3 | 99.5 | 99.8 ± 0.4 | 100.0 | 99.5 ± 0.5 | 99.0 |
| **all** | 93.4 ± 0.3 | 90.6 | 88.8 ± 0.5 | 93.3 | 92.9 ± 0.5 | 89.8 |

## Graph structure by points per object (test split)

Degenerate = no edges at all (Delaunay: fewer than 4 points or all on one plane). Components and cross-ring share are medians over objects with at least one edge.

| Points | k-NN degenerate | Radius degenerate | Delaunay degenerate | k-NN components | Radius components | Delaunay components | k-NN cross-ring edges | Radius cross-ring edges | Delaunay cross-ring edges |
|---|---|---|---|---|---|---|---|---|---|
| 1–3 | 24% | 98% | 100% | 1 | 2 | – | 0% | 0% | – |
| 4–9 | 0% | 73% | 0% | 1 | 5 | 1 | 57% | 0% | 54% |
| 10–19 | 0% | 35% | 0% | 1 | 10 | 1 | 68% | 0% | 64% |
| 20–49 | 0% | 3% | 0% | 1 | 12 | 1 | 75% | 3% | 70% |
| 50–99 | 0% | 0% | 0% | 1 | 12 | 1 | 75% | 39% | 72% |
| 100–199 | 0% | 0% | 0% | 1 | 9 | 1 | 73% | 55% | 73% |
| 200–499 | 0% | 0% | 0% | 1 | 7 | 1 | 72% | 68% | 75% |
| 500+ | 0% | 0% | 0% | 1 | 5 | 1 | 78% | 80% | 79% |
