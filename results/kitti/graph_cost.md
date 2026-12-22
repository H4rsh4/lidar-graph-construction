# What each graph costs to train on

Same 4,096 KITTI training objects for every graph, batch 64, bf16, one training step per batch (forward, backward, Adam), NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.6.0+cu124. Median of 3 passes after one warm-up.

EdgeConv computes one message per directed edge, so **messages per point** (all messages over all points of the 4,096 objects) is what sets the cost. Undirected edges per point is the mean over objects with more than 20 points, for reference: it understates radius, whose dense objects get up to 64 neighbours per point while sparse ones get almost none.

| Graph | Messages per point | Messages vs k-NN | Time per pass | Time vs k-NN | Undirected edges per point |
|---|---|---|---|---|---|
| k-NN | 19.9 | +0% | 6.9 s | +0% | 12.1 |
| Radius | 21.4 | +8% | 8.7 s | +25% | 6.4 |
| Delaunay | 13.6 | -32% | 4.5 s | -34% | 6.3 |

Radius is slower than its message count alone suggests; its very uneven degree is the likely reason (that part is not measured here).
