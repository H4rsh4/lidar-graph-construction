import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, global_max_pool

class StaticEdgeConv(MessagePassing):
    """
    A simple EdgeConv layer that uses a PRE-COMPUTED edge_index.
    We don't use PyG's DynamicEdgeConv because we are testing different STATIC
    graph constructions.
    """
    def __init__(self, in_channels, out_channels):
        super(StaticEdgeConv, self).__init__(aggr='max') # max aggregation
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )

    def forward(self, x, edge_index):
        # x: [N, in_channels], edge_index: [2, E]
        if edge_index.size(1) == 0:
            # No edges anywhere in the batch: max-aggregation gives zeros, as it does for
            # any node without neighbours. Skip the MLP so BatchNorm never sees 0 rows.
            return x.new_zeros(x.size(0), self.mlp[0].out_features)
        return self.propagate(edge_index, x=x)

    def message(self, x_i, x_j):
        # x_i is target node features, x_j is source node features
        # EdgeConv uses (x_j - x_i, x_i)
        edge_features = torch.cat([x_j - x_i, x_i], dim=1)
        return self.mlp(edge_features)


class DGCNNBackbone(nn.Module):
    """
    Standard DGCNN architecture but expects edge_index to be provided
    rather than computing it dynamically on the fly.
    """
    def __init__(self, num_classes=40, in_channels=3):
        super(DGCNNBackbone, self).__init__()
        
        self.conv1 = StaticEdgeConv(in_channels, 64)
        self.conv2 = StaticEdgeConv(64, 64)
        self.conv3 = StaticEdgeConv(64, 128)
        self.conv4 = StaticEdgeConv(128, 256)
        
        # DGCNN concats all intermediate features before global pooling
        self.lin1 = nn.Sequential(
            nn.Linear(64 + 64 + 128 + 256, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )
        
        # Classification head
        self.mlp = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, data):
        """
        Receives a PyG Batch/Data object.
        MUST contain:
         - data.pos (or data.x) defaults to pos for 3D coordinates
         - data.edge_index (pre-computed by the graph pipeline)
         - data.batch
        """
        # x = data.x if data.x is not None else data.pos
        x = data.pos
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # Message passing layers
        x1 = self.conv1(x, edge_index)
        x2 = self.conv2(x1, edge_index)
        x3 = self.conv3(x2, edge_index)
        x4 = self.conv4(x3, edge_index)
        
        # Concatenate multi-scale features
        x_concat = torch.cat((x1, x2, x3, x4), dim=-1)
        
        x_feat = self.lin1(x_concat)
        
        # Global pooling across points in each graph
        x_pool = global_max_pool(x_feat, batch)
        
        # Final classifier
        out = self.mlp(x_pool)
        
        return out
