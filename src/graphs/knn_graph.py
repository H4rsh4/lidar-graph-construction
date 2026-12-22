import torch
from torch_geometric.data import Data

try:  # compiled k-NN kernel; optional (PyG >= 2.8 no longer routes knn_graph through it)
    from torch_cluster import knn_graph as _cluster_knn_graph
except ImportError:
    _cluster_knn_graph = None


def _knn_graph_torch(pos, k, batch=None):
    """Pure-PyTorch k-NN graph (no self loops), for installs without torch-cluster.

    Same convention as PyG: edge_index[1] is the centre point, edge_index[0] its neighbours.
    """
    if batch is None:
        batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
    edges = []
    for b in torch.unique(batch):
        idx = torch.nonzero(batch == b, as_tuple=True)[0]
        n = idx.numel()
        if n < 2:
            continue
        k_eff = min(k, n - 1)
        d = torch.cdist(pos[idx], pos[idx])
        d.fill_diagonal_(float("inf"))
        nbr = d.topk(k_eff, largest=False).indices
        edges.append(torch.stack([idx[nbr.reshape(-1)], idx.repeat_interleave(k_eff)]))
    if not edges:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
    return torch.cat(edges, dim=1)


class KNNGraphTransform:
    def __init__(self, k=20):
        self.k = k

    def __call__(self, data: Data) -> Data:
        """
        Construct the k-NN graph for a batch: torch-cluster when installed, else pure PyTorch.
        """
        assert hasattr(data, 'pos'), "Data object must have 'pos' attribute."

        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else None

        if _cluster_knn_graph is not None:
            data.edge_index = _cluster_knn_graph(data.pos, k=self.k, batch=batch, loop=False)
        else:
            data.edge_index = _knn_graph_torch(data.pos, self.k, batch)
        return data
