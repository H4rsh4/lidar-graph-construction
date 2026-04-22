from .knn_graph import KNNGraphTransform
from .radius_graph import RadiusGraphTransform
from .delaunay_graph import DelaunayGraphTransform
from .alpha_graph import AlphaComplexTransform

def build_graph_transform(cfg, dataloader=None):
    """
    Factory method to return the correct graph transform object.
    """
    graph_type = cfg.get("graph_type", "knn")
    
    if graph_type == "knn":
        k = cfg.get("k", 20)
        print(f"Using KNN Graph construction (k={k})")
        return KNNGraphTransform(k=k)
        
    elif graph_type == "radius":
        epsilon = cfg.get("epsilon", "auto")
        # Ensure we have a dataloader if epsilon is auto
        if epsilon == "auto" and dataloader is None:
            raise ValueError("Auto-calibrating radius graph requires a dataloader to be passed to build_graph_transform.")
            
        print(f"Using Radius Graph construction (epsilon={epsilon})")
        # In radius graph initialization, it will auto-calibrate if epsilon='auto'
        return RadiusGraphTransform(
            epsilon=epsilon, 
            k_target=cfg.get("k", 20), 
            loader=dataloader
        )
        
    elif graph_type == "delaunay":
        print("Using Delaunay Triangulation (1-skeleton) Graph construction")
        return DelaunayGraphTransform()

    elif graph_type == "alpha":
        alpha_quantile = cfg.get("alpha_quantile", 0.75)
        print(
            "Using Alpha-Complex Graph construction "
            f"(circumradius^2 quantile={alpha_quantile})"
        )
        return AlphaComplexTransform(alpha_quantile=alpha_quantile)
        
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")
