# models/lightgcn_plusplus.py
"""
LightGCN++ Implementation for Collaborative Filtering.

LightGCN++ is an enhanced version of LightGCN that addresses inflexibility and
inconsistency issues through:
- Flexible embedding norm scaling
- Consistent neighbor weighting controlled by beta parameter
- Layer-wise pooling adjustment controlled by alpha and gamma parameters

This implementation inherits from LightGCN and overrides only the methods that
differ, making the changes explicit and maintainable.

Reference:
    Geon Lee, Kyungho Kim, and Kijung Shin.
    "Revisiting LightGCN: Unexpected Inflexibility, Inconsistency, and A Remedy
    Towards Improved Recommendation." RecSys 2024.
    https://github.com/geon0325/LightGCNpp
"""
import torch
import torch.nn.functional as F
from torch_geometric.utils import degree

from config import LightGCNPlusPlusModelSettings
from models.lightgcn import LightGCN


class LightGCNPlusPlus(LightGCN):
    """
    LightGCN++ model for collaborative filtering (link prediction).

    Inherits from LightGCN and overrides key methods to implement improvements:

    Changes from LightGCN (marked with [CHANGE]):
    1. [CHANGE] `_compute_normalized_adjacency`: Uses D^(-β) A D^(-β) normalization
       instead of symmetric normalization D^(-1/2) A D^(-1/2).
    2. [CHANGE] `_normalize_before_propagation`: Optionally applies L2 normalization
       before each propagation step.
    3. [CHANGE] `_aggregate_layer_embeddings`: Uses separate weighting for initial
       embeddings (layer 0) and propagated embeddings (layers 1 to K) with alpha
       parameter, plus gamma adjustment.

    Inherited from LightGCN (unchanged):
    - `forward`, `predict`, `train_step`, `validate`, `get_embeddings`
    - `_compute_bpr_loss`, `get_user_item_embeddings`, `reset_cache`
    """

    def __init__(
        self,
        settings: LightGCNPlusPlusModelSettings,
        num_nodes: int,
        embedding_dim: int,
        num_users: int | None = None,
    ):
        """
        Initializes the LightGCN++ model.

        Args:
            settings: Configuration settings for LightGCN++.
            num_nodes: Total number of nodes in the graph (users + items).
            embedding_dim: Dimensionality of node embeddings.
            num_users: Number of user nodes (optional, for user/item separation).
        """
        # Initialize parent LightGCN
        # Note: We pass settings directly; LightGCN will use getattr for l2_reg
        super(LightGCNPlusPlus, self).__init__(
            settings=settings,
            num_nodes=num_nodes,
            embedding_dim=embedding_dim,
            num_users=num_users,
        )

        # [CHANGE] LightGCN++ specific parameters
        self.alpha = settings.alpha  # Layer pooling weight for e^(0)
        self.beta = settings.beta  # Neighbor weighting exponent
        self.gamma = settings.gamma  # Final embedding adjustment
        self.normalize_embeddings = settings.normalize_embeddings

    # =========================================================================
    # [CHANGE 1] Override adjacency matrix normalization
    # LightGCN:   D^(-1/2) A D^(-1/2) (symmetric normalization via gcn_norm)
    # LightGCN++: D^(-β) A D^(-β) (flexible β-controlled normalization)
    # =========================================================================
    def _compute_normalized_adjacency(
        self, edge_index: torch.Tensor, num_nodes: int, dtype: torch.dtype
    ) -> torch.sparse.Tensor:
        """
        [OVERRIDE] Computes normalized adjacency with β-controlled weighting.

        LightGCN++ uses D^(-β) A D^(-β) normalization where:
        - D is the degree matrix
        - A is the adjacency matrix
        - β controls the neighbor weighting (effective weight = 1/|N_u|^β)

        For β = 0.5, this is equivalent to LightGCN's symmetric normalization.

        Args:
            edge_index: Graph connectivity in COO format [2, num_edges].
            num_nodes: Number of nodes in the graph.
            dtype: Data type for the edge weights.

        Returns:
            Sparse tensor representing the normalized adjacency matrix.
        """
        row, col = edge_index[0], edge_index[1]

        # Compute node degrees
        deg = degree(col, num_nodes=num_nodes, dtype=torch.float)
        deg = deg.clamp(min=1)  # Avoid division by zero

        # [CHANGE] Compute D^(-β) instead of D^(-1/2)
        # β controls how much high-degree nodes are downweighted
        # - β > 0.5: More downweighting of popular nodes
        # - β < 0.5: Less downweighting of popular nodes
        # - β = 0.5: Equivalent to LightGCN's symmetric normalization
        deg_inv_beta = deg.pow(-self.beta)

        # Compute edge weights: (D^(-β))_i * (D^(-β))_j for edge (i, j)
        edge_weight = deg_inv_beta[row] * deg_inv_beta[col]

        # Create sparse adjacency matrix
        sparse_adj = torch.sparse_coo_tensor(
            edge_index,
            edge_weight,
            size=(num_nodes, num_nodes),
            dtype=dtype,
            device=edge_index.device,
        )

        return sparse_adj.coalesce()

    # =========================================================================
    # [CHANGE 2] Override embedding preprocessing before propagation
    # LightGCN:   No preprocessing
    # LightGCN++: Optional L2 normalization for consistent embedding norms
    # =========================================================================
    def _normalize_before_propagation(
        self, embeddings: torch.Tensor, layer_idx: int
    ) -> torch.Tensor:
        """
        [OVERRIDE] Applies L2 normalization before propagation.

        LightGCN++ optionally normalizes embeddings to ensure consistent
        embedding norms across layers, addressing the inconsistency issue
        identified in the paper.

        Args:
            embeddings: Current node embeddings.
            layer_idx: Current layer index (0-indexed).

        Returns:
            L2-normalized embeddings if normalize_embeddings is True.
        """
        # [CHANGE] Apply L2 normalization before propagation
        if self.normalize_embeddings:
            return F.normalize(embeddings, p=2, dim=1)
        return embeddings

    # =========================================================================
    # [CHANGE 3] Override layer embedding aggregation
    # LightGCN:   mean/sum of all layers [e^(0), e^(1), ..., e^(K)]
    # LightGCN++: α * e^(0) + (1-α) * mean(e^(1), ..., e^(K)), then * (1+γ)
    # =========================================================================
    def _aggregate_layer_embeddings(
        self, all_embeddings: list[torch.Tensor]
    ) -> torch.Tensor:
        """
        [OVERRIDE] Aggregates layer embeddings with separate weighting.

        LightGCN++ uses a different pooling strategy:
        - Separate weighting for initial embeddings (layer 0) and propagated
          embeddings (layers 1 to K) using the alpha parameter.
        - Additional gamma adjustment for the final embeddings.

        Formula: e_final = (1 + γ) * [α * e^(0) + (1-α) * mean(e^(1), ..., e^(K))]

        Args:
            all_embeddings: List of embeddings from each layer [e^(0), e^(1), ..., e^(K)].

        Returns:
            Final combined node embeddings.
        """
        # [CHANGE] Separate initial and propagated embeddings
        layer_0_embedding = all_embeddings[0]  # e^(0)
        propagated_embeddings = all_embeddings[1:]  # [e^(1), ..., e^(K)]

        # [CHANGE] Apply alpha-weighted combination
        if len(propagated_embeddings) > 0:
            mean_propagated = torch.stack(propagated_embeddings, dim=0).mean(dim=0)
            final_embeddings = (
                self.alpha * layer_0_embedding + (1 - self.alpha) * mean_propagated
            )
        else:
            final_embeddings = layer_0_embedding

        # [CHANGE] Apply gamma adjustment
        if self.gamma != 0:
            final_embeddings = final_embeddings * (1 + self.gamma)

        return final_embeddings
