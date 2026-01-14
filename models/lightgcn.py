# models/lightgcn.py
"""
LightGCN Implementation for Collaborative Filtering.

LightGCN simplifies GCN by removing feature transformations and non-linearities
in the propagation layers, relying on simple neighborhood aggregation and
combining embeddings from all layers.

Reference:
    Xiangnan He, Kuan Deng, Xiang Wang, Yan Li, Yongdong Zhang, and Meng Wang.
    "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation."
    SIGIR 2020.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import degree

from config import LightGCNModelSettings
from models.base_model import BaseModel


class LightGCN(BaseModel):
    """
    LightGCN model for collaborative filtering (link prediction).

    Inherits from BaseModel to utilize the generic training loop structure,
    but overrides methods like train_step, validate, and predict to
    handle link prediction specific logic and loss functions (e.g., BPR).

    LightGCN simplifies GCN by removing feature transformations and non-linearities
    in the propagation layers, relying on simple neighborhood aggregation and
    combining embeddings from all layers.

    This class is designed to be extensible. Subclasses can override:
    - `_compute_normalized_adjacency`: To change how the adjacency matrix is normalized
    - `_aggregate_layer_embeddings`: To change how layer embeddings are combined
    - `_normalize_before_propagation`: To add preprocessing before each propagation step
    """

    def __init__(
        self,
        settings: LightGCNModelSettings,
        num_nodes: int,
        embedding_dim: int,
        num_users: int | None = None,
    ):
        """
        Initializes the LightGCN model.

        Args:
            settings: Configuration settings for LightGCN.
            num_nodes: The total number of nodes in the graph (users + items).
            embedding_dim: The dimensionality of the node embeddings.
            num_users: Number of user nodes (optional, for user/item separation).
        """
        super(LightGCN, self).__init__()
        self.settings = settings
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        self.num_users = num_users
        self.num_layers = settings.num_layers
        self.aggregate_type = settings.aggregate_type

        # L2 regularization strength (can be overridden by subclasses)
        self.l2_reg = getattr(settings, "l2_reg", 0.001)

        # LightGCN uses learnable initial embeddings for each node ID.
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

        # Cache for normalized adjacency matrix (used by subclasses)
        self._cached_adj = None
        self._cached_edge_index = None

    def _compute_normalized_adjacency(
        self, edge_index: torch.Tensor, num_nodes: int, dtype: torch.dtype
    ) -> torch.sparse.Tensor:
        """
        Computes the normalized adjacency matrix.

        LightGCN uses symmetric normalization: D^(-1/2) A D^(-1/2)
        This method can be overridden by subclasses to change the normalization.

        Args:
            edge_index: Graph connectivity in COO format [2, num_edges].
            num_nodes: Number of nodes in the graph.
            dtype: Data type for the edge weights.

        Returns:
            Sparse tensor representing the normalized adjacency matrix.
        """
        # Use gcn_norm for symmetric normalization (equivalent to β=0.5)
        norm_edge_index, norm_edge_weight = gcn_norm(
            edge_index,
            edge_weight=None,
            num_nodes=num_nodes,
            add_self_loops=True,
            dtype=dtype,
        )

        sparse_adj = torch.sparse_coo_tensor(
            norm_edge_index, norm_edge_weight, (num_nodes, num_nodes)
        )

        return sparse_adj.coalesce()

    def _normalize_before_propagation(
        self, embeddings: torch.Tensor, layer_idx: int
    ) -> torch.Tensor:
        """
        Applies normalization to embeddings before propagation.

        This method can be overridden by subclasses to add preprocessing
        (e.g., L2 normalization) before each propagation step.

        Args:
            embeddings: Current node embeddings.
            layer_idx: Current layer index (0-indexed).

        Returns:
            Processed embeddings.
        """
        # LightGCN does not apply normalization before propagation
        return embeddings

    def _aggregate_layer_embeddings(
        self, all_embeddings: list[torch.Tensor]
    ) -> torch.Tensor:
        """
        Aggregates embeddings from all layers into final embeddings.

        LightGCN combines embeddings using mean/sum/concat.
        This method can be overridden by subclasses to change the aggregation strategy.

        Args:
            all_embeddings: List of embeddings from each layer [e^(0), e^(1), ..., e^(K)].

        Returns:
            Final combined node embeddings.
        """
        if self.aggregate_type == "mean":
            return torch.mean(torch.stack(all_embeddings, dim=1), dim=1)
        elif self.aggregate_type == "sum":
            return torch.sum(torch.stack(all_embeddings, dim=1), dim=1)
        elif self.aggregate_type == "concat":
            raise NotImplementedError(
                "Concatenation aggregation not fully implemented for link prediction dot product."
            )
        else:
            raise ValueError(f"Unknown aggregate_type: {self.aggregate_type}")

    def _propagate_embeddings(
        self, initial_embeddings: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Performs LightGCN propagation and combines embeddings from all layers.

        Args:
            initial_embeddings: Initial node embeddings (Layer 0).
            edge_index: Graph connectivity in COO format.

        Returns:
            Final combined node embeddings.
        """
        # Compute or retrieve cached normalized adjacency matrix
        if (
            self._cached_adj is None
            or self._cached_edge_index is None
            or not torch.equal(self._cached_edge_index, edge_index)
        ):
            self._cached_adj = self._compute_normalized_adjacency(
                edge_index, self.num_nodes, initial_embeddings.dtype
            )
            self._cached_edge_index = edge_index.clone()

        sparse_adj = self._cached_adj

        # List to store embeddings from all layers
        all_embeddings = [initial_embeddings]  # Layer 0 embeddings

        h = initial_embeddings  # Current embeddings for propagation

        for layer_idx in range(self.num_layers):
            # Apply optional preprocessing before propagation
            h_processed = self._normalize_before_propagation(h, layer_idx)

            # LightGCN propagation: h_new = normalized_adj @ h_old
            h = torch.sparse.mm(sparse_adj, h_processed)
            all_embeddings.append(h)

        # Combine embeddings from all layers
        final_embeddings = self._aggregate_layer_embeddings(all_embeddings)

        return final_embeddings

    def forward(self, data: Data) -> torch.Tensor:
        """
        Computes the final node embeddings.

        Args:
            data: The graph data object. Note: data.x is ignored by LightGCN
                  when using learnable embeddings.

        Returns:
            Final combined node embeddings.
        """
        initial_embeddings = self.embedding.weight
        final_embeddings = self._propagate_embeddings(
            initial_embeddings, data.edge_index
        )
        return final_embeddings

    def predict(self, data: Data, node_pairs: torch.Tensor) -> torch.Tensor:
        """
        Generates prediction scores for given node pairs.

        Args:
            data: The graph data object.
            node_pairs: Tensor of shape (num_pairs, 2) representing
                        pairs of node indices [node_idx_1, node_idx_2].

        Returns:
            Prediction scores for each pair.
        """
        all_embeddings = self.forward(data)

        node1_indices = node_pairs[:, 0]
        node2_indices = node_pairs[:, 1]

        embeddings1 = all_embeddings[node1_indices]
        embeddings2 = all_embeddings[node2_indices]

        scores = (embeddings1 * embeddings2).sum(dim=-1)
        return scores

    def _compute_bpr_loss(
        self,
        user_embeddings: torch.Tensor,
        pos_item_embeddings: torch.Tensor,
        neg_item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes BPR loss for the given embeddings.

        Args:
            user_embeddings: User embeddings.
            pos_item_embeddings: Positive item embeddings.
            neg_item_embeddings: Negative item embeddings.

        Returns:
            BPR loss value.
        """
        pos_scores = (user_embeddings * pos_item_embeddings).sum(dim=-1)
        neg_scores = (user_embeddings * neg_item_embeddings).sum(dim=-1)

        # BPR loss with numerical stability
        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()
        return loss

    def train_step(
        self, batch_data, optimizer: optim.Optimizer, criterion: nn.Module = None
    ) -> float:
        """
        Performs a single training step for link prediction using BPR loss.

        Args:
            batch_data: A tuple containing (users, positive_items, negative_items, graph_data).
            optimizer: The optimizer to use.
            criterion: Not directly used in standard BPR loss.

        Returns:
            Loss value for the batch.
        """
        self.train()
        optimizer.zero_grad()

        users, pos_items, neg_items, data = batch_data

        # Get final node embeddings
        all_embeddings = self.forward(data)

        # Extract embeddings
        user_embeddings = all_embeddings[users]
        pos_item_embeddings = all_embeddings[pos_items]
        neg_item_embeddings = all_embeddings[neg_items]

        # Calculate BPR loss
        loss = self._compute_bpr_loss(
            user_embeddings, pos_item_embeddings, neg_item_embeddings
        )

        # Add L2 regularization
        l2_reg_loss = self.l2_reg * (self.embedding.weight**2).sum()
        loss = loss + l2_reg_loss

        loss.backward()
        optimizer.step()

        # Clear adjacency cache after parameter update (for subclasses that need it)
        self._cached_adj = None

        return loss.item()

    def validate(self, batch_data, criterion: nn.Module = None) -> float:
        """
        Performs validation step for link prediction.

        Args:
            batch_data: A tuple containing (users, positive_items, negative_items, graph_data).
            criterion: Not directly used in standard BPR loss.

        Returns:
            The computed loss for the batch.
        """
        self.eval()
        with torch.no_grad():
            users, pos_items, neg_items, data = batch_data

            all_embeddings = self.forward(data)

            user_embeddings = all_embeddings[users]
            pos_item_embeddings = all_embeddings[pos_items]
            neg_item_embeddings = all_embeddings[neg_items]

            loss = self._compute_bpr_loss(
                user_embeddings, pos_item_embeddings, neg_item_embeddings
            )

            return loss.item()

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Computes and returns the final node embeddings.

        Args:
            data: The graph data object.

        Returns:
            Final node embeddings.
        """
        return self.forward(data)

    def get_user_item_embeddings(
        self, data: Data
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns separate user and item embeddings.

        Args:
            data: Graph data object.

        Returns:
            Tuple of (user_embeddings, item_embeddings).
        """
        if self.num_users is None:
            raise ValueError(
                "num_users must be specified to get separate user/item embeddings"
            )

        all_embeddings = self.forward(data)
        user_embeddings = all_embeddings[: self.num_users]
        item_embeddings = all_embeddings[self.num_users :]

        return user_embeddings, item_embeddings

    def reset_cache(self):
        """Clears the cached adjacency matrix."""
        self._cached_adj = None
        self._cached_edge_index = None
