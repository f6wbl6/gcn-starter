# models/lightgcn_plusplus.py
"""
LightGCN++ Implementation for Collaborative Filtering.

LightGCN++ is an enhanced version of LightGCN that addresses inflexibility and
inconsistency issues through:
- Flexible embedding norm scaling
- Consistent neighbor weighting controlled by beta parameter
- Layer-wise pooling adjustment controlled by alpha and gamma parameters

Reference:
    Geon Lee, Kyungho Kim, and Kijung Shin.
    "Revisiting LightGCN: Unexpected Inflexibility, Inconsistency, and A Remedy
    Towards Improved Recommendation." RecSys 2024.
    https://github.com/geon0325/LightGCNpp
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.utils import degree

from config import LightGCNPlusPlusModelSettings
from models.base_model import BaseModel


class LightGCNPlusPlus(BaseModel):
    """
    LightGCN++ model for collaborative filtering (link prediction).

    Key improvements over LightGCN:
    1. Flexible neighbor weighting: Uses D^(-β) A D^(-β) normalization instead of
       symmetric normalization, allowing control over neighbor influence.
    2. Embedding norm scaling: Optional L2 normalization before propagation for
       consistent embedding norms across layers.
    3. Layer-wise pooling: Separate weighting for initial embeddings (layer 0)
       and propagated embeddings (layers 1 to K) using alpha parameter.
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
        super(LightGCNPlusPlus, self).__init__()
        self.settings = settings
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        self.num_users = num_users
        self.num_layers = settings.num_layers
        self.alpha = settings.alpha
        self.beta = settings.beta
        self.gamma = settings.gamma
        self.l2_reg = settings.l2_reg
        self.normalize_embeddings = settings.normalize_embeddings

        # Learnable initial embeddings for each node
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

        # Cache for normalized adjacency matrix
        self._cached_adj = None
        self._cached_edge_index = None

    def _compute_normalized_adjacency(
        self, edge_index: torch.Tensor
    ) -> torch.sparse.Tensor:
        """
        Computes the normalized adjacency matrix with beta-controlled weighting.

        LightGCN++ uses D^(-β) A D^(-β) normalization where:
        - D is the degree matrix
        - A is the adjacency matrix
        - β controls the neighbor weighting (effective weight = 1/|N_u|^β)

        Args:
            edge_index: Graph connectivity in COO format [2, num_edges].

        Returns:
            Sparse tensor representing the normalized adjacency matrix.
        """
        row, col = edge_index[0], edge_index[1]

        # Compute node degrees
        deg = degree(col, num_nodes=self.num_nodes, dtype=torch.float)
        deg = deg.clamp(min=1)  # Avoid division by zero

        # Compute D^(-β) for source and target nodes
        # For standard LightGCN, β = 0.5 gives symmetric normalization
        # LightGCN++ allows flexible β values
        deg_inv_beta = deg.pow(-self.beta)

        # Compute edge weights: (D^(-β))_i * (D^(-β))_j for edge (i, j)
        edge_weight = deg_inv_beta[row] * deg_inv_beta[col]

        # Create sparse adjacency matrix
        sparse_adj = torch.sparse_coo_tensor(
            edge_index,
            edge_weight,
            size=(self.num_nodes, self.num_nodes),
            dtype=edge_weight.dtype,
            device=edge_index.device,
        )

        return sparse_adj.coalesce()

    def _propagate_embeddings(
        self, initial_embeddings: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Performs LightGCN++ propagation with flexible neighbor weighting
        and layer-wise pooling.

        Args:
            initial_embeddings: Initial node embeddings (Layer 0).
            edge_index: Graph connectivity in COO format.

        Returns:
            Final combined node embeddings.
        """
        # Check cache validity
        if (
            self._cached_adj is None
            or self._cached_edge_index is None
            or not torch.equal(self._cached_edge_index, edge_index)
        ):
            self._cached_adj = self._compute_normalized_adjacency(edge_index)
            self._cached_edge_index = edge_index.clone()

        sparse_adj = self._cached_adj

        # Store embeddings from all layers
        layer_0_embedding = initial_embeddings  # e^(0)
        propagated_embeddings = []  # e^(1), e^(2), ..., e^(K)

        h = initial_embeddings

        for layer_idx in range(self.num_layers):
            # Optional: Normalize embeddings before propagation
            # This ensures consistent embedding norms across layers
            if self.normalize_embeddings:
                h_norm = F.normalize(h, p=2, dim=1)
            else:
                h_norm = h

            # Propagation: h^(k+1) = D^(-β) A D^(-β) h^(k)
            h = torch.sparse.mm(sparse_adj, h_norm)

            propagated_embeddings.append(h)

        # Layer-wise pooling (LightGCN++ key contribution)
        # final = α * e^(0) + (1-α) * mean(e^(1), ..., e^(K))
        if len(propagated_embeddings) > 0:
            mean_propagated = torch.stack(propagated_embeddings, dim=0).mean(dim=0)
            final_embeddings = (
                self.alpha * layer_0_embedding + (1 - self.alpha) * mean_propagated
            )
        else:
            final_embeddings = layer_0_embedding

        # Apply gamma adjustment if needed
        # gamma can be used for additional scaling or regularization
        if self.gamma != 0:
            final_embeddings = final_embeddings * (1 + self.gamma)

        return final_embeddings

    def forward(self, data: Data) -> torch.Tensor:
        """
        Computes the final node embeddings.

        Args:
            data: Graph data object containing edge_index.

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
            data: Graph data object.
            node_pairs: Tensor of shape (num_pairs, 2) with node index pairs.

        Returns:
            Prediction scores (dot product) for each pair.
        """
        all_embeddings = self.forward(data)

        node1_indices = node_pairs[:, 0]
        node2_indices = node_pairs[:, 1]

        embeddings1 = all_embeddings[node1_indices]
        embeddings2 = all_embeddings[node2_indices]

        scores = (embeddings1 * embeddings2).sum(dim=-1)
        return scores

    def train_step(
        self, batch_data, optimizer: optim.Optimizer, criterion: nn.Module = None
    ) -> float:
        """
        Performs a single training step using BPR loss.

        Args:
            batch_data: Tuple of (users, positive_items, negative_items, graph_data).
            optimizer: The optimizer to use.
            criterion: Not used (BPR loss is computed internally).

        Returns:
            Loss value for the batch.
        """
        self.train()
        optimizer.zero_grad()

        users, pos_items, neg_items, data = batch_data

        # Get final embeddings
        all_embeddings = self.forward(data)

        # Extract user and item embeddings
        user_embeddings = all_embeddings[users]
        pos_item_embeddings = all_embeddings[pos_items]
        neg_item_embeddings = all_embeddings[neg_items]

        # Compute scores
        pos_scores = (user_embeddings * pos_item_embeddings).sum(dim=-1)
        neg_scores = (user_embeddings * neg_item_embeddings).sum(dim=-1)

        # BPR loss
        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()

        # L2 regularization on initial embeddings
        l2_reg_loss = self.l2_reg * (self.embedding.weight**2).sum()
        loss = loss + l2_reg_loss

        loss.backward()
        optimizer.step()

        # Clear adjacency cache after parameter update
        self._cached_adj = None

        return loss.item()

    def validate(self, batch_data, criterion: nn.Module = None) -> float:
        """
        Performs validation step.

        Args:
            batch_data: Tuple of (users, positive_items, negative_items, graph_data).
            criterion: Not used (BPR loss is computed internally).

        Returns:
            Loss value for the batch.
        """
        self.eval()
        with torch.no_grad():
            users, pos_items, neg_items, data = batch_data

            all_embeddings = self.forward(data)

            user_embeddings = all_embeddings[users]
            pos_item_embeddings = all_embeddings[pos_items]
            neg_item_embeddings = all_embeddings[neg_items]

            pos_scores = (user_embeddings * pos_item_embeddings).sum(dim=-1)
            neg_scores = (user_embeddings * neg_item_embeddings).sum(dim=-1)

            loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()

            return loss.item()

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Returns the final node embeddings.

        Args:
            data: Graph data object.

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
