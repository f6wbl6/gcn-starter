# models/lightgcn.py
import torch
import torch.nn as nn
import torch.optim as optim  # Import optim
from torch_geometric.data import Data
from torch_geometric.nn.conv.gcn_conv import (
    gcn_norm,
)  # Import gcn_norm from its specific location
from torch_geometric.utils import spmm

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
    """

    def __init__(
        self, settings: LightGCNModelSettings, num_nodes: int, embedding_dim: int
    ):
        """
        Initializes the LightGCN model.

        Args:
            settings (LightGCNModelSettings): Configuration settings for LightGCN.
            num_nodes (int): The total number of nodes in the graph (users + items).
            embedding_dim (int): The dimensionality of the node embeddings.
                                 This will be the dimension of the learnable initial embeddings.
        """
        super(LightGCN, self).__init__()
        self.settings = settings
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        self.num_layers = settings.num_layers
        self.aggregate_type = settings.aggregate_type

        # LightGCN uses learnable initial embeddings for each node ID.
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        # Initialize embeddings (common practice)
        nn.init.xavier_uniform_(self.embedding.weight)

        # No learnable weight matrices in propagation layers in LightGCN

    def _propagate_embeddings(
        self, initial_embeddings: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Performs LightGCN propagation and combines embeddings from all layers.

        Args:
            initial_embeddings (torch.Tensor): Initial node embeddings (Layer 0).
            edge_index (torch.Tensor): Graph connectivity in COO format.

        Returns:
            torch.Tensor: Final combined node embeddings.
        """
        # Use gcn_norm to get the normalized adjacency matrix (edge_index and edge_weight)
        # edge_weight=None assumes the original graph has no edge weights, they are treated as 1.
        # add_self_loops=True includes self-loops in the normalization.
        norm_edge_index, norm_edge_weight = gcn_norm(
            edge_index,
            edge_weight=None,
            num_nodes=self.num_nodes,
            add_self_loops=True,
            dtype=initial_embeddings.dtype,
        )

        # List to store embeddings from all layers
        all_embeddings = [initial_embeddings]  # Layer 0 embeddings

        h = initial_embeddings  # Current embeddings for propagation

        for _ in range(self.num_layers):
            # LightGCN propagation: h_new = normalized_adj @ h_old
            # Use spmm for sparse matrix multiplication: spmm(src, other, reduce='sum')
            # Create a sparse torch.Tensor from the normalized edge index and weight
            sparse_adj = torch.sparse_coo_tensor(
                norm_edge_index, norm_edge_weight, (self.num_nodes, self.num_nodes)
            )
            # Perform sparse matrix multiplication using the sparse tensor
            h = spmm(sparse_adj, h)  # reduce='sum' is default
            all_embeddings.append(h)

        # Combine embeddings from all layers
        if self.aggregate_type == "mean":
            final_embeddings = torch.mean(torch.stack(all_embeddings, dim=1), dim=1)
        elif self.aggregate_type == "sum":
            final_embeddings = torch.sum(torch.stack(all_embeddings, dim=1), dim=1)
        elif self.aggregate_type == "concat":
            final_embeddings = torch.cat(all_embeddings, dim=1)
            # If concat, the final embedding dimension will be (num_layers + 1) * embedding_dim
            # This needs to be handled in downstream tasks/layers if any.
            # For link prediction via dot product, this might require a final linear layer
            # or adapting the dot product. Let's stick to mean/sum for simplicity initially.
            raise NotImplementedError(
                "Concatenation aggregation not fully implemented for link prediction dot product."
            )
        else:
            raise ValueError(f"Unknown aggregate_type: {self.aggregate_type}")

        return final_embeddings

    def forward(self, data: Data) -> torch.Tensor:
        """
        Computes the final node embeddings.

        Args:
            data (Data): The graph data object. Note: data.x is ignored by LightGCN
                         when using learnable embeddings.

        Returns:
            torch.Tensor: Final combined node embeddings.
        """
        # Get initial embeddings from the embedding layer
        initial_embeddings = self.embedding.weight  # Use the learnable embeddings

        # Perform propagation using the initial embeddings and graph structure
        final_embeddings = self._propagate_embeddings(
            initial_embeddings, data.edge_index
        )

        return final_embeddings

    def predict(self, data: Data, node_pairs: torch.Tensor) -> torch.Tensor:
        """
        Generates prediction scores for given node pairs.

        Args:
            data (Data): The graph data object.
            node_pairs (torch.Tensor): Tensor of shape (num_pairs, 2) representing
                                       pairs of node indices [node_idx_1, node_idx_2].

        Returns:
            torch.Tensor: Prediction scores for each pair.
        """
        # Get final node embeddings
        all_embeddings = self.forward(data)

        # Extract embeddings for the nodes in the pairs
        node1_indices = node_pairs[:, 0]
        node2_indices = node_pairs[:, 1]

        embeddings1 = all_embeddings[node1_indices]
        embeddings2 = all_embeddings[node2_indices]

        # Compute dot product as the prediction score
        scores = (embeddings1 * embeddings2).sum(dim=-1)

        return scores

    def train_step(
        self, batch_data, optimizer: optim.Optimizer, criterion: nn.Module = None
    ) -> float:
        """
        Performs a single training step for link prediction (e.g., using BPR loss).

        Args:
            batch_data: A tuple containing (users, positive_items, negative_items, graph_data).
                        graph_data is the full graph Data object needed for propagation.
            optimizer (torch.optim.Optimizer): The optimizer to use.
            criterion (nn.Module, optional): Not directly used in standard BPR loss,
                                             but kept for BaseModel compatibility.
        """
        self.train()
        optimizer.zero_grad()

        users, pos_items, neg_items, data = batch_data

        # Get final node embeddings for all nodes in the graph
        all_embeddings = self.forward(data)

        # Extract embeddings for users, positive items, and negative items
        user_embeddings = all_embeddings[users]
        pos_item_embeddings = all_embeddings[pos_items]
        neg_item_embeddings = all_embeddings[neg_items]

        # Calculate scores for user-positive item pairs and user-negative item pairs
        pos_scores = (user_embeddings * pos_item_embeddings).sum(dim=-1)
        neg_scores = (user_embeddings * neg_item_embeddings).sum(dim=-1)

        # Calculate BPR loss
        # BPR loss aims to maximize the difference between positive and negative scores
        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores)).mean()

        # Add L2 regularization (optional, but common in LightGCN)
        # Regularization is typically applied to the initial embeddings
        l2_reg = (self.embedding.weight**2).sum()
        loss += 0.001 * l2_reg  # Example regularization strength (hyperparameter)

        loss.backward()
        optimizer.step()

        return loss.item()

    def validate(self, batch_data, criterion: nn.Module = None) -> float:
        """
        Performs validation step for link prediction.

        Args:
            batch_data: A tuple containing (users, positive_items, negative_items, graph_data).
            criterion (nn.Module, optional): Not directly used in standard BPR loss.

        Returns:
            float: The computed loss for the batch.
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

            loss = -torch.log(torch.sigmoid(pos_scores - neg_scores)).mean()

            # Add L2 regularization (optional, but common in LightGCN) - usually not added during validation loss reporting
            # l2_reg = (self.embedding.weight**2).sum()
            # loss += 0.001 * l2_reg # Example regularization strength (hyperparameter)

            return loss.item()

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Wrapper for get_embeddings to match BaseModel abstract method signature.
        Computes and returns the final node embeddings.
        """
        # This method is required by BaseModel. It should return the final node embeddings.
        # It calls the internal propagation method using the learnable initial embeddings.
        initial_embeddings = self.embedding.weight
        return self._propagate_embeddings(initial_embeddings, data.edge_index)

    # _test_epoch from BaseModel calculates node classification accuracy,
    # which is not relevant for link prediction. LightGCN would need
    # its own evaluation method for link prediction metrics (e.g., AUC, Precision@k).
    # We will not implement _test_epoch here, relying on the test suite for evaluation.
    # The fit method from BaseModel might need adaptation or overriding to handle
    # link prediction evaluation and data loading.
