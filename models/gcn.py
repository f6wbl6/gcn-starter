# models/gcn.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from config import ModelSettings
from models.base_model import BaseModel


class GCN(BaseModel):
    def __init__(self, settings: ModelSettings):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(settings.num_node_features, settings.hidden_dim)
        self.conv2 = GCNConv(settings.hidden_dim, settings.num_classes)

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, _ = (
            data.x,
            data.edge_index,
            data.batch,
        )  # Use _ for unused batch variable

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)

        return F.log_softmax(x, dim=1)

    def train_step(
        self, data: Data, optimizer: optim.Optimizer, criterion: nn.Module
    ) -> float:
        self.train()
        optimizer.zero_grad()
        out = self(data)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        return loss.item()

    def validate(self, data: Data, criterion: nn.Module) -> float:
        self.eval()
        with torch.no_grad():
            out = self(data)
            loss = criterion(out, data.y)
        return loss.item()

    def predict(self, data: Data) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            out = self(data)
            pred = out.argmax(dim=1)
        return pred

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """Extracts node embeddings from the second-to-last layer."""
        self.eval()
        with torch.no_grad():
            x, edge_index, _ = data.x, data.edge_index, data.batch
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            # Embeddings are the output of the first GCN layer after ReLU
            # Optionally, could add dropout here if desired during inference, but typically not.
            # x = F.dropout(x, training=self.training) # Usually False during eval
        return x
