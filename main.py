from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

from config import ModelSettings, model_settings, settings
from logger import set_logger
from models.gcn import GCN # Import GCN from the new location

# Initialize logger using the custom function
logger = set_logger()


if __name__ == "__main__":
    # Note: Logging is configured globally when logger is initialized

    # Generate dummy data
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    x = torch.randn(3, 16)  # 3 nodes, 16 features
    y = torch.tensor([[0], [1], [0]], dtype=torch.long)  # Example labels
    data = Data(x=x, edge_index=edge_index, y=y)

    # Initialize the model parameters
    # num_node_features = data.num_node_features
    # num_classes = 2  # Binary classification

    # Initialize the model, passing in settings
    model = GCN(model_settings)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.NLLLoss()

    from torch_geometric.loader import DataLoader

    data_loader = DataLoader([data], batch_size=2, shuffle=True)

    # Construct paths using settings
    checkpoint_file = "main_checkpoint.pth"
    log_file = "main_mlflow_log.csv"
    checkpoint_path = str(settings.checkpoint_dir / checkpoint_file)
    mlflow_log_path = str(settings.log_dir / log_file)

    # Fit the model
    model.fit(
        data_loader,
        optimizer,
        criterion,
        epochs=5,  # Reduced epochs for quick demo
        patience=2,
        checkpoint_path=checkpoint_path,
        mlflow_log_path=mlflow_log_path,
    )

    # Predict
    predicted_classes = model.predict(data)
    print(f"Predicted classes: {predicted_classes}")
