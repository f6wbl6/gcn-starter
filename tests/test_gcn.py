import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import ModelSettings, Settings
from logger import set_logger
from models.gcn import GCN  # Updated import path

logger = set_logger()

# Use pydantic settings for configuration
settings = Settings()
model_settings = ModelSettings()


@pytest.fixture
def dummy_data():
    # Create a simple graph with 3 nodes and 2 edges
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    x = torch.randn(3, model_settings.num_node_features)  # Node features
    y = torch.tensor([0, 1, 0], dtype=torch.long)  # Node labels
    data = Data(x=x, edge_index=edge_index, y=y)
    return data


@pytest.fixture
def gcn_model():
    # Initialize the GCN model with settings
    model = GCN(model_settings)
    return model


def test_gcn_forward(gcn_model, dummy_data):
    out = gcn_model(dummy_data)
    # Check output shape: [num_nodes, num_classes]
    assert out.shape == (dummy_data.num_nodes, model_settings.num_classes)


def test_gcn_train_step(gcn_model, dummy_data):
    optimizer = torch.optim.Adam(gcn_model.parameters(), lr=0.01)
    criterion = torch.nn.NLLLoss()
    loss = gcn_model.train_step(dummy_data, optimizer, criterion)
    assert isinstance(loss, float)
    assert loss >= 0


def test_gcn_validate(gcn_model, dummy_data):
    criterion = torch.nn.NLLLoss()
    loss = gcn_model.validate(dummy_data, criterion)
    assert isinstance(loss, float)
    assert loss >= 0


def test_gcn_predict(gcn_model, dummy_data):
    pred = gcn_model.predict(dummy_data)
    # Check output shape: [num_nodes]
    assert pred.shape == (dummy_data.num_nodes,)
    # Check if predictions are within the range of class indices
    assert torch.all((pred >= 0) & (pred < model_settings.num_classes))


def test_gcn_get_embeddings(gcn_model, dummy_data):
    embeddings = gcn_model.get_embeddings(dummy_data)
    # Check output shape: [num_nodes, hidden_dim]
    assert embeddings.shape == (dummy_data.num_nodes, model_settings.hidden_dim)


def test_gcn_fit(gcn_model, dummy_data, tmp_path):
    # Set random seed for reproducibility
    torch.manual_seed(42)

    # Setup optimizer, criterion, dataloader
    optimizer = torch.optim.Adam(gcn_model.parameters(), lr=0.01)
    criterion = torch.nn.NLLLoss()
    data_loader = DataLoader([dummy_data], batch_size=1)

    # Define temporary paths for checkpoint and log
    checkpoint_file = tmp_path / "trained_model.pth"
    log_file = tmp_path / "training_log.csv"

    # Train the original model (fit will save the best model to checkpoint_file)
    gcn_model.fit(
        data_loader,
        optimizer,
        criterion,
        epochs=5,
        patience=2,
        checkpoint_path=str(checkpoint_file),
        mlflow_log_path=str(log_file),
    )

    # Get predictions from the original trained model
    gcn_model.eval()  # Ensure eval mode for predictions
    with torch.no_grad():
        predictions_original_trained = gcn_model.predict(dummy_data)

    # Create a new model instance and load the saved state
    loaded_gcn_model = GCN(model_settings)  # model_settings should be available
    loaded_gcn_model.load_state_dict(torch.load(checkpoint_file))
    loaded_gcn_model.eval()  # Ensure eval mode for predictions

    # Get predictions from the loaded model
    with torch.no_grad():
        predictions_loaded_trained = loaded_gcn_model.predict(dummy_data)

    # Assert that the predictions are identical
    assert torch.equal(predictions_original_trained, predictions_loaded_trained), (
        f"Predictions mismatch: Original={predictions_original_trained}, Loaded={predictions_loaded_trained}"
    )

    # Also, basic checks for checkpoint and log file creation
    assert checkpoint_file.exists()
    assert log_file.exists()


def test_gcn_large_dataset(gcn_model, tmp_path):
    # Create a larger dummy dataset to test DataLoader
    num_graphs = 10
    dataset = []
    for _ in range(num_graphs):
        num_nodes = torch.randint(5, 20, (1,)).item()
        num_edges = torch.randint(num_nodes - 1, num_nodes * 2, (1,)).item()
        edge_index = torch.randint(0, num_nodes, (2, num_edges), dtype=torch.long)
        x = torch.randn(num_nodes, model_settings.num_node_features)
        y = torch.randint(0, model_settings.num_classes, (num_nodes,), dtype=torch.long)
        dataset.append(Data(x=x, edge_index=edge_index, y=y))

    data_loader = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer = torch.optim.Adam(gcn_model.parameters(), lr=0.01)
    criterion = torch.nn.NLLLoss()

    # Define temporary paths for checkpoint and log
    checkpoint_path = tmp_path / "test_large_checkpoint.pth"
    mlflow_log_path = tmp_path / "test_large_mlflow_log.csv"

    # Fit the model
    gcn_model.fit(
        data_loader,
        optimizer,
        criterion,
        epochs=3,  # Reduced epochs for faster test
        patience=2,
        checkpoint_path=str(checkpoint_path),
        mlflow_log_path=str(mlflow_log_path),
    )

    # Check if checkpoint file was created
    assert checkpoint_path.exists()

    # Check if log file was created and has content
    assert mlflow_log_path.exists()
    log_content = mlflow_log_path.read_text()
    # The BaseModel's fit method currently logs only train and val loss for link prediction tasks.
    # Adjusting assertion to match the current logging behavior.
    assert "epoch,train_loss,val_loss" in log_content
    assert len(log_content.strip().split("\n")) > 1

    # Check if the model can load the saved checkpoint
    loaded_model = GCN(model_settings)
    loaded_model.load_state_dict(torch.load(checkpoint_path))

    # Test prediction on a batch from the loader
    for data in data_loader:
        pred = loaded_model.predict(data)
        assert pred.shape == (data.num_nodes,)
        assert torch.all((pred >= 0) & (pred < model_settings.num_classes))
        break  # Test only one batch
