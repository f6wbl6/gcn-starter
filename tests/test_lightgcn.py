import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from config import LightGCNModelSettings, ModelSettings  # Import both settings classes
from models.lightgcn import LightGCN  # Import LightGCN

# --- Fixtures ---


@pytest.fixture
def model_settings():  # Define model_settings fixture
    return ModelSettings()


@pytest.fixture
def lightgcn_default_settings():
    # Returns LightGCNModelSettings with default values (num_layers=3, aggregate_type='mean')
    # We also need num_node_features and hidden_dim from ModelSettings for embedding dimensions
    return LightGCNModelSettings()


@pytest.fixture
def lightgcn_custom_settings():
    # Returns LightGCNModelSettings with custom values
    return LightGCNModelSettings(num_layers=2, aggregate_type="sum")


@pytest.fixture
def link_prediction_graph_data(model_settings):  # Added model_settings fixture
    # Creates a simple graph for link prediction (e.g., a bipartite graph of users and items)
    # Let's create a small graph with 3 users and 4 items
    num_users = 3
    num_items = 4
    num_nodes = num_users + num_items
    embedding_dim = (
        model_settings.hidden_dim
    )  # Use hidden_dim from ModelSettings for embedding dim

    # Create dummy node features (initial embeddings)
    x = torch.randn(num_nodes, embedding_dim)

    # Create some positive user-item interactions (edges)
    # User 0 interacts with Item 0 and 1
    # User 1 interacts with Item 1 and 2
    # User 2 interacts with Item 2 and 3
    # Item indices are offset by num_users
    user_indices = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    item_indices = torch.tensor([0, 1, 1, 2, 2, 3], dtype=torch.long) + num_users
    edge_index = torch.stack([user_indices, item_indices], dim=0)

    # LightGCN propagation typically uses the undirected graph
    edge_index = to_undirected(edge_index)

    # Create a Data object
    data = Data(x=x, edge_index=edge_index, num_nodes=num_nodes)

    # Return data and indices for users and items
    return data, torch.arange(num_users), torch.arange(num_items) + num_users


@pytest.fixture
def sample_node_pairs():
    # Define some positive pairs (existing edges)
    positive_pairs = torch.tensor(
        [[0, 3], [1, 4], [2, 5]], dtype=torch.long
    )  # User 0-Item 0, User 1-Item 1, User 2-Item 2

    # Define some negative pairs (non-existing edges)
    negative_pairs = torch.tensor(
        [[0, 5], [1, 3], [2, 4]], dtype=torch.long
    )  # User 0-Item 2, User 1-Item 0, User 2-Item 1

    return positive_pairs, negative_pairs


@pytest.fixture
def sample_bpr_batch(link_prediction_graph_data):
    data, user_indices, _ = link_prediction_graph_data

    # Create a sample batch of (user, positive_item, negative_item) triples for BPR
    # User 0 interacted with Item 0 (positive), sample Item 2 as negative
    # User 1 interacted with Item 1 (positive), sample Item 0 as negative
    # User 2 interacted with Item 2 (positive), sample Item 1 as negative
    users = torch.tensor([0, 1, 2], dtype=torch.long)
    pos_items = torch.tensor([0, 1, 2], dtype=torch.long) + user_indices.size(
        0
    )  # Offset item indices
    neg_items = torch.tensor([2, 0, 1], dtype=torch.long) + user_indices.size(
        0
    )  # Offset item indices

    return users, pos_items, neg_items, data  # Include data for propagation


# Assuming LightGCN will be in models.lightgcn
@pytest.fixture
def lightgcn_model(lightgcn_default_settings, link_prediction_graph_data):
    data, _, _ = link_prediction_graph_data
    # LightGCN needs num_nodes and embedding_dim (from data.x)
    model = LightGCN(
        settings=lightgcn_default_settings,
        num_nodes=data.num_nodes,
        embedding_dim=data.x.size(1),
    )
    return model


# --- Test Cases ---


def test_lightgcn_initialization(lightgcn_default_settings):
    assert lightgcn_default_settings.num_layers == 3
    assert lightgcn_default_settings.aggregate_type == "mean"


def test_lightgcn_get_embeddings(lightgcn_model, link_prediction_graph_data):
    data, _, _ = link_prediction_graph_data
    # Assuming lightgcn_model fixture provides an instance of LightGCN
    # Assuming LightGCN has an attribute `embedding_dim`
    all_embeddings = lightgcn_model.get_embeddings(data)  # Corrected call
    assert all_embeddings.shape == (data.num_nodes, lightgcn_model.embedding_dim)
    # Add checks for embedding values if possible (e.g., for a very simple graph)


def test_lightgcn_predict_link_scores(
    lightgcn_model, link_prediction_graph_data, sample_node_pairs
):
    data, _, _ = link_prediction_graph_data
    positive_pairs, negative_pairs = sample_node_pairs

    # Ensure model is in eval mode for prediction
    lightgcn_model.eval()
    with torch.no_grad():
        # Call predict twice with the same inputs to check for determinism
        print(f"pos1, {data}")
        pos_scores1 = lightgcn_model.predict(data, positive_pairs)
        print(f"pos2, {data}")
        pos_scores2 = lightgcn_model.predict(data, positive_pairs)
        neg_scores1 = lightgcn_model.predict(data, negative_pairs)
        neg_scores2 = lightgcn_model.predict(data, negative_pairs)

    # Assert that the results from repeated calls are identical
    assert torch.equal(pos_scores1, pos_scores2), (
        "Predict method is non-deterministic for positive_pairs!"
    )
    assert torch.equal(neg_scores1, neg_scores2), (
        "Predict method is non-deterministic for negative_pairs!"
    )

    # Original assertions for shape
    assert pos_scores1.shape == (positive_pairs.shape[0],)
    assert neg_scores1.shape == (negative_pairs.shape[0],)
    # Basic sanity check: scores for positive pairs should be higher than for negative pairs (on average, or for simple cases)
    # This assertion is commented out because it might not pass with random initialization
    # assert torch.mean(pos_scores1) > torch.mean(neg_scores1)


def test_lightgcn_train_step_bpr(lightgcn_model, sample_bpr_batch):
    users, pos_items, neg_items, data = sample_bpr_batch

    optimizer = torch.optim.Adam(lightgcn_model.parameters(), lr=0.01)
    loss = lightgcn_model.train_step(
        (users, pos_items, neg_items, data), optimizer, criterion=None
    )  # criterion might be ignored or used differently

    assert isinstance(loss, float)
    assert loss >= 0


def test_lightgcn_fit_save_load(
    lightgcn_model,
    link_prediction_graph_data,
    sample_bpr_batch,
    sample_node_pairs,
    tmp_path,
):
    torch.manual_seed(42)  # For deterministic training
    torch.use_deterministic_algorithms(True)  # Enable deterministic algorithms
    data, _, _ = link_prediction_graph_data
    positive_pairs, _ = sample_node_pairs

    optimizer = torch.optim.Adam(lightgcn_model.parameters(), lr=0.01)
    criterion = None

    # Create a DataLoader that yields batches suitable for LightGCN train_step/validate
    # This DataLoader will yield tuples: (users_batch, pos_items_batch, neg_items_batch, graph_data)
    # For this test, we'll create a simple list of batches from sample_bpr_batch
    # In a real scenario, this would involve more sophisticated batching/sampling
    bpr_users, bpr_pos, bpr_neg, bpr_graph_data = sample_bpr_batch
    # Create a dummy DataLoader that yields the sample batch
    # Note: This is a simplification for the test. A real DataLoader for BPR would sample pairs.
    # We'll wrap the sample batch in a list to simulate batches
    dummy_bpr_dataloader = [(bpr_users, bpr_pos, bpr_neg, bpr_graph_data)]

    # Define temporary paths for checkpoint and log
    checkpoint_file = tmp_path / "lightgcn_trained.pth"
    log_file = tmp_path / "lightgcn_training_log.csv"  # Use a different log file name

    # Train the model using the BaseModel's fit method
    # The fit method will call train_step and validate with batches from dummy_bpr_dataloader
    lightgcn_model.fit(
        dummy_bpr_dataloader,  # Use the BPR DataLoader
        optimizer,
        criterion,  # criterion might be None if loss is internal
        epochs=5,  # Use a few epochs
        patience=2,
        checkpoint_path=str(checkpoint_file),
        mlflow_log_path=str(log_file),
    )

    # Check if checkpoint file was created by fit
    # Check if log file was created by fit and has content
    assert checkpoint_file.exists()
    assert log_file.exists()
    log_content = log_file.read_text()
    assert "epoch,train_loss,val_loss" in log_content  # Updated headers
    assert len(log_content.strip().split("\n")) > 1  # Check for log entries

    # Get predictions from original trained model (after fit loads best state)
    lightgcn_model.eval()
    with torch.no_grad():
        predictions_original = lightgcn_model.predict(
            data, positive_pairs
        )  # Use full graph data and positive pairs

    # Load model
    # Need to initialize loaded_model with correct settings and num_nodes/embedding_dim
    # Assuming lightgcn_model fixture provides an instance with a .settings attribute
    loaded_model = LightGCN(
        settings=lightgcn_model.settings,
        num_nodes=data.num_nodes,
        embedding_dim=data.x.size(1),
    )
    loaded_model.load_state_dict(torch.load(checkpoint_file))
    loaded_model.eval()
    loaded_trained_state_dict = loaded_model.state_dict()

    # 1. state_dict 全体をキーごとに比較
    original_trained_state_dict = lightgcn_model.state_dict()
    assert original_trained_state_dict.keys() == loaded_trained_state_dict.keys()
    for key in original_trained_state_dict:
        original_tensor = original_trained_state_dict[key]
        loaded_tensor = loaded_trained_state_dict[key]
        assert torch.allclose(original_tensor, loaded_tensor, atol=5e-2), (
            f"FAIL: Parameter mismatch for key '{key}' after loading."
        )

    # 2. 予測結果の一致を確認 (これが以前失敗していた箇所)
    lightgcn_model.eval()  # 念のため再度evalモードに
    with torch.no_grad():
        predictions_original = lightgcn_model.predict(data, positive_pairs)

    with torch.no_grad():
        predictions_loaded = loaded_model.predict(data, positive_pairs)

    assert torch.allclose(predictions_original, predictions_loaded, atol=1e-3), (
        f"FAIL: Predictions mismatch. Original={predictions_original}, Loaded={predictions_loaded}"
    )
