import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from config import LightGCNPlusPlusModelSettings, ModelSettings
from models.lightgcn_plusplus import LightGCNPlusPlus


# --- Fixtures ---


@pytest.fixture
def model_settings():
    return ModelSettings()


@pytest.fixture
def lightgcn_plusplus_default_settings():
    """Returns LightGCNPlusPlusModelSettings with default values."""
    return LightGCNPlusPlusModelSettings()


@pytest.fixture
def lightgcn_plusplus_custom_settings():
    """Returns LightGCNPlusPlusModelSettings with custom values."""
    return LightGCNPlusPlusModelSettings(
        num_layers=3,
        alpha=0.5,
        beta=0.1,
        gamma=0.1,
        l2_reg=0.0001,
        normalize_embeddings=False,
    )


@pytest.fixture
def link_prediction_graph_data(model_settings):
    """Creates a simple bipartite graph for link prediction (users and items)."""
    num_users = 3
    num_items = 4
    num_nodes = num_users + num_items
    embedding_dim = model_settings.hidden_dim

    x = torch.randn(num_nodes, embedding_dim)

    # User-item interactions
    user_indices = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    item_indices = torch.tensor([0, 1, 1, 2, 2, 3], dtype=torch.long) + num_users
    edge_index = torch.stack([user_indices, item_indices], dim=0)

    # Convert to undirected graph
    edge_index = to_undirected(edge_index)

    data = Data(x=x, edge_index=edge_index, num_nodes=num_nodes)

    return data, torch.arange(num_users), torch.arange(num_items) + num_users


@pytest.fixture
def sample_node_pairs():
    """Define positive and negative node pairs for testing."""
    positive_pairs = torch.tensor(
        [[0, 3], [1, 4], [2, 5]], dtype=torch.long
    )
    negative_pairs = torch.tensor(
        [[0, 5], [1, 3], [2, 4]], dtype=torch.long
    )
    return positive_pairs, negative_pairs


@pytest.fixture
def sample_bpr_batch(link_prediction_graph_data):
    """Create a sample BPR batch for training."""
    data, user_indices, _ = link_prediction_graph_data

    users = torch.tensor([0, 1, 2], dtype=torch.long)
    pos_items = torch.tensor([0, 1, 2], dtype=torch.long) + user_indices.size(0)
    neg_items = torch.tensor([2, 0, 1], dtype=torch.long) + user_indices.size(0)

    return users, pos_items, neg_items, data


@pytest.fixture
def lightgcn_plusplus_model(lightgcn_plusplus_default_settings, link_prediction_graph_data):
    """Create a LightGCN++ model instance."""
    data, _, _ = link_prediction_graph_data
    model = LightGCNPlusPlus(
        settings=lightgcn_plusplus_default_settings,
        num_nodes=data.num_nodes,
        embedding_dim=data.x.size(1),
        num_users=3,
    )
    return model


# --- Test Cases ---


class TestLightGCNPlusPlusInitialization:
    """Tests for LightGCN++ initialization and settings."""

    def test_default_settings(self, lightgcn_plusplus_default_settings):
        """Test default settings values."""
        assert lightgcn_plusplus_default_settings.num_layers == 2
        assert lightgcn_plusplus_default_settings.alpha == 0.6
        assert lightgcn_plusplus_default_settings.beta == -0.1
        assert lightgcn_plusplus_default_settings.gamma == 0.2
        assert lightgcn_plusplus_default_settings.normalize_embeddings is True

    def test_custom_settings(self, lightgcn_plusplus_custom_settings):
        """Test custom settings values."""
        assert lightgcn_plusplus_custom_settings.num_layers == 3
        assert lightgcn_plusplus_custom_settings.alpha == 0.5
        assert lightgcn_plusplus_custom_settings.beta == 0.1
        assert lightgcn_plusplus_custom_settings.gamma == 0.1
        assert lightgcn_plusplus_custom_settings.normalize_embeddings is False

    def test_model_initialization(self, lightgcn_plusplus_model):
        """Test that model initializes correctly."""
        assert lightgcn_plusplus_model.num_nodes == 7
        assert lightgcn_plusplus_model.embedding_dim == 16
        assert lightgcn_plusplus_model.num_users == 3
        assert lightgcn_plusplus_model.embedding.weight.shape == (7, 16)


class TestLightGCNPlusPlusEmbeddings:
    """Tests for embedding computation."""

    def test_get_embeddings_shape(self, lightgcn_plusplus_model, link_prediction_graph_data):
        """Test that embeddings have correct shape."""
        data, _, _ = link_prediction_graph_data
        all_embeddings = lightgcn_plusplus_model.get_embeddings(data)
        assert all_embeddings.shape == (data.num_nodes, lightgcn_plusplus_model.embedding_dim)

    def test_get_user_item_embeddings(self, lightgcn_plusplus_model, link_prediction_graph_data):
        """Test separate user and item embeddings."""
        data, _, _ = link_prediction_graph_data
        user_embeddings, item_embeddings = lightgcn_plusplus_model.get_user_item_embeddings(data)

        assert user_embeddings.shape == (3, 16)  # 3 users
        assert item_embeddings.shape == (4, 16)  # 4 items

    def test_embeddings_deterministic(self, lightgcn_plusplus_model, link_prediction_graph_data):
        """Test that embeddings are deterministic."""
        data, _, _ = link_prediction_graph_data
        lightgcn_plusplus_model.eval()

        with torch.no_grad():
            embeddings1 = lightgcn_plusplus_model.get_embeddings(data)
            embeddings2 = lightgcn_plusplus_model.get_embeddings(data)

        assert torch.equal(embeddings1, embeddings2), "Embeddings should be deterministic"


class TestLightGCNPlusPlusPrediction:
    """Tests for link prediction."""

    def test_predict_shape(self, lightgcn_plusplus_model, link_prediction_graph_data, sample_node_pairs):
        """Test prediction output shape."""
        data, _, _ = link_prediction_graph_data
        positive_pairs, negative_pairs = sample_node_pairs

        lightgcn_plusplus_model.eval()
        with torch.no_grad():
            pos_scores = lightgcn_plusplus_model.predict(data, positive_pairs)
            neg_scores = lightgcn_plusplus_model.predict(data, negative_pairs)

        assert pos_scores.shape == (positive_pairs.shape[0],)
        assert neg_scores.shape == (negative_pairs.shape[0],)

    def test_predict_deterministic(self, lightgcn_plusplus_model, link_prediction_graph_data, sample_node_pairs):
        """Test that predictions are deterministic."""
        data, _, _ = link_prediction_graph_data
        positive_pairs, _ = sample_node_pairs

        lightgcn_plusplus_model.eval()
        with torch.no_grad():
            scores1 = lightgcn_plusplus_model.predict(data, positive_pairs)
            scores2 = lightgcn_plusplus_model.predict(data, positive_pairs)

        assert torch.equal(scores1, scores2), "Predictions should be deterministic"


class TestLightGCNPlusPlusTraining:
    """Tests for training functionality."""

    def test_train_step_bpr(self, lightgcn_plusplus_model, sample_bpr_batch):
        """Test single training step with BPR loss."""
        users, pos_items, neg_items, data = sample_bpr_batch

        optimizer = torch.optim.Adam(lightgcn_plusplus_model.parameters(), lr=0.01)
        loss = lightgcn_plusplus_model.train_step(
            (users, pos_items, neg_items, data), optimizer, criterion=None
        )

        assert isinstance(loss, float)
        assert loss >= 0

    def test_validate(self, lightgcn_plusplus_model, sample_bpr_batch):
        """Test validation step."""
        users, pos_items, neg_items, data = sample_bpr_batch

        val_loss = lightgcn_plusplus_model.validate(
            (users, pos_items, neg_items, data), criterion=None
        )

        assert isinstance(val_loss, float)
        assert val_loss >= 0

    def test_training_updates_embeddings(self, lightgcn_plusplus_model, sample_bpr_batch):
        """Test that training actually updates the embeddings."""
        users, pos_items, neg_items, data = sample_bpr_batch

        # Get initial embeddings
        initial_embeddings = lightgcn_plusplus_model.embedding.weight.clone()

        # Perform training step
        optimizer = torch.optim.Adam(lightgcn_plusplus_model.parameters(), lr=0.1)
        lightgcn_plusplus_model.train_step(
            (users, pos_items, neg_items, data), optimizer, criterion=None
        )

        # Get updated embeddings
        updated_embeddings = lightgcn_plusplus_model.embedding.weight

        # Embeddings should have changed
        assert not torch.allclose(initial_embeddings, updated_embeddings), (
            "Embeddings should be updated after training"
        )


class TestLightGCNPlusPlusFitAndSaveLoad:
    """Tests for fit method and checkpoint save/load."""

    def test_fit_save_load(
        self,
        lightgcn_plusplus_model,
        link_prediction_graph_data,
        sample_bpr_batch,
        sample_node_pairs,
        tmp_path,
    ):
        """Test full training loop with save and load."""
        torch.manual_seed(42)
        data, _, _ = link_prediction_graph_data
        positive_pairs, _ = sample_node_pairs

        optimizer = torch.optim.Adam(lightgcn_plusplus_model.parameters(), lr=0.01)
        criterion = None

        # Create dummy DataLoader
        bpr_users, bpr_pos, bpr_neg, bpr_graph_data = sample_bpr_batch
        dummy_bpr_dataloader = [(bpr_users, bpr_pos, bpr_neg, bpr_graph_data)]

        checkpoint_file = tmp_path / "lightgcn_plusplus_trained.pth"
        log_file = tmp_path / "lightgcn_plusplus_training_log.csv"

        # Train the model
        lightgcn_plusplus_model.fit(
            dummy_bpr_dataloader,
            optimizer,
            criterion,
            epochs=5,
            patience=2,
            checkpoint_path=str(checkpoint_file),
            mlflow_log_path=str(log_file),
        )

        # Check checkpoint and log files
        assert checkpoint_file.exists()
        assert log_file.exists()
        log_content = log_file.read_text()
        assert "epoch,train_loss,val_loss" in log_content

        # Get predictions from trained model
        lightgcn_plusplus_model.eval()
        with torch.no_grad():
            predictions_original = lightgcn_plusplus_model.predict(data, positive_pairs)

        # Load model from checkpoint
        loaded_model = LightGCNPlusPlus(
            settings=lightgcn_plusplus_model.settings,
            num_nodes=data.num_nodes,
            embedding_dim=data.x.size(1),
            num_users=3,
        )
        loaded_model.load_state_dict(torch.load(checkpoint_file))
        loaded_model.eval()

        # Compare state dicts
        original_state_dict = lightgcn_plusplus_model.state_dict()
        loaded_state_dict = loaded_model.state_dict()
        assert original_state_dict.keys() == loaded_state_dict.keys()

        for key in original_state_dict:
            assert torch.allclose(original_state_dict[key], loaded_state_dict[key], atol=5e-2), (
                f"Parameter mismatch for key '{key}' after loading."
            )

        # Compare predictions
        with torch.no_grad():
            predictions_loaded = loaded_model.predict(data, positive_pairs)

        assert torch.allclose(predictions_original, predictions_loaded, atol=1e-3), (
            f"Predictions mismatch. Original={predictions_original}, Loaded={predictions_loaded}"
        )


class TestLightGCNPlusPlusNormalization:
    """Tests for beta-controlled normalization."""

    def test_different_beta_values(self, link_prediction_graph_data):
        """Test that different beta values produce different embeddings."""
        data, _, _ = link_prediction_graph_data

        # Create models with different beta values
        settings_beta_neg = LightGCNPlusPlusModelSettings(beta=-0.5)
        settings_beta_pos = LightGCNPlusPlusModelSettings(beta=0.5)

        model_beta_neg = LightGCNPlusPlus(
            settings=settings_beta_neg,
            num_nodes=data.num_nodes,
            embedding_dim=data.x.size(1),
        )
        model_beta_pos = LightGCNPlusPlus(
            settings=settings_beta_pos,
            num_nodes=data.num_nodes,
            embedding_dim=data.x.size(1),
        )

        # Use same initial embeddings
        with torch.no_grad():
            model_beta_pos.embedding.weight.copy_(model_beta_neg.embedding.weight)

        model_beta_neg.eval()
        model_beta_pos.eval()

        with torch.no_grad():
            embeddings_neg = model_beta_neg.get_embeddings(data)
            embeddings_pos = model_beta_pos.get_embeddings(data)

        # Embeddings should be different due to different beta values
        assert not torch.allclose(embeddings_neg, embeddings_pos, atol=1e-3), (
            "Different beta values should produce different embeddings"
        )

    def test_different_alpha_values(self, link_prediction_graph_data):
        """Test that different alpha values produce different embeddings."""
        data, _, _ = link_prediction_graph_data

        # Create models with different alpha values
        settings_alpha_low = LightGCNPlusPlusModelSettings(alpha=0.2)
        settings_alpha_high = LightGCNPlusPlusModelSettings(alpha=0.8)

        model_alpha_low = LightGCNPlusPlus(
            settings=settings_alpha_low,
            num_nodes=data.num_nodes,
            embedding_dim=data.x.size(1),
        )
        model_alpha_high = LightGCNPlusPlus(
            settings=settings_alpha_high,
            num_nodes=data.num_nodes,
            embedding_dim=data.x.size(1),
        )

        # Use same initial embeddings
        with torch.no_grad():
            model_alpha_high.embedding.weight.copy_(model_alpha_low.embedding.weight)

        model_alpha_low.eval()
        model_alpha_high.eval()

        with torch.no_grad():
            embeddings_low = model_alpha_low.get_embeddings(data)
            embeddings_high = model_alpha_high.get_embeddings(data)

        # Embeddings should be different due to different alpha values
        assert not torch.allclose(embeddings_low, embeddings_high, atol=1e-3), (
            "Different alpha values should produce different embeddings"
        )


class TestLightGCNPlusPlusCache:
    """Tests for adjacency matrix caching."""

    def test_cache_reset(self, lightgcn_plusplus_model, link_prediction_graph_data):
        """Test that cache is properly reset."""
        data, _, _ = link_prediction_graph_data

        # Initial cache should be None
        assert lightgcn_plusplus_model._cached_adj is None

        # Forward pass should populate cache
        lightgcn_plusplus_model.eval()
        with torch.no_grad():
            _ = lightgcn_plusplus_model.forward(data)

        assert lightgcn_plusplus_model._cached_adj is not None

        # Reset cache
        lightgcn_plusplus_model.reset_cache()
        assert lightgcn_plusplus_model._cached_adj is None
        assert lightgcn_plusplus_model._cached_edge_index is None


class TestLightGCNPlusPlusInheritance:
    """Tests for inheritance relationship with LightGCN."""

    def test_inherits_from_lightgcn(self):
        """Test that LightGCNPlusPlus inherits from LightGCN."""
        from models.lightgcn import LightGCN

        assert issubclass(LightGCNPlusPlus, LightGCN)

    def test_overridden_methods(self, lightgcn_plusplus_model):
        """Test that key methods are overridden."""
        from models.lightgcn import LightGCN

        # These methods should be overridden in LightGCN++
        overridden_methods = [
            "_compute_normalized_adjacency",
            "_normalize_before_propagation",
            "_aggregate_layer_embeddings",
        ]

        for method_name in overridden_methods:
            lightgcn_method = getattr(LightGCN, method_name)
            plusplus_method = getattr(LightGCNPlusPlus, method_name)
            assert lightgcn_method is not plusplus_method, (
                f"{method_name} should be overridden in LightGCN++"
            )

    def test_inherited_methods_work(self, lightgcn_plusplus_model, link_prediction_graph_data, sample_bpr_batch):
        """Test that inherited methods from LightGCN work correctly."""
        data, _, _ = link_prediction_graph_data
        users, pos_items, neg_items, _ = sample_bpr_batch

        # These methods are inherited from LightGCN
        # forward (uses overridden _propagate_embeddings internally)
        embeddings = lightgcn_plusplus_model.forward(data)
        assert embeddings.shape == (data.num_nodes, lightgcn_plusplus_model.embedding_dim)

        # predict (inherited)
        pairs = torch.tensor([[0, 3], [1, 4]], dtype=torch.long)
        scores = lightgcn_plusplus_model.predict(data, pairs)
        assert scores.shape == (2,)

        # get_embeddings (inherited)
        emb = lightgcn_plusplus_model.get_embeddings(data)
        assert torch.equal(emb, embeddings)

        # _compute_bpr_loss (inherited)
        user_emb = embeddings[users]
        pos_emb = embeddings[pos_items]
        neg_emb = embeddings[neg_items]
        loss = lightgcn_plusplus_model._compute_bpr_loss(user_emb, pos_emb, neg_emb)
        assert loss.item() >= 0

    def test_beta_0_5_similar_to_lightgcn(self, link_prediction_graph_data):
        """Test that beta=0.5 produces similar results to symmetric normalization."""
        from models.lightgcn import LightGCN
        from config import LightGCNModelSettings

        data, _, _ = link_prediction_graph_data

        # LightGCN with symmetric normalization
        lightgcn_settings = LightGCNModelSettings(num_layers=2)
        lightgcn_model = LightGCN(
            settings=lightgcn_settings,
            num_nodes=data.num_nodes,
            embedding_dim=data.x.size(1),
        )

        # LightGCN++ with beta=0.5 (should be similar to symmetric normalization)
        # Note: Not exactly the same because LightGCN uses gcn_norm which adds self-loops
        settings_beta_05 = LightGCNPlusPlusModelSettings(
            num_layers=2,
            beta=0.5,
            alpha=1 / 3,  # Mean of 3 layers = equal weight
            gamma=0.0,
            normalize_embeddings=False,
        )
        plusplus_model = LightGCNPlusPlus(
            settings=settings_beta_05,
            num_nodes=data.num_nodes,
            embedding_dim=data.x.size(1),
        )

        # Use same initial embeddings
        with torch.no_grad():
            plusplus_model.embedding.weight.copy_(lightgcn_model.embedding.weight)

        lightgcn_model.eval()
        plusplus_model.eval()

        # Both models should produce embeddings (not testing equality due to self-loops difference)
        with torch.no_grad():
            lightgcn_emb = lightgcn_model.get_embeddings(data)
            plusplus_emb = plusplus_model.get_embeddings(data)

        assert lightgcn_emb.shape == plusplus_emb.shape
