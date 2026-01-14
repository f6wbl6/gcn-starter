from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    checkpoint_dir: Path = Path("checkpoints")
    log_dir: Path = Path("logs")


class ModelSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )
    num_node_features: int = 16  # Default value, adjust as needed
    num_classes: int = 2  # Default value, adjust as needed
    hidden_dim: int = 16  # Default hidden dimension


class LightGCNModelSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )
    num_layers: int = 3
    aggregate_type: str = "mean"  # Options: "mean", "sum", "concat"
    # hidden_dim will be inherited or taken from ModelSettings if needed for embedding dim
    # num_node_features will be used for initial embeddings from data.x


class LightGCNPlusPlusModelSettings(BaseSettings):
    """
    Settings for LightGCN++ model.

    LightGCN++ improves upon LightGCN by addressing inflexibility and inconsistency
    issues through:
    - Flexible embedding norm scaling
    - Consistent neighbor weighting controlled by beta parameter
    - Layer-wise pooling adjustment controlled by alpha and gamma parameters

    Reference: "Revisiting LightGCN: Unexpected Inflexibility, Inconsistency,
    and A Remedy Towards Improved Recommendation" (RecSys 2024)
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )
    num_layers: int = 2  # LightGCN++ typically uses K=2 layers
    alpha: float = 0.6  # Weight for initial embeddings in pooling (0.4-0.6)
    beta: float = -0.1  # Neighbor weighting exponent (-0.1 to 0.1)
    gamma: float = 0.2  # Layer-wise adjustment parameter (0.0-0.4)
    l2_reg: float = 0.001  # L2 regularization strength
    normalize_embeddings: bool = True  # Whether to normalize embeddings before propagation


settings = Settings()
model_settings = ModelSettings()
lightgcn_model_settings = LightGCNModelSettings()
lightgcn_plusplus_model_settings = LightGCNPlusPlusModelSettings()

# Ensure directories exist
settings.checkpoint_dir.mkdir(parents=True, exist_ok=True)
settings.log_dir.mkdir(parents=True, exist_ok=True)
