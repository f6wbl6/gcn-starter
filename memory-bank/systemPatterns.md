# System Patterns: GCN Starter

## Architecture

-   **Model Definitions (`models/`)**: Contains implementations of different GNN models.
    -   **Base Model (`models/base_model.py::BaseModel`)**: Provides a common base class for GNN models, inheriting from `torch.nn.Module`. Encapsulates the generic training loop logic (`fit` and helper methods like `_train_epoch`, `_validate_epoch`, `_test_epoch`). Defines abstract methods for model-specific logic (`forward`, `train_step`, `validate`, `predict`, `get_embeddings`).
    -   **GCN Model (`models/gcn.py::GCN`)**: Implements the GCN model, inheriting from `BaseModel`. Provides the specific implementation for the abstract methods defined in `BaseModel`. Uses `GCNConv` layers from `torch_geometric.nn`.
-   **Example Script (`main.py`)**: Demonstrates how to initialize and use a GNN model (currently GCN) from the `models/` directory.
-   **Unit Testing (`tests/`)**: Contains unit tests for different modules.
    -   **GCN Tests (`tests/test_gcn.py`)**: Uses `pytest` to test the `models/gcn.py` implementation, including its inherited training capabilities from `BaseModel`.
        -   Employs fixtures (`dummy_data`) for test data generation.
        -   Uses `tmp_path` fixture for temporary file creation during testing (e.g., checkpoints, logs).
-   **Dependency Management**: Uses `uv` and `requirements.txt`.
-   **Code Formatting/Linting**: Uses `ruff`.
-   **Automation**: `.clinerules` file triggers `pytest` and `ruff format` on file changes.

## Key Technical Decisions

-   **PyTorch Geometric**: Chosen as the core library for graph neural network components due to its widespread adoption and comprehensive features.
-   **Standard PyTorch Structure**: Adhering to `nn.Module` and standard training loop patterns for familiarity and compatibility.
-   **Base Model Abstraction**: Introduced `BaseModel` to centralize common training logic and provide a clear interface for implementing different GNN models, balancing code reuse with avoiding excessive abstraction.
-   **CSV Logging**: Simple CSV logging chosen for basic metric tracking, compatible with MLflow's `log_artifact`.
-   **Basic Early Stopping**: Implemented a simple patience-based early stopping mechanism.
-   **`uv` for Dependencies**: Adopted `uv` as requested for package management.
-   **`ruff` for Formatting**: Adopted `ruff` as requested for code formatting.
-   **Test File Naming**: Adopted the `test_${module_name}.py` convention for test files within the `tests/` directory.

## Component Relationships

```mermaid
graph TD
    subgraph models/
        BaseModel[BaseModel Class] --> FIT[fit]
        FIT --> TE[_train_epoch]
        FIT --> VE[_validate_epoch]
        FIT --> TESTE[_test_epoch]
        BaseModel -- Defines Abstract Methods --> GCN[GCN Class]
        GCN --> FWD[forward]
        GCN --> TS[train_step]
        GCN --> VAL[validate]
        GCN --> PRED[predict]
        GCN --> EMB[get_embeddings]
    end

    subgraph tests/
        TestGCN[test_gcn.py] -- Tests --> GCN
        TestGCN -- Uses --> DummyData[dummy_data fixture]
        TestGCN -- Uses --> TmpPath[tmp_path fixture]
    end

    main.py -- Uses --> GCN

    subgraph Dependencies
        PyTorch[PyTorch]
        PyG[PyTorch Geometric]
        Pytest[pytest]
        Ruff[ruff]
        UV[uv]
    end

    models/ -- Depends on --> PyTorch
    models/ -- Depends on --> PyG
    tests/ -- Depends on --> PyTorch
    tests/ -- Depends on --> PyG
    tests/ -- Depends on --> Pytest

    style GCN fill:#f9f,stroke:#333,stroke-width:2px
    style BaseModel fill:#ccf,stroke:#333,stroke-width:2px
```

## Critical Implementation Paths

-   Data loading and batching via `torch_geometric.loader.DataLoader`.
-   Correct implementation of the model-specific `forward` pass and other abstract methods in subclasses of `BaseModel`.
-   Integration of training, validation, testing, prediction, logging, and checkpointing within the `BaseModel::fit` method and its helpers.
-   Ensuring `pytest` tests in the `tests/` directory cover essential functionalities of each model and the base training logic.
