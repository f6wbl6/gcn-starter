# Progress: GCN Starter

## Current Status

-   GCN model implementation refactored into `models/gcn.py`.
-   A `BaseModel` class has been created in `models/base_model.py` to house shared training logic.
-   The GCN model now inherits from `BaseModel`.
-   Unit tests for the GCN model have been moved to `tests/test_gcn.py` and updated to reflect the new model location.
-   The example script in `main.py` has been updated to import GCN from its new location.
-   The Memory Bank documentation has been updated to reflect the new file structure and architecture.
-   All core Memory Bank files have been initialized and updated.
-   Project dependencies are managed using `uv` and `pyproject.toml`.
-   Code formatting is enforced by `ruff`.
-   Automation via `.clinerules` ensures tests and formatting run on file changes.
-   Model parameters are configurable via `pydantic-settings`.

## What Works

-   GCN model definition and forward pass (now in `models/gcn.py`).
-   Shared training loop (`fit`) with batching, early stopping, checkpointing, and logging (now in `models/base_model.py`).
-   Prediction using the `predict` method (now in `models/gcn.py`).
-   Unit tests verifying model components and training process (now in `tests/test_gcn.py`).
-   Dependency management with `uv`.
-   Automated code formatting and testing via `.clinerules`.
-   Model parameter configuration using `pydantic-settings`.
-   The project structure is now better organized for adding new GNN models.

## What's Left to Build

-   Implement the LightGCN model in `models/lightgcn.py`.
-   Create unit tests for the LightGCN model in `tests/test_lightgcn.py`.
-   Update the example script in `main.py` to potentially demonstrate using LightGCN or allow switching between models.
-   Potential improvements (carried over from previous status):
    -   More sophisticated validation/testing strategy in `fit` (e.g., using separate validation/test datasets/DataLoaders instead of reusing the training loader).
    -   Addressing the `PytestReturnNotNoneWarning` in `test_gcn_large_dataset` (if it still exists).
    -   More detailed README examples.
    -   Integration with a more robust experiment tracking system (e.g., MLflow server instead of just CSV).

## Known Issues

-   `test_gcn_large_dataset` returns the generated `Data` object, causing a `PytestReturnNotNoneWarning` (if it still exists). This doesn't affect test correctness but should be fixed for future pytest compatibility.
-   Validation and testing within the `fit` loop currently reuse the training `DataLoader`. This is not ideal for realistic model evaluation and should ideally use separate datasets/loaders.

## Evolution of Decisions

-   Initially used `pip` for dependencies, switched to `uv` as per `.clinerules`.
-   Initially used `print` for logging, switched to the `logging` module.
-   Refactored the `test` method into the `predict` method for clarity and removed redundancy.
-   Refactored the `fit` method to separate epoch-level logic (`_train_epoch`, `_validate_epoch`, `_test_epoch`).
-   Introduced `.clinerules` for automated testing and formatting.
-   Initialized the Memory Bank system.
-   Separated settings into `Settings` and `ModelSettings` for better organization.
-   Refactored GCN implementation into `models/gcn.py` and introduced `models/base_model.py` for shared training logic.
-   Refactored unit tests into the `tests/` directory, following the `test_${module_name}.py` naming convention.
