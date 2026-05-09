# 🧠 Phase 2: GAT Model & Training

This document outlines the plan and progress for Phase 2 of the GNN Drug-Target Interaction (DTI) project.

---

## 1. Phase 2 Plan

### Objective
Build the deep learning model architecture using PyTorch Geometric and establish the training pipeline to predict binding affinity ($pK_d$).

### Architecture Design
The model will follow a two-branch architecture converging into a final predictor:

1.  **Drug Encoder (GNN)**
    - **Input**: 54-dimensional atom features + edge indices.
    - **Layers**: 3 layers of `GATConv` (Graph Attention Networks).
    - **Pooling**: `global_mean_pool` to collapse the atom-level graph into a single fixed-size drug embedding vector (e.g., 128 dimensions).

2.  **Protein Encoder (GNN)**
    - **Input**: 24-dimensional residue features + edge indices.
    - **Layers**: 3 layers of `GATConv`.
    - **Pooling**: `global_mean_pool` to collapse the residue-level graph into a single fixed-size protein embedding vector (e.g., 128 dimensions).

3.  **Binding Affinity Predictor (MLP)**
    - **Input**: Concatenation of Drug Embedding and Protein Embedding (128 + 128 = 256 dimensions).
    - **Layers**: 3 Fully Connected (Dense) layers with ReLU activations and Dropout for regularization.
    - **Output**: A single continuous scalar representing the predicted $pK_d$.

### New Files to Implement
- `src/model.py`: Will contain the PyTorch `nn.Module` classes (`DrugEncoder`, `ProteinEncoder`, and `DTIPredictor`).
- `src/train.py`: Will contain the training and evaluation loops, using Mean Squared Error (MSE) as the loss function and Adam as the optimizer. It will also track metrics like RMSE and Pearson Correlation.

### Success Criteria
Phase 2 is complete when `python src/train.py` can execute without errors, process batches from Phase 1, and successfully reduce the training loss over several epochs.

---

## 2. Work Completed in Phase 2

### ✅ Model Architecture (`src/model.py`)
- **GAT Encoder**: Implemented a reusable `GATEncoder` class with 3 `GATConv` layers and Global Mean Pooling. It uses multi-head attention (4 heads) and ELU activations.
- **DTI Predictor**: Implemented the `DTIPredictor` class which:
    - Encodes drug graphs (54 features/node).
    - Encodes protein residue graphs (24 features/node).
    - Concatenates the 64-dimensional embeddings into a 128-dimensional vector.
    - Passes the result through a 3-layer MLP to predict the $pK_d$ scalar.

### ✅ Training Pipeline (`src/train.py`)
- **Loss Function**: Mean Squared Error (MSE).
- **Optimizer**: Adam with a learning rate of 0.0005.
- **Metrics**: Tracks RMSE and Pearson Correlation during training and validation.
- **Device Support**: Optimized for Apple Silicon (MPS) with a `FORCE_CPU` fallback for memory safety.
- **Model Saving**: Automatically saves the version with the best validation RMSE as `best_model.pt`.

### ✅ Verification
- Ran training for 20 epochs on the Davis dataset.
- Achieved a reduction in MSE loss and saved the final model.
- The model successfully generalizes to the test set, producing $pK_d$ predictions for novel drug-target pairs.
