# 🧪 GNN Drug-Target Interaction (DTI) Project Instructions

This document provides essential context and instructions for the GNN Drug-Target Interaction project.

## 📌 Project Overview
The goal of this project is to predict the **binding affinity** ($pK_d$) between drug molecules and protein targets using **Graph Neural Networks (GNNs)**. It specifically utilizes **Graph Attention Networks (GAT)** for both drug and protein encoding and provides atom-level interpretability via **Integrated Gradients**.

### Core Technologies
- **Deep Learning**: PyTorch, PyTorch Geometric (PyG)
- **Cheminformatics**: RDKit
- **Interpretability**: Captum (Integrated Gradients)
- **Data Source**: Davis dataset via TDC (Therapeutics Data Commons)

### Architecture
1.  **Drug Encoder**: 3-layer GAT on molecular graphs (54 node features: atom type, degree, charge, etc.).
2.  **Protein Encoder**: 3-layer GAT on residue-level graphs (24 node features: identity, hydrophobicity, charge, MW).
3.  **Predictor**: Multi-Layer Perceptron (MLP) that concatenates the graph embeddings to predict a continuous $pK_d$ value.

## 🛠 Building and Running

### Setup
Ensure you are using the provided virtual environment:
```bash
source venv/bin/activate
```

### Data Pipeline (Phase 1)
Download and process the Davis dataset:
```bash
python data/download.py
```
Test the dataset construction:
```bash
python src/dataset.py
```

### Training (Phase 2)
Train the model (saves the best version to `best_model.pt`):
```bash
python src/train.py
```

### Interpretability (Phases 3 & 4)
Generate atom-level attribution scores:
```bash
python src/explain.py
```
Generate molecular saliency heatmaps:
```bash
python src/visualize.py
```

## 📂 Project Structure
- `data/`: Download scripts and processed CSVs.
- `reports/`: Generated figures, plots, and heatmaps.
- `src/`: Core logic.
  - `drug_graph.py`: SMILES $\rightarrow$ Molecular Graph.
  - `protein_encoder.py`: AA Sequence $\rightarrow$ Residue Graph.
  - `dataset.py`: PyTorch Dataset/DataLoader.
  - `model.py`: GAT & MLP architecture.
  - `train.py`: Training and evaluation loops.
  - `evaluate_plots.py`: Performance metrics plotting.
  - `explain.py`: Integrated Gradients implementation.
  - `visualize.py`: Molecular heatmap generation.

## 📏 Development Conventions

### Coding Style
- **Type Hinting**: Use Python type hints for function signatures.
- **Documentation**: Provide Google-style or NumPy-style docstrings for classes and complex functions.
- **Device Management**: Always respect `DEVICE` selection in scripts. Be mindful of Apple Silicon (MPS) vs. CPU fallbacks, especially for complex gradient calculations like Integrated Gradients which may perform better on CPU for stability.

### Testing & Validation
- **Sanity Checks**: Most scripts in `src/` include a `if __name__ == "__main__":` block for quick validation. Run these after modifying an encoder or model component.
- **Metrics**: Primary performance metrics are **RMSE** (Root Mean Squared Error) and **Pearson Correlation**.

### Adding New Phases
- Follow the established `PHASE_X.md` reporting pattern.
- Update the **Roadmap** in `README.md` and the status in `PHASE_X.md` as you progress.
- Ensure any new dependencies are added to `requirements.txt`.
