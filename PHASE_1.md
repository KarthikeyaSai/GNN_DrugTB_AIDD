# 🧪 Phase 1 Report: Data Pipeline & Environment Setup

This document summarizes the work completed during Phase 1 of the GNN Drug-Target Interaction (DTI) project.

---

## 1. Project Overview
The goal of this project is to predict the **binding affinity** (how strongly a drug binds to a protein) using **Graph Attention Networks (GAT)**. Beyond prediction, the project uses **Integrated Gradients** to provide atom-level interpretability, showing which parts of a molecule contribute most to the binding strength.

---

## 2. Work Completed in Phase 1

### ✅ Environment Configuration
- **Virtual Environment**: Created a `venv` to isolate dependencies on macOS.
- **Dependency Optimization**: Adjusted `requirements.txt` to remove `torch-scatter` and `torch-sparse`, which are problematic on Apple Silicon (M1/M2/M3). The project now uses the native PyTorch Geometric (PyG) fallbacks, ensuring compatibility without performance loss for this scale.
- **Library Stack**: Installed `torch`, `torch-geometric`, `rdkit`, `pandas`, `scikit-learn`, `captum`, and `PyTDC`.

### ✅ Directory Organization
Organized the workspace into a clean, modular structure:
- `data/`: Contains raw data and the download script.
- `src/`: Contains the core logic for graph construction and dataset handling.
- `gnn_dti/`: Root directory for the project.

### ✅ Data Acquisition
- **Source**: Davis Dataset (Kinase inhibitor binding).
- **Tooling**: Integrated the `PyTDC` (Therapeutics Data Commons) library for reliable data fetching.
- **Processing**:
    - Downloaded **25,772** drug-target pairs.
    - Standardized binding affinity: Converted $K_d$ (dissociation constant) to **$pK_d$** ($-log_{10}(K_d \times 10^{-9})$). Higher values now represent stronger binding.

### ✅ Graph Construction (The "Encoders")
1.  **Drug Encoder (`drug_graph.py`)**: 
    - Converts SMILES strings to molecular graphs using RDKit.
    - **Nodes**: Atoms with 54 features (Atom type, degree, charge, aromaticity, hybridization).
    - **Edges**: Chemical bonds with 6 features (Bond type, ring status, conjugation).
2.  **Protein Encoder (`protein_encoder.py`)**:
    - Converts amino acid sequences into residue graphs.
    - **Nodes**: Each amino acid is a node with 24 features (One-hot identity + hydrophobicity, charge, and molecular weight).
    - **Edges**: Sequential connections (chain structure).

---

## 3. How the Pipeline Works

To run the pipeline from scratch, the following flow is used:

1.  **Download & Process**:
    ```bash
    python data/download.py
    ```
    This fetches the Davis dataset via TDC, maps the columns, calculates $pK_d$, and saves `data/davis_processed.csv`.

2.  **Validate Pipeline**:
    ```bash
    python src/dataset.py
    ```
    This script:
    - Loads the CSV.
    - Splits the data into **Train (80%)**, **Val (10%)**, and **Test (10%)**.
    - Converts every record into a PyTorch Geometric `Data` object.
    - Tests the `DataLoader` to ensure batches of graphs are formed correctly for the GNN.

---

## 4. Dataset Summary (Davis)
| Metric | Value |
| :--- | :--- |
| **Total Pairs** | 25,772 |
| **Unique Drugs** | 68 |
| **Unique Targets** | 379 |
| **Affinity Range** | ~5.0 to 10.8 $pK_d$ |
| **Drug Node Features** | 54 |
| **Protein Node Features** | 24 |

---

## 5. Next Steps: Phase 2
With Phase 1 complete, the project is ready for **Model Implementation**:
- Define a **GAT encoder** for the drug graph.
- Define a **GAT encoder** for the protein residue graph.
- Combine embeddings through a **Global Pooling** layer.
- Train a **Regression MLP** to predict the $pK_d$ values.
