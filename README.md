# 🧪 GNN Drug-Target Binding Affinity Prediction

A deep learning project using **Graph Attention Networks (GAT)** to predict the binding affinity ($pK_d$) between drug molecules and protein targets. The project features interpretability through **Integrated Gradients**, highlighting which atoms in a drug molecule contribute most to the predicted binding strength.

---

## 🚀 Getting Started

Follow these steps to set up and run the project on a new computer (macOS/Linux/Windows).

### 1. Prerequisites
- **Python 3.9 to 3.12** installed on your system.
- **Git** (optional, for cloning).

### 2. Setup the Environment

Open your terminal and navigate to the project folder:

```bash
cd gnn_dti
```

Create and activate a virtual environment:

```bash
# Create the environment
python3 -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

### 3. Install Dependencies

Upgrade pip and install the required libraries:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*Note: If you are on an M1/M2/M3 Mac and encounter errors with `torch-scatter` or `torch-sparse`, they have been removed from `requirements.txt` to ensure compatibility. The project will use functional fallbacks automatically.*

### 4. Run the Data Pipeline (Phase 1)

Before training the model, you must download and process the Davis dataset:

```bash
# Step A: Download the dataset
python data/download.py

# Step B: Test the graph construction and data loading
python src/dataset.py
```

If you see `✓ Phase 1 complete — data pipeline working!`, you are ready to proceed.

---

## 📂 Project Structure

- `data/`: Data acquisition scripts and raw/processed data storage (ignored by git).
- `src/`: Source code for the model, encoders, and training loops.
  - `drug_graph.py`: Converts drug SMILES to molecular graphs.
  - `protein_encoder.py`: Converts protein sequences to residue graphs.
  - `dataset.py`: PyTorch Dataset and DataLoader implementation.
- `requirements.txt`: List of Python dependencies.
- `PHASE_1.md`: Technical report of the data pipeline progress.
- `.gitignore`: Ensures large data and environment files are not tracked.

---

## 🛠 Tech Stack
- **PyTorch & PyTorch Geometric**: For Graph Neural Network implementation.
- **RDKit**: For cheminformatics and molecular graph processing.
- **PyTDC**: For reliable access to the Davis dataset.
- **Captum**: For model interpretability (Integrated Gradients).

---

## 📈 Roadmap
- [x] **Phase 1**: Data Pipeline & Graph Encoding.
- [x] **Phase 2**: GAT Model Architecture & Training.
- [x] **Phase 3**: Interpretability with Integrated Gradients.
- [x] **Phase 4**: Saliency Visualization (Heatmaps).
- [ ] **Phase 5**: Validation & Benchmarking.
