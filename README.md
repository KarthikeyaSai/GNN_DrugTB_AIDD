# 🧪 GNN Drug-Target Binding Affinity Prediction

A deep learning project using **Graph Attention Networks (GAT)** to predict the binding affinity ($pK_d$) between drug molecules and protein targets. The project features interpretability through **Integrated Gradients**, highlighting which atoms in a drug molecule contribute most to the predicted binding strength.

---

## 🚀 Getting Started

Follow these steps to set up and run the project on your local machine.

### 1. Prerequisites
- **Python 3.9 to 3.12** installed on your system.
- **Git** for cloning the repository.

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
source venv/bin/activate
```

### 3. Install Dependencies

Install all required libraries with a single command:

```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline

The project is already equipped with a trained model (`best_model.pt`). You can run the following stages immediately:

**A. Generate Performance Metrics & Plots**
```bash
python src/evaluate_plots.py
```

**B. Generate Molecular Saliency Heatmaps**
```bash
python src/visualize.py
```

**C. Execute Cross-Dataset Validation (BindingDB)**
```bash
python src/pdbbind_validate.py
```

---

## 📂 Project Structure

- `src/`: Core implementation logic.
  - `model.py`: Dual-branch GAT architecture.
  - `explain.py`: Integrated Gradients implementation.
  - `visualize.py`: Saliency heatmap generator.
  - `pdbbind_validate.py`: External benchmarking script.
  - `evaluate_plots.py`: Performance visualization engine.
- `reports/figures/`: Generated plots and heatmaps.
- `data/`: Data scripts (raw data is git-ignored).
- `best_model.pt`: The trained weights for the GAT-DTI model.

---

## 🛠 Tech Stack
- **PyTorch & PyTorch Geometric**: Deep learning framework.
- **RDKit**: Cheminformatics and 2D/3D molecular processing.
- **Captum**: Model interpretability via attribution.
- **PyTDC**: Therapeutics Data Commons interface.

---

## 📈 Roadmap
- [x] **Phase 1**: Data Pipeline & Graph Encoding.
- [x] **Phase 2**: GAT Model Architecture & Training.
- [x] **Phase 3**: Interpretability with Integrated Gradients.
- [x] **Phase 4**: Saliency Visualization (Heatmaps).
- [x] **Phase 5**: Validation & Benchmarking.
