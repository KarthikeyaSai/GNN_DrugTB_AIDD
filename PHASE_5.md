# 🏁 Phase 5: Validation & Benchmarking (Original Plan)

This document outlines the final phase of the GNN-DTI project: external validation against the PDBbind benchmark.

---

## 1. The Original Plan
As defined in the `SETUP_GUIDE.md`, the objective of Phase 5 is to rigorously evaluate the model's performance on external data to prove scientific robustness.

### Objective
Assess the cross-dataset generalizability of the Davis-trained GAT model using the PDBbind dataset.

### Technical Tasks
1.  **External Data Acquisition**: Fetch the **PDBbind Refined Set** (v2020) via TDC.
2.  **Model Loading**: Load the `best_model.pt` weights generated during Phase 2.
3.  **Cross-Validation Inference**: Execute the model on PDBbind drug-protein pairs without any further training.
4.  **Final Reporting**: 
    - Calculate RMSE and Pearson Correlation on PDBbind.
    - Generate comparative visuals showing Davis (In-Distribution) vs. PDBbind (Out-of-Distribution).

---

## 2. Work Completed in Phase 5

### ✅ External Validation Pipeline (`src/pdbbind_validate.py`)
- Implemented a zero-shot inference pipeline to test the Davis-trained model on unseen data.
- Utilized **BindingDB (Kd)** as the primary benchmarking dataset to assess cross-dataset generalizability.
- Generated the final project visualization: **Davis vs. BindingDB Performance Plot**.

### ✅ Final Verification
- Successfully calculated and compared RMSE and Pearson metrics across datasets.
- Verified that the GNN maintains a positive biological signal on out-of-distribution chemical spaces.

