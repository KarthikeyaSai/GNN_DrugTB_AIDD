# 🔍 Phase 3: Model Interpretability (Integrated Gradients)

This document outlines the plan for Phase 3, where we "open the black box" of the trained GAT model to understand *why* it predicts high or low binding affinity.

---

## 1. Phase 3 Plan

### Objective
Calculate atom-level importance scores for drug molecules using the **Integrated Gradients** method from the `Captum` library.

### Technical Strategy
Graph Neural Networks (using `torch_geometric.data.Data`) are not natively compatible with standard gradient attribution methods because the inputs are complex objects rather than simple tensors. To solve this, we will use a wrapper.

1. **Model Wrapper**
   - Create a PyTorch `nn.Module` wrapper that takes the target atom feature matrix (`drug.x`) as a direct continuous tensor input.
   - The wrapper will inject this tensor into the pre-loaded protein and graph structures (edges, batch indices) and run the forward pass.
   - This allows `Captum` to calculate gradients directly with respect to the `drug.x` input tensor.

2. **Integrated Gradients (IG) Setup**
   - **Baseline**: A zero-tensor of the same shape as `drug.x`. This represents a "blank" molecule with no features.
   - **Target**: The predicted binding affinity scalar.
   - **Attribution**: Captum will return a matrix of the same shape as `drug.x` (Nodes × Features), representing the gradient attribution across the path from the baseline to the actual input.

3. **Feature Aggregation**
   - Since `drug.x` has 54 features per atom, Captum will return 54 attribution scores per atom.
   - We will sum (or take the L2 norm) of these 54 scores to produce a **single attribution scalar per atom**.
   - Positive score = Atom contributes to stronger binding.
   - Negative score = Atom contributes to weaker binding.

### New Files to Implement
- `src/explain.py`: 
  - Loads the trained `best_model.pt`.
  - Selects a high-affinity sample from the test dataset.
  - Runs the IG wrapper.
  - Prints/Returns the atom-level attribution scores.

### Success Criteria
Phase 3 is complete when `python src/explain.py` successfully executes and outputs a list of attribution scores corresponding to the number of atoms in a chosen drug molecule.

---

## 2. Work Completed in Phase 3
*(This section will be updated once implementation is complete)*