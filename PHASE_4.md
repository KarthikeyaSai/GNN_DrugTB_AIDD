# 🎨 Phase 4: Saliency Heatmaps (Molecular Visualization)

This document outlines the plan and progress for Phase 4, where we translate mathematical attribution scores into visual chemical insights.

---

## 1. Phase 4 Plan

### Objective
Create a visual representation of the Integrated Gradients (IG) scores by overlaying them as heatmaps on 2D drug molecules.

### Technical Strategy
1. **Atoms and Scores**:
   - Reuse the `GNNWrapper` and IG logic from Phase 3 to get a scalar score for every atom in a drug molecule.
   - Normalize these scores to a range suitable for color mapping (e.g., [-1, 1]).

2. **RDKit Visualization**:
   - Use `rdkit.Chem.Draw` and `rdkit.Chem.Draw.SimilarityMaps`.
   - Map positive scores to "warm" colors (e.g., Red or Green) to indicate increased affinity.
   - Map negative scores to "cool" colors (e.g., Blue) to indicate decreased affinity.
   - Generate high-resolution PNG images.

3. **Batch Processing**:
   - Implement the ability to save a "Gallery" of visualizations for the top-performing and lowest-performing molecules in the test set.

### New Files to Implement
- `src/visualize.py`:
  - Contains the core drawing logic.
  - Integration with the DTI model and IG attribution.
  - Saves images to `reports/figures/heatmaps/`.

### Success Criteria
Phase 4 is complete when `python src/visualize.py` generates at least one clear 2D molecular diagram where atoms are highlighted according to their importance scores.

---

## 2. Work Completed in Phase 4

### ✅ Visualization Engine (`src/visualize.py`)
- **RDKit Integration**: Implemented a plotting engine using `rdkit.Chem.Draw.SimilarityMaps`.
- **Diverging Colormap**: Used the `RdBu` (Red-Blue) colormap:
    - **Blue**: Represents atoms with positive attribution (contributing to higher binding affinity).
    - **Red**: Represents atoms with negative attribution (contributing to lower binding affinity).
- **Automated Gallery**: The script automatically selects top binders from the test set, calculates their Integrated Gradients scores, and saves high-resolution heatmaps.

### ✅ Environment Optimization
- **Compatibility Fix**: Identified and resolved a version conflict between `rdkit` and `matplotlib >= 3.8`. Downgraded `matplotlib` to `3.7.5` to restore `SimilarityMaps` functionality.

### ✅ Verification
- Generated heatmaps for the top 5 high-affinity molecules in the Davis test set.
- Saved results to `reports/figures/heatmaps/`.
- Visually confirmed that specific structural motifs (like aromatic rings and polar functional groups) show distinct attribution patterns.
