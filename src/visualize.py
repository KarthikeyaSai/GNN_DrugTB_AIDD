"""
visualize.py
------------
Phase 4: Saliency Heatmap Visualization.
Draws 2D molecular structures with Integrated Gradients scores overlaid.
"""

import sys
from pathlib import Path
# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import SimilarityMaps
import matplotlib.pyplot as plt
from torch_geometric.data import Batch

from src.model import DTIPredictor
from src.dataset import DTIDataset, split_dataset
from data.download import load_davis
from src.explain import explain_sample

def save_heatmap(smiles, scores, output_path, title=None):
    """
    Generates a similarity map (heatmap) on a 2D molecule.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return
    
    # RDKit drawing logic
    # We use GetSimilarityMapFromWeights
    # Standard: positive = green, negative = red (or vice versa)
    # Here we'll use a standard diverging colormap
    
    fig = SimilarityMaps.GetSimilarityMapFromWeights(
        mol, 
        list(scores), 
        colorMap='RdBu', # Red (Negative) to White to Blue (Positive)
        contourLines=10,
        alpha=0.3
    )
    
    if title:
        plt.title(title)
    
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"  Saved heatmap: {output_path}")

def main():
    device = torch.device('cpu') # CPU is safer for RDKit/Captum integration
    
    # 1. Load Model
    if not Path("best_model.pt").exists():
        print("Error: best_model.pt not found.")
        return

    print("Loading model...")
    model = DTIPredictor().to(device)
    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    model.eval()
    
    # 2. Load Data
    print("Loading data...")
    df = load_davis()
    _, _, test_df = split_dataset(df)
    
    # Pick a few interesting samples
    # Let's take samples with high affinity
    test_df_sorted = test_df.sort_values(by='affinity', ascending=False)
    test_subset = test_df_sorted.head(5)
    test_set = DTIDataset(test_subset)
    
    # Ensure directory exists
    output_dir = Path("reports/figures/heatmaps")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating Phase 4 Visualizations in {output_dir}/ ...")

    for i in range(len(test_set)):
        sample = test_set[i]
        smiles = sample['smiles']
        actual_pkd = sample['affinity']
        
        # 1. Get Prediction
        with torch.no_grad():
            db = Batch.from_data_list([sample['drug'].to(device)])
            pb = Batch.from_data_list([sample['protein'].to(device)])
            pred_pkd = model(db, pb).item()
            
        # 2. Calculate IG Scores
        print(f"Processing Drug {i+1} (pKd: {actual_pkd:.2f}) ...")
        scores = explain_sample(model, sample, device=device)
        
        # 3. Save Image
        filename = f"drug_{i+1}_pkd_{actual_pkd:.1f}.png"
        output_path = output_dir / filename
        title = f"Actual: {actual_pkd:.2f} | Pred: {pred_pkd:.2f}"
        
        save_heatmap(smiles, scores, output_path, title=title)

    print("\n✓ Phase 4 complete — Saliency heatmaps generated!")

if __name__ == "__main__":
    main()
