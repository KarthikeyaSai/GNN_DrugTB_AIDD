"""
explain.py
----------
Phase 3: Model Interpretability using Integrated Gradients.
Calculates atom-level importance scores for drug molecules.
"""

import sys
from pathlib import Path
# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
import numpy as np
from rdkit import Chem
from torch_geometric.data import Batch

from src.model import DTIPredictor
from src.dataset import DTIDataset, split_dataset
from data.download import load_davis

class GNNWrapper(nn.Module):
    """
    Wrapper to make GNN compatible with Captum.
    Captum needs a single tensor input to calculate gradients.
    We pass drug.x and fix everything else.
    """
    def __init__(self, model, drug_data, protein_data):
        super().__init__()
        self.model = model
        self.drug_data = drug_data.clone()
        self.protein_data = protein_data.clone()

    def forward(self, drug_x):
        # drug_x shape: [1, num_atoms, 54] or [num_atoms, 54]
        if drug_x.dim() == 3:
            drug_x = drug_x.squeeze(0)

        # Update node features
        self.drug_data.x = drug_x
        
        # Batching: PyG expects Batch objects
        db = Batch.from_data_list([self.drug_data])
        pb = Batch.from_data_list([self.protein_data])
        
        return self.model(db, pb)

def explain_sample(model, sample, device='cpu'):
    model.eval()
    drug_data = sample['drug'].to(device)
    protein_data = sample['protein'].to(device)
    
    # Create wrapper
    wrapper = GNNWrapper(model, drug_data, protein_data).to(device)
    ig = IntegratedGradients(wrapper)
    
    # Baseline: Zero features for atoms
    # (Captum will interpolate between zero and actual features)
    baseline = torch.zeros_like(drug_data.x).to(device)
    
    # Attribution
    # We pass [1, num_atoms, 54] because Captum expects a batch dimension
    input_tensor = drug_data.x.unsqueeze(0).requires_grad_()
    baseline_tensor = baseline.unsqueeze(0)
    
    attributions = ig.attribute(
        input_tensor, 
        baselines=baseline_tensor, 
        internal_batch_size=1,
        n_steps=50  # Number of interpolation steps
    )
    
    # Squeeze out the batch dim: [num_atoms, 54]
    attributions = attributions.squeeze(0) 
    
    # Aggregate: sum across features per atom to get one score per atom
    atom_scores = attributions.sum(dim=1).detach().cpu().numpy()
    
    return atom_scores

def main():
    # Force CPU for stability on Mac if needed, but let's try auto first
    device = torch.device('cpu')
    if torch.backends.mps.is_available():
        # Captum/Gradients can sometimes be flaky on MPS, but let's see
        # device = torch.device('mps')
        pass 
    
    print(f"Using device: {device}")
    
    # 1. Load Model
    if not Path("best_model.pt").exists():
        print("Error: best_model.pt not found. Please run training first.")
        return

    print("Loading model...")
    model = DTIPredictor().to(device)
    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    model.eval()
    
    # 2. Load Data
    print("Loading data...")
    df = load_davis()
    _, _, test_df = split_dataset(df)
    
    # Pick samples with high predicted affinity or interesting cases
    # For now, just take first 3 from test set
    test_subset = test_df.head(3)
    test_set = DTIDataset(test_subset)
    
    print(f"\n{'='*60}")
    print(f"{'Phase 3: Integrated Gradients Attribution':^60}")
    print(f"{'='*60}\n")

    for i in range(len(test_set)):
        sample = test_set[i]
        smiles = sample['smiles']
        actual_pkd = sample['affinity']
        
        # Prediction
        with torch.no_grad():
            db = Batch.from_data_list([sample['drug'].to(device)])
            pb = Batch.from_data_list([sample['protein'].to(device)])
            pred_pkd = model(db, pb).item()

        print(f"Drug {i+1}: {smiles[:50]}...")
        print(f"  Actual pKd: {actual_pkd:.4f}")
        print(f"  Predicted:  {pred_pkd:.4f}")
        
        print("  Calculating attributions...")
        scores = explain_sample(model, sample, device=device)
        
        mol = Chem.MolFromSmiles(smiles)
        atoms = mol.GetAtoms()
        
        print("  Top 5 Contributing Atoms:")
        atom_info = []
        for idx, atom in enumerate(atoms):
            symbol = atom.GetSymbol()
            score = scores[idx]
            atom_info.append((idx, symbol, score))
            
        # Sort by absolute contribution
        atom_info.sort(key=lambda x: abs(x[2]), reverse=True)
        
        for idx, symbol, score in atom_info[:5]:
            direction = "INCREASES" if score > 0 else "DECREASES"
            print(f"    Atom {idx:2d} ({symbol:2s}): {score:+.6f} ({direction} affinity)")
        print("-" * 40)

    print("\n✓ Phase 3 complete — atom importance scores calculated!")

if __name__ == "__main__":
    main()
