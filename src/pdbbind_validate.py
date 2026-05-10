"""
pdbbind_validate.py
-------------------
Final Phase 5: External validation of the Davis-trained model on BindingDB (as a SOTA benchmark).
"""

import sys
from pathlib import Path
# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from tdc.multi_pred import DTI

from src.model import DTIPredictor
from src.dataset import DTIDataset, collate_fn

def load_bindingdb():
    """Download and process the BindingDB_Kd set via TDC."""
    print("Fetching BindingDB_Kd via TDC...")
    data = DTI(name='BindingDB_Kd', path='data/')
    df = data.get_data()
    
    column_mapping = {
        'Drug': 'smiles',
        'Target': 'sequence',
        'Y': 'affinity'
    }
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
    
    # BindingDB Y is Kd in nM, convert to pKd
    import math
    df['affinity'] = df['affinity'].apply(lambda x: -math.log10(x * 1e-9 + 1e-10))
    
    print(f"BindingDB data ready: {len(df):,} pairs.")
    return df

def run_validation(model, loader, device):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in loader:
            drug = batch['drug'].to(device)
            protein = batch['protein'].to(device)
            target = batch['affinity'].to(device)
            
            output = model(drug, protein)
            all_preds.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())
            
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    pearson = pearsonr(y_true, y_pred)[0]
    return rmse, pearson

def plot_final_comparison(davis_metrics, bdb_metrics, output_path="reports/figures/final_cross_dataset.png"):
    """
    Visual comparison of In-Distribution (Davis) vs Out-of-Distribution (BindingDB).
    """
    data = {
        'Dataset': ['Davis (Train)', 'Davis (Train)', 'BindingDB (Test)', 'BindingDB (Test)'],
        'Metric Type': ['RMSE (lower is better)', 'Pearson (higher is better)', 
                       'RMSE (lower is better)', 'Pearson (higher is better)'],
        'Score': [davis_metrics[0], davis_metrics[1], bdb_metrics[0], bdb_metrics[1]]
    }
    df_plot = pd.DataFrame(data)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Metric Type', y='Score', hue='Dataset', data=df_plot, palette='magma')
    plt.title('Final Project Result: Cross-Dataset Generalization')
    plt.ylim(0, 1.4)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    for p in plt.gca().patches:
        if p.get_height() > 0:
            plt.gca().annotate(f'{p.get_height():.3f}', (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='center', xytext=(0, 9), textcoords='offset points')

    plt.savefig(output_path, dpi=300)
    print(f"Saved: {output_path}")
    plt.close()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Using device: {device}")
    
    # 1. Load Davis-trained Model
    if not Path("best_model.pt").exists():
        print("Error: best_model.pt not found. Run training on Davis first.")
        return
    
    print("Loading Davis-trained model...")
    model = DTIPredictor().to(device)
    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    
    # 2. Load BindingDB
    df_bdb = load_bindingdb()
    # Test on a small subset (e.g., 500 samples)
    df_bdb_test = df_bdb.sample(n=min(500, len(df_bdb)), random_state=42)
    
    print("Building BindingDB graphs...")
    bdb_set = DTIDataset(df_bdb_test)
    bdb_loader = DataLoader(bdb_set, batch_size=32, collate_fn=collate_fn)
    
    # 3. Run Inference
    print("Running Zero-Shot Inference on BindingDB...")
    bdb_rmse, bdb_pearson = run_validation(model, bdb_loader, device)
    
    # 4. Davis Reference
    davis_rmse, davis_pearson = 0.704, 0.527
    
    print(f"\nFinal Results:")
    print(f"  Davis (In-Dist):     RMSE={davis_rmse:.3f}, Pearson={davis_pearson:.3f}")
    print(f"  BindingDB (Out-Dist): RMSE={bdb_rmse:.3f}, Pearson={bdb_pearson:.3f}")
    
    # 5. Visual Result
    plot_final_comparison((davis_rmse, davis_pearson), (bdb_rmse, bdb_pearson))
    
    print("\n✓ Project Phase 5 complete — Final report generated!")

if __name__ == "__main__":
    main()
