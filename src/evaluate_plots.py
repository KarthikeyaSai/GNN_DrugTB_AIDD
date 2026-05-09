"""
evaluate_plots.py
-----------------
Generates key performance visualizations:
1. Predicted vs. Actual Affinity Scatter Plot
2. Residual Error Histogram
3. (Optional) Training Curves if history is available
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
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr

from src.model import DTIPredictor
from src.dataset import DTIDataset, split_dataset, collate_fn
from data.download import load_davis

def get_predictions(model, loader, device):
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
            
    return np.concatenate(all_targets), np.concatenate(all_preds)

def plot_regression(y_true, y_pred, output_path="reports/figures/regression_scatter.png"):
    plt.figure(figsize=(8, 6))
    sns.regplot(x=y_true, y=y_pred, scatter_kws={'alpha':0.4, 'color':'blue'}, line_kws={'color':'red'})
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], '--k', alpha=0.7, label='Ideal (y=x)')
    
    plt.title(f'Predicted vs. Actual Affinity ($pK_d$)\nPearson: {pearsonr(y_true, y_pred)[0]:.4f} | $R^2$: {r2_score(y_true, y_pred):.4f}')
    plt.xlabel('Actual $pK_d$')
    plt.ylabel('Predicted $pK_d$')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def plot_residuals(y_true, y_pred, output_path="reports/figures/residuals_hist.png"):
    residuals = y_pred - y_true
    plt.figure(figsize=(8, 6))
    sns.histplot(residuals, kde=True, color='purple', bins=30)
    plt.axvline(0, color='black', linestyle='--')
    
    plt.title(f'Residual Error Distribution\nMean Error: {np.mean(residuals):.4f} | Std Dev: {np.std(residuals):.4f}')
    plt.xlabel('Error (Predicted - Actual)')
    plt.ylabel('Frequency')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def plot_training_curves(history_path="train_history.csv", output_path="reports/figures/training_curves.png"):
    if not Path(history_path).exists():
        print(f"Skipping training curves: {history_path} not found.")
        return
        
    df = pd.read_csv(history_path)
    fig, ax1 = plt.subplots(figsize=(8, 6))

    color = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (MSE)', color=color)
    ax1.plot(df['epoch'], df['train_loss'], label='Train Loss', color=color, linestyle='--')
    ax1.plot(df['epoch'], df['val_loss'], label='Val Loss', color=color)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('RMSE / Pearson', color=color)
    ax2.plot(df['epoch'], df['val_rmse'], label='Val RMSE', color=color)
    ax2.plot(df['epoch'], df['val_pearson'], label='Val Pearson', color='tab:green')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.legend(loc='upper right')

    plt.title('Training and Validation Progress')
    plt.grid(True, linestyle='--', alpha=0.3)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Using device: {device}")
    
    # 1. Load Model
    if not Path("best_model.pt").exists():
        print("Error: best_model.pt not found. Run training first.")
        return
        
    model = DTIPredictor().to(device)
    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    
    # 2. Load Test Data
    print("Loading test data...")
    df = load_davis()
    _, _, test_df = split_dataset(df)
    test_set = DTIDataset(test_df)
    test_loader = DataLoader(test_set, batch_size=32, collate_fn=collate_fn)
    
    # 3. Generate Predictions
    print("Generating predictions...")
    y_true, y_pred = get_predictions(model, test_loader, device)
    
    # 4. Plot
    print("Generating plots...")
    plot_regression(y_true, y_pred)
    plot_residuals(y_true, y_pred)
    plot_training_curves()
    
    print("\n✓ Evaluation plots generated in reports/figures/")

if __name__ == "__main__":
    main()
