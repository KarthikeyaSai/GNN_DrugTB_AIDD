"""
train.py
--------
Training loop for the DTI model.
"""

import sys
from pathlib import Path
# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

from src.dataset import DTIDataset, split_dataset, collate_fn
from data.download import load_davis
from src.model import DTIPredictor

# ── Hyperparameters ──────────────────────────────────────────────────────────
BATCH_SIZE = 16
LR = 0.0005
EPOCHS = 20
FORCE_CPU = True  # Set to True to prevent OOM/Killed errors on Mac RAM

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if not FORCE_CPU and torch.backends.mps.is_available():
    DEVICE = torch.device('mps')

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="Training"):
        drug = batch['drug'].to(DEVICE)
        protein = batch['protein'].to(DEVICE)
        target = batch['affinity'].to(DEVICE)
        
        optimizer.zero_grad()
        output = model(drug, protein)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    for batch in loader:
        drug = batch['drug'].to(DEVICE)
        protein = batch['protein'].to(DEVICE)
        target = batch['affinity'].to(DEVICE)
        
        output = model(drug, protein)
        loss = criterion(output, target)
        total_loss += loss.item()
        
        all_preds.append(output.cpu().numpy())
        all_targets.append(target.cpu().numpy())
        
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    
    rmse = mean_squared_error(all_targets, all_preds, squared=False)
    pearson = pearsonr(all_targets, all_preds)[0]
    
    return total_loss / len(loader), rmse, pearson

def main():
    print(f"Using device: {DEVICE}")
    
    # 1. Load Data
    print("Loading data...")
    df = load_davis()
    train_df, val_df, test_df = split_dataset(df)
    
    print("Building datasets...")
    train_set = DTIDataset(train_df)
    val_set = DTIDataset(val_df)
    test_set = DTIDataset(test_df)
    
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    
    # 2. Setup Model
    model = DTIPredictor().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    # 3. Training Loop
    best_val_rmse = float('inf')
    history = []
    
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_rmse, val_pearson = evaluate(model, val_loader, criterion)
        
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | RMSE: {val_rmse:.4f} | Pearson: {val_pearson:.4f}")
        
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_rmse': val_rmse,
            'val_pearson': val_pearson
        })
        
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(model.state_dict(), "best_model.pt")
            print("  ★ Model saved!")

    # Save history
    pd.DataFrame(history).to_csv("train_history.csv", index=False)
    print("Training history saved to train_history.csv")

    # 4. Final Test
    print("\n--- Final Test Evaluation ---")
    model.load_state_dict(torch.load("best_model.pt"))
    test_loss, test_rmse, test_pearson = evaluate(model, test_loader, criterion)
    print(f"Test RMSE: {test_rmse:.4f} | Test Pearson: {test_pearson:.4f}")

if __name__ == "__main__":
    main()
