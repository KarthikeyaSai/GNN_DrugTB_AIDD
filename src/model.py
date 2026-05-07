"""
model.py
--------
Defines the GNN architecture for Drug-Target Interaction prediction.
Uses two GAT branches (Drug, Protein) and an MLP predictor.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool

class GATEncoder(nn.Module):
    """
    Standard GAT branch used for both Drug and Protein encoding.
    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=3, heads=4, dropout=0.2):
        super(GATEncoder, self).__init__()
        self.layers = nn.ModuleList()
        self.dropout = dropout

        # First layer
        self.layers.append(GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout))
        
        # Intermediate layers
        for _ in range(num_layers - 2):
            self.layers.append(GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout))
            
        # Final layer (reduce heads)
        self.layers.append(GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout))

    def forward(self, x, edge_index, batch):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Global Pooling to get a single vector per graph in the batch
        x = global_mean_pool(x, batch)
        return x

class DTIPredictor(nn.Module):
    """
    The full DTI model: Drug GAT + Protein GAT + MLP.
    """
    def __init__(self, drug_in_dim=54, protein_in_dim=24, hidden_dim=64, dropout=0.2):
        super(DTIPredictor, self).__init__()
        
        # 1. Drug Branch
        self.drug_encoder = GATEncoder(drug_in_dim, hidden_dim, hidden_dim)
        
        # 2. Protein Branch
        self.protein_encoder = GATEncoder(protein_in_dim, hidden_dim, hidden_dim)
        
        # 3. Predictor MLP
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1) # Output: affinity (pKd)
        )

    def forward(self, drug_data, protein_data):
        # Extract drug embedding
        v_d = self.drug_encoder(drug_data.x, drug_data.edge_index, drug_data.batch)
        
        # Extract protein embedding
        v_p = self.protein_encoder(protein_data.x, protein_data.edge_index, protein_data.batch)
        
        # Concatenate and Predict
        combined = torch.cat([v_d, v_p], dim=1)
        out = self.mlp(combined)
        return out.squeeze(-1)

if __name__ == "__main__":
    # Quick sanity check with dummy data
    from torch_geometric.data import Data, Batch
    
    model = DTIPredictor()
    print(model)
    
    # Dummy drug (2 nodes, 54 feats)
    d = Data(x=torch.randn(2, 54), edge_index=torch.tensor([[0,1],[1,0]]))
    # Dummy protein (3 nodes, 24 feats)
    p = Data(x=torch.randn(3, 24), edge_index=torch.tensor([[0,1,1,2],[1,0,2,1]]))
    
    db = Batch.from_data_list([d, d])
    pb = Batch.from_data_list([p, p])
    
    out = model(db, pb)
    print(f"\nOutput shape: {out.shape}") # Should be [2]
