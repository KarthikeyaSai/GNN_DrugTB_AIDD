"""
dataset.py
----------
DTIDataset: a PyTorch Dataset that returns (drug_graph, protein_graph, affinity)
tuples for each drug-protein pair in the Davis dataset.

Usage
-----
    from data.download import load_davis
    from src.dataset import DTIDataset, split_dataset

    df = load_davis()
    train_df, val_df, test_df = split_dataset(df)

    train_set = DTIDataset(train_df)
    sample = train_set[0]
    print(sample['drug'].x.shape, sample['protein'].x.shape, sample['affinity'])
"""

import torch
import pandas as pd
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from typing import Tuple, Optional

try:
    from src.drug_graph import smiles_to_graph
    from src.protein_encoder import sequence_to_graph
except ImportError:
    from drug_graph import smiles_to_graph
    from protein_encoder import sequence_to_graph

class DTIDataset(Dataset):
    """
    Dataset for Drug-Target Interaction prediction.

    Each item is a dict:
        {
            'drug'    : torch_geometric.data.Data  (molecular graph)
            'protein' : torch_geometric.data.Data  (sequence graph)
            'affinity': float                       (pKd)
            'smiles'  : str
            'sequence': str
        }

    Pre-processes and caches all graphs in memory on initialisation so
    that training loops are fast (no RDKit calls at batch time).
    """

    def __init__(self, df: pd.DataFrame, verbose: bool = True):
        """
        Parameters
        ----------
        df : pd.DataFrame
            Must have columns: smiles, sequence, affinity
        verbose : bool
            Show a tqdm progress bar during pre-processing.
        """
        self.records = []
        skipped = 0

        iterator = tqdm(df.iterrows(), total=len(df), desc="Building graphs",
                        disable=not verbose)

        for _, row in iterator:
            drug_graph    = smiles_to_graph(row["smiles"])
            protein_graph = sequence_to_graph(row["sequence"])

            if drug_graph is None or protein_graph is None:
                skipped += 1
                continue

            self.records.append({
                "drug":     drug_graph,
                "protein":  protein_graph,
                "affinity": float(row["affinity"]),
                "smiles":   row["smiles"],
                "sequence": row["sequence"],
            })

        if verbose:
            print(f"  Dataset built: {len(self.records):,} valid pairs "
                  f"({skipped} skipped due to invalid SMILES/sequences).")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


# ── Collate function for DataLoader ──────────────────────────────────────────

def collate_fn(batch: list) -> dict:
    """
    Custom collate: batch the drug graphs and protein graphs separately
    using PyG's Batch, and stack the affinity labels into a tensor.
    """
    drug_graphs    = [item["drug"]    for item in batch]
    protein_graphs = [item["protein"] for item in batch]
    affinities     = [item["affinity"] for item in batch]

    return {
        "drug":     Batch.from_data_list(drug_graphs),
        "protein":  Batch.from_data_list(protein_graphs),
        "affinity": torch.tensor(affinities, dtype=torch.float),
        "smiles":   [item["smiles"]   for item in batch],
        "sequence": [item["sequence"] for item in batch],
    }


# ── Train / Val / Test split ──────────────────────────────────────────────────

def split_dataset(
    df: pd.DataFrame,
    val_size: float = 0.1,
    test_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the Davis dataframe into train / val / test sets.

    Default split: 80 % train | 10 % val | 10 % test
    Uses stratified splitting on rounded pKd bins so each split has a
    similar affinity distribution.

    Returns
    -------
    train_df, val_df, test_df
    """
    # Bin affinities for stratified split (avoids all high-affinity
    # examples landing in test)
    df = df.copy()
    df["_bin"] = pd.cut(df["affinity"], bins=10, labels=False)

    # Use stratified split if every bin has ≥2 members; else fall back to random
    bin_counts = df["_bin"].value_counts()
    use_stratify = (bin_counts >= 2).all()

    train_df, temp_df = train_test_split(
        df, test_size=val_size + test_size,
        stratify=df["_bin"] if use_stratify else None,
        random_state=random_state
    )
    temp_bin_counts = temp_df["_bin"].value_counts()
    use_stratify_temp = (temp_bin_counts >= 2).all()

    val_df, test_df = train_test_split(
        temp_df, test_size=test_size / (val_size + test_size),
        stratify=temp_df["_bin"] if use_stratify_temp else None,
        random_state=random_state
    )

    train_df = train_df.drop(columns=["_bin"]).reset_index(drop=True)
    val_df   = val_df.drop(columns=["_bin"]).reset_index(drop=True)
    test_df  = test_df.drop(columns=["_bin"]).reset_index(drop=True)

    return train_df, val_df, test_df


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from pathlib import Path
    # Add project root to sys.path
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    from data.download import load_davis
    from torch.utils.data import DataLoader

    print("Loading Davis dataset ...")
    df = load_davis()

    print("\nSplitting into train / val / test ...")
    train_df, val_df, test_df = split_dataset(df)
    print(f"  Train: {len(train_df):,}  |  Val: {len(val_df):,}  |  Test: {len(test_df):,}")

    print("\nBuilding DTIDataset (train) ...")
    # Use a small subset for the quick check
    train_set = DTIDataset(train_df.head(200))

    print("\nSample item:")
    sample = train_set[0]
    print(f"  drug.x.shape    = {tuple(sample['drug'].x.shape)}")
    print(f"  drug.edge_index = {tuple(sample['drug'].edge_index.shape)}")
    print(f"  protein.x.shape = {tuple(sample['protein'].x.shape)}")
    print(f"  affinity        = {sample['affinity']:.4f} pKd")

    print("\nDataLoader batch test ...")
    loader = DataLoader(train_set, batch_size=8, collate_fn=collate_fn, shuffle=True)
    batch = next(iter(loader))
    print(f"  drug batch x.shape    = {tuple(batch['drug'].x.shape)}")
    print(f"  protein batch x.shape = {tuple(batch['protein'].x.shape)}")
    print(f"  affinity tensor       = {batch['affinity']}")
    print("\n✓ Phase 1 complete — data pipeline working!")
