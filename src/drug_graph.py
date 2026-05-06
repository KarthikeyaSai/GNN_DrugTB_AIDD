"""
drug_graph.py
-------------
Converts a drug SMILES string into a PyTorch Geometric Data object.

Node features (per atom)  — 39-dimensional vector:
  [0:44]  atom type one-hot  (C, N, O, S, F, Si, P, Cl, Br, Mg, Na, Ca,
                               Fe, As, Al, I, B, V, K, Tl, Yb, Sb, Sn,
                               Ag, Pd, Co, Se, Ti, Zn, H, Li, Ge, Cu,
                               Au, Ni, Cd, In, Mn, Zr, Cr, Pt, Hg, Pb + 'other')
  [44]    degree              (normalised 0-10)
  [45]    formal charge
  [46]    num implicit H      (normalised 0-8)
  [47]    aromaticity         (0 or 1)
  [48:52] hybridisation       (SP, SP2, SP3, SP3D, SP3D2)

Edge features (per bond) — 10-dimensional vector:
  [0:4]   bond type one-hot  (single, double, triple, aromatic)
  [4]     is in ring
  [5]     is conjugated
"""

import numpy as np
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import rdmolops
from typing import Optional


# ── Atom type vocabulary ──────────────────────────────────────────────────────
ATOM_VOCAB = [
    'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca',
    'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn',
    'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au',
    'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb',
]

HYBRIDISATION_VOCAB = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

BOND_VOCAB = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

NODE_FEATURE_DIM = len(ATOM_VOCAB) + 1 + 5 + 5   # 44+1+5 one-hot + 3 scalar = 53
EDGE_FEATURE_DIM = 4 + 1 + 1                       # 6


def _one_hot(value, vocab: list, allow_unknown: bool = True) -> list:
    """Return a one-hot list; last position = 'other' if allow_unknown."""
    enc = [0] * (len(vocab) + int(allow_unknown))
    if value in vocab:
        enc[vocab.index(value)] = 1
    elif allow_unknown:
        enc[-1] = 1
    return enc


def atom_features(atom) -> list:
    """Build the node feature vector for a single RDKit atom."""
    return (
        _one_hot(atom.GetSymbol(), ATOM_VOCAB)                          # 44 dims
        + [min(atom.GetDegree(), 10) / 10]                              # 1
        + [atom.GetFormalCharge() / 5]                                  # 1  (rough normalisation)
        + [min(atom.GetTotalNumHs(), 8) / 8]                            # 1
        + [int(atom.GetIsAromatic())]                                   # 1
        + _one_hot(atom.GetHybridization(), HYBRIDISATION_VOCAB,        # 6
                   allow_unknown=True)
    )
# Total: 44+1+1+1+1+6 = 54 dims

NODE_FEATURE_DIM = 54  # override constant above


def bond_features(bond) -> list:
    """Build the edge feature vector for a single RDKit bond."""
    return (
        _one_hot(bond.GetBondType(), BOND_VOCAB, allow_unknown=False)  # 4 dims
        + [int(bond.IsInRing())]                                        # 1
        + [int(bond.GetIsConjugated())]                                 # 1
    )
# Total: 6 dims

EDGE_FEATURE_DIM = 6  # override constant above


def smiles_to_graph(smiles: str) -> Optional[Data]:
    """
    Convert a SMILES string to a PyTorch Geometric Data object.

    Parameters
    ----------
    smiles : str
        A valid SMILES string for a drug molecule.

    Returns
    -------
    torch_geometric.data.Data or None
        Data object with:
            x       : node feature matrix  [num_atoms, NODE_FEATURE_DIM]
            edge_index : COO edge indices  [2, num_edges * 2]  (undirected)
            edge_attr  : edge feature matrix [num_edges * 2, EDGE_FEATURE_DIM]
        Returns None if the SMILES is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # ── Node features ────────────────────────────────────────────────────────
    node_feats = [atom_features(a) for a in mol.GetAtoms()]
    x = torch.tensor(node_feats, dtype=torch.float)

    # ── Edge indices & features (undirected: add both directions) ────────────
    edge_indices = []
    edge_attrs   = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        feat = bond_features(bond)

        edge_indices += [[i, j], [j, i]]   # both directions
        edge_attrs   += [feat, feat]

    if len(edge_indices) == 0:
        # Single-atom molecule: no edges
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr  = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(edge_attrs,   dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_smiles = [
        "CC1=CC=CC=C1",           # Toluene
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "c1ccc2ncccc2c1",          # Quinoline
        "INVALID_SMILES!!!",       # Should return None
    ]

    for smi in test_smiles:
        g = smiles_to_graph(smi)
        if g is None:
            print(f"  ✗  {smi[:30]} → invalid SMILES, skipped")
        else:
            print(f"  ✓  {smi[:30]}")
            print(f"       nodes={g.num_nodes}, edges={g.num_edges}, "
                  f"x.shape={tuple(g.x.shape)}, edge_attr.shape={tuple(g.edge_attr.shape)}")
