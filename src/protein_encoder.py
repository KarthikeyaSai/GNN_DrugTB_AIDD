"""
protein_encoder.py
------------------
Encodes a protein amino-acid sequence into a fixed-length feature matrix
suitable for use as node features in a GNN.

Strategy used here:
  - Each residue (amino acid) becomes ONE node in the protein graph.
  - Edges connect every residue to its immediate neighbours in the chain
    (i → i+1 and i+1 → i), forming a simple path graph.
  - Node feature = 21-dim one-hot (20 standard AAs + unknown) concatenated
    with 3 physicochemical scalars (hydrophobicity, charge, molecular weight).

This is intentionally lightweight so it runs without AlphaFold2.
Phase 2 can swap in ESM-2 embeddings for richer representations.

Constants
---------
MAX_SEQ_LEN : int
    Sequences longer than this are truncated from the C-terminus.
    Davis targets range from ~260 to ~2500 residues;
    set to 1200 to cover >95 % of sequences without OOM on a GPU.
"""

import torch
from torch_geometric.data import Data
from typing import Optional

# ── Amino-acid vocabulary ─────────────────────────────────────────────────────
AA_VOCAB = list("ACDEFGHIKLMNPQRSTVWY")  # 20 standard amino acids

MAX_SEQ_LEN = 1200

# Physicochemical properties (normalised to roughly [0, 1])
# Source: standard AAindex values, rescaled for convenience
AA_HYDROPHOBICITY = {
    'A': 0.62, 'C': 0.29, 'D': -0.90, 'E': -0.74, 'F': 1.19,
    'G': 0.48, 'H': -0.40, 'I': 1.38, 'K': -1.50, 'L': 1.06,
    'M': 0.64, 'N': -0.78, 'P': 0.12, 'Q': -0.85, 'R': -2.53,
    'S': -0.18, 'T': -0.05, 'V': 1.08, 'W': 0.81, 'Y': 0.26,
}

AA_CHARGE = {  # rough net charge at pH 7
    'A': 0, 'C': 0, 'D': -1, 'E': -1, 'F': 0,
    'G': 0, 'H': 0.1, 'I': 0, 'K': 1, 'L': 0,
    'M': 0, 'N': 0, 'P': 0, 'Q': 0, 'R': 1,
    'S': 0, 'T': 0, 'V': 0, 'W': 0, 'Y': 0,
}

AA_MW_NORM = {  # (MW - 57) / 130  → roughly 0-1
    'A': 0.00, 'C': 0.33, 'D': 0.54, 'E': 0.69, 'F': 0.93,
    'G': -0.44, 'H': 0.91, 'I': 0.70, 'K': 0.82, 'L': 0.70,
    'M': 0.81, 'N': 0.69, 'P': 0.43, 'Q': 0.84, 'R': 1.16,
    'S': 0.26, 'T': 0.41, 'V': 0.55, 'W': 1.39, 'Y': 1.10,
}

PROTEIN_NODE_DIM = len(AA_VOCAB) + 1 + 3  # 24


def _one_hot_aa(residue: str) -> list:
    enc = [0] * (len(AA_VOCAB) + 1)          # +1 for unknown
    if residue in AA_VOCAB:
        enc[AA_VOCAB.index(residue)] = 1
    else:
        enc[-1] = 1
    return enc


def residue_features(aa: str) -> list:
    """Return a 24-dim feature vector for a single amino acid."""
    oh = _one_hot_aa(aa)
    hydro = AA_HYDROPHOBICITY.get(aa, 0.0) / 3.0   # normalise to ~[-1, 1]
    charge = AA_CHARGE.get(aa, 0.0)
    mw     = AA_MW_NORM.get(aa, 0.5)
    return oh + [hydro, charge, mw]


def sequence_to_graph(sequence: str, max_len: int = MAX_SEQ_LEN) -> Optional[Data]:
    """
    Convert an amino-acid sequence string to a PyTorch Geometric Data object.

    Parameters
    ----------
    sequence : str
        Single-letter amino-acid sequence.
    max_len : int
        Truncation length.

    Returns
    -------
    torch_geometric.data.Data
        Data object with:
            x          : node features  [num_residues, PROTEIN_NODE_DIM]
            edge_index : chain edges    [2, (num_residues-1) * 2]
    """
    sequence = sequence.upper().strip()[:max_len]

    if len(sequence) == 0:
        return None

    # ── Node features ────────────────────────────────────────────────────────
    node_feats = [residue_features(aa) for aa in sequence]
    x = torch.tensor(node_feats, dtype=torch.float)   # [L, 24]

    # ── Edges: connect consecutive residues (both directions) ────────────────
    L = len(sequence)
    if L == 1:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        src = list(range(L - 1)) + list(range(1, L))   # i→i+1 and i+1→i
        dst = list(range(1, L))  + list(range(L - 1))
        edge_index = torch.tensor([src, dst], dtype=torch.long)

    return Data(x=x, edge_index=edge_index)


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_sequences = [
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
        "ACDEFGHIKLMNPQRSTVWY",  # short test
        "",                       # empty — should return None
    ]

    for seq in test_sequences:
        g = sequence_to_graph(seq)
        if g is None:
            print(f"  ✗  (empty sequence) → None")
        else:
            print(f"  ✓  len={len(seq.strip()[:MAX_SEQ_LEN])} residues")
            print(f"       x.shape={tuple(g.x.shape)}, "
                  f"edges={g.edge_index.shape[1]}")
