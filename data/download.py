"""
download.py
-----------
Downloads the Davis drug-target interaction dataset using the TDC library.
"""

import os
import pandas as pd
from pathlib import Path
from tdc.multi_pred import DTI

DATA_DIR = Path(__file__).parent  # gnn_dti/data/

def load_davis(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Downloads and returns the Davis dataset using TDC.
    """
    print("Fetching Davis dataset via TDC...")
    # TDC will download to DATA_DIR/davis.csv (or similar)
    data = DTI(name='Davis', path=str(data_dir))
    df = data.get_data()
    
    print(f"Columns found in TDC: {df.columns.tolist()}")
    
    # TDC DTI columns are typically: 'Drug_ID', 'Drug', 'Target_ID', 'Target', 'Y'
    # Let's map them to our internal standard names
    column_mapping = {
        'Drug_ID': 'drug_id',
        'Drug': 'smiles',
        'Target_ID': 'target_id',
        'Target': 'sequence',
        'Y': 'affinity'
    }
    
    # Rename only columns that exist
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
    
    # Davis 'Y' in TDC is Kd in nM. 
    # Convert Kd (nM) → pKd = -log10(Kd * 1e-9)
    import math
    if 'affinity' in df.columns:
        df['affinity'] = df['affinity'].apply(lambda x: round(-math.log10(x * 1e-9 + 1e-10), 4))
    else:
        print("Warning: 'affinity' column not found after mapping!")
    
    csv_path = data_dir / "davis_processed.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nDavis dataset ready: {len(df):,} pairs → {csv_path}")
    return df

if __name__ == "__main__":
    df = load_davis()
    print(df.head())
