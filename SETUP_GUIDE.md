# 🧪 GNN Drug-Target Binding — Setup & Run Guide
### For Mac users with no prior ML experience

---

## PART 1 — Folder Structure

Create this exact folder layout on your Mac.
You can put the `gnn_dti` folder anywhere (e.g. your Desktop or Documents).

```
gnn_dti/
├── data/
│   ├── __init__.py          ← empty file, required by Python
│   └── download.py          ← downloads the Davis dataset
├── src/
│   ├── __init__.py          ← empty file, required by Python
│   ├── drug_graph.py        ← converts drug SMILES → graph
│   ├── protein_encoder.py   ← converts protein sequence → graph
│   └── dataset.py           ← combines both into a PyTorch Dataset
├── requirements.txt         ← list of libraries to install
└── SETUP_GUIDE.md           ← this file
```

**What are all these files?**
- `.py` files are Python scripts — the actual code
- `__init__.py` files are empty files that tell Python
  "this folder is a module I can import from"
- `requirements.txt` lists every library the code needs

---

## PART 2 — One-Time Setup (do this once)

### Step 1 — Install Python

Open **Terminal** (press Cmd+Space, type "Terminal", press Enter).

Check if Python is installed:
```bash
python3 --version
```

If you see something like `Python 3.11.x` you're good.
If not, download Python 3.11 from https://www.python.org/downloads/

---

### Step 2 — Install Homebrew (Mac package manager)

Still in Terminal, paste this and press Enter:
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```
Follow the on-screen instructions. This takes 2–5 minutes.

---

### Step 3 — Create a Virtual Environment

A virtual environment is an isolated box for this project's libraries.
It prevents conflicts with other Python projects on your Mac.

In Terminal, navigate to your project folder:
```bash
# If you put gnn_dti on your Desktop:
cd ~/Desktop/gnn_dti

# If you put it in Documents:
cd ~/Documents/gnn_dti
```

Create the virtual environment:
```bash
python3 -m venv venv
```

A new folder called `venv/` will appear inside `gnn_dti/`. 
**Never edit anything inside `venv/` manually.**

---

### Step 4 — Activate the Virtual Environment

```bash
source venv/bin/activate
```

Your Terminal prompt will change to show `(venv)` at the start.
**You must run this command every time you open a new Terminal window.**

To deactivate later (when done working):
```bash
deactivate
```

---

### Step 5 — Install the Required Libraries

Make sure you see `(venv)` in your prompt, then run:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This will take **5–15 minutes** the first time.
You'll see a lot of text scrolling — that's normal.

**What's being installed?**
- `torch` — PyTorch, the deep learning framework
- `torch-geometric` — extension for graph neural networks
- `rdkit` — chemistry library that reads molecule structures
- `pandas` — for working with tables/spreadsheets of data
- `scikit-learn` — for splitting data into train/test sets
- `captum` — for the interpretability (Phase 3)
- `tqdm` — shows progress bars during training

---

## PART 3 — Running Phase 1

With `(venv)` active and terminal in the `gnn_dti/` folder:

### Step 1 — Download the Davis Dataset
```bash
python data/download.py
```

**What this does:** Downloads ~30,000 drug-protein binding measurements
from GitHub. Creates a `data/raw/` folder with 3 files and saves a
processed `data/davis_processed.csv` when done.

Expected output:
```
  Downloading drugs.txt ...
  Saved → data/raw/drugs.txt
  Downloading targets.txt ...
  Saved → data/raw/targets.txt
  Downloading affinities.txt ...
  Saved → data/raw/affinities.txt

Davis dataset ready: 30,056 pairs → data/davis_processed.csv
   drug_id  target_id  smiles  sequence  affinity
0       0          0   ...     ...       5.0
```

---

### Step 2 — Test the Data Pipeline
```bash
python src/dataset.py
```

**What this does:** Converts every drug SMILES string into a molecular
graph and every protein sequence into a residue graph, batches them,
and confirms the DataLoader works.

Expected output:
```
Loading Davis dataset ...
Splitting into train / val / test ...
  Train: 24,045  |  Val: 3,006  |  Test: 3,005
Building DTIDataset (train) ...
  Building graphs: 100%|██████████| 24045/24045

Sample item:
  drug.x.shape    = (some_number, 54)
  protein.x.shape = (some_number, 24)
  affinity        = 5.0123 pKd

DataLoader batch test ...
  drug batch x.shape    = (X, 54)
  protein batch x.shape = (X, 24)

✓ Phase 1 complete — data pipeline working!
```

If you see that last line, Phase 1 is fully working on your machine.

---

## PART 4 — Understanding the Numbers

When you see output like `drug.x.shape = (13, 54)`, here's what it means:

| Number | Meaning |
|--------|---------|
| `13`   | The drug molecule has 13 atoms (nodes in the graph) |
| `54`   | Each atom is described by 54 features (atom type, charge, etc.) |
| `24`   | Each amino acid residue is described by 24 features |
| `pKd`  | Binding strength — higher = stronger binding (>7 is considered good) |

---

## PART 5 — Common Errors & Fixes

**"command not found: python3"**
→ Install Python from https://www.python.org/downloads/

**"No module named 'rdkit'"**
→ You forgot to activate the virtual environment.
  Run: `source venv/bin/activate`

**"No module named 'torch_geometric'"**
→ Installation may have failed. Try:
  `pip install torch-geometric`

**"Permission denied"**
→ Add `sudo` before the command, e.g. `sudo pip install ...`

**Download step fails / network error**
→ Check your internet connection and try again.
  The files are hosted on GitHub.

---

## PART 6 — What Comes Next

Once Phase 1 is confirmed working, the next phases are:

| Phase | What it builds |
|-------|---------------|
| ✅ Phase 1 | Data pipeline (done) |
| Phase 2 | GAT model — learns to predict binding affinity |
| Phase 3 | Integrated Gradients — explains which atoms matter |
| Phase 4 | Saliency heatmaps — visualises the explanation on the molecule |
| Phase 5 | Validation against PDBbind benchmark |

---

## Quick Reference — Commands You'll Use Daily

```bash
# Navigate to project
cd ~/Desktop/gnn_dti

# Activate environment (ALWAYS do this first)
source venv/bin/activate

# Download data (once)
python data/download.py

# Test pipeline
python src/dataset.py

# Deactivate when done
deactivate
```
