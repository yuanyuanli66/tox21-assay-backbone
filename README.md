# Tox21 assay backbone

Transformer backbone for Tox21 dose–response curves: masked-response pretraining (Phase 1), optional probes (Phases 2–4), optional foundation training on 100% QC (Phase 5), and CLS export for downstream models (Phase 6).

This deposit covers **`Code/model.py`** and bundled weights/embeddings. Monte Carlo branch training is separate and is not required to use the backbone.

---

## Package layout

```text
YYL/
├── README.md, LICENSE, NOTICE, requirements.txt
├── Code/
│   ├── model.py              # training and embedding export
│   └── assay_cls_io.py       # save/load teacher PKL or NPZ
├── Data/
│   ├── combined.txt.gz       # training table (gzip; decompress before use)
│   └── tox21_metadata_TableS1.txt
└── assay_backbone/           # outputs from the reference run (included)
    ├── assay_backbone_best.pt
    ├── preprocessing/{vocabs,norm_stats}.pkl
    ├── PKLs/splits.pk
    └── embeddings/
        ├── assay_cls_agg_full_cls_only_f16.npz
        └── chem_table.csv
```

All commands below assume the repository root is `YYL/` and use `cd Code` before calling `python model.py`.

Run full flag documentation anytime:

```bash
cd Code
python model.py --help
```

---

## What is included in this deposit

| Item | In bundle? | Notes |
|------|------------|--------|
| `Code/model.py`, `Code/assay_cls_io.py` | Yes | |
| `Data/combined.txt.gz` | Yes (decompress to `combined.txt` to run `model.py`) | MD5 (gzip): `e5af0bf16d30de98755ffaa1295afec9` |
| `assay_backbone_best.pt` | Yes | MD5: `5be3a40b6a53c538cff11fee3d64c375` |
| `assay_cls_agg_full_cls_only_f16.npz` | Yes | MD5: `a9ac72876054a2a212c8a8a6dcdac663`; 591,056 rows; from **split** backbone |
| `vocabs.pkl`, `norm_stats.pkl`, `splits.pk`, `chem_table.csv` | Yes | Same run as checkpoint |
| `foundation_model.pt` | **No** | Re-run Phase 5 if needed (see NOTICE) |
| Full `assay_cls_agg_full.pkl` | **No** | Replaced by cls-only float16 NPZ |

---

## Quick start (use bundled weights, no retraining)

### Load precomputed CLS teacher (NPZ)

```bash
cd Code
python -c "
from pathlib import Path
from assay_cls_io import load_assay_cls_agg

df = load_assay_cls_agg(
    Path('../assay_backbone/embeddings/assay_cls_agg_full_cls_only_f16.npz')
)
print(len(df), 'rows;', df.columns.tolist())
"
```

Merge on `(SMILES, Protocol_name)` with your downstream tables.

### Load split backbone checkpoint

```python
import pickle
import sys
from pathlib import Path

import torch

sys.path.insert(0, "Code")  # or run from Code/
from model import (
    AssayTransformer,
    AssayDataset,
    collate_fn,
    configure_assay_backbone_from_checkpoint_state,
)
from torch.utils.data import DataLoader

artifact_dir = Path("assay_backbone")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(artifact_dir / "preprocessing/vocabs.pkl", "rb") as f:
    vocabs = pickle.load(f)
with open(artifact_dir / "preprocessing/norm_stats.pkl", "rb") as f:
    norm_stats = pickle.load(f)

state = torch.load(artifact_dir / "assay_backbone_best.pt", map_location=device)
configure_assay_backbone_from_checkpoint_state(state)

model = AssayTransformer(vocabs).to(device)
model.load_state_dict(state, strict=False)
model.eval()
# Forward pass: build AssayDataset from a DataFrame with combined.txt columns
```

---

## Prepare input data

`model.py` reads an **uncompressed** tab-separated file via `pandas.read_csv`. It does **not** open `.gz` files itself—decompress the bundled archive first:

```bash
gunzip -k Data/combined.txt.gz
# creates Data/combined.txt (keeps the .gz file)
```

Then pass `Data/combined.txt` to `--data-path`.

---

## Run training (reference command)

Reference pipeline: strict CC2, full phases (including probes and foundation), and CC2-bucket embedding plots (UMAP + t-SNE).

```bash
cd Code

python model.py \
  -o /path/to/result-path \
  --data-path /path/to/combined.txt \
  --use-cc2 strict \
  --save-foundation-embeddings \
  --embedding-cc2-viz \
  --embedding-methods umap,tsne
```

**Paths in this deposit** (after `gunzip -k Data/combined.txt.gz`; writes under `YYL/assay_backbone/`):

```bash
cd Code

python model.py \
  -o .. \
  --data-path ../Data/combined.txt \
  --use-cc2 strict \
  --save-foundation-embeddings \
  --embedding-cc2-viz \
  --embedding-methods umap,tsne
```

| Flag | Role |
|------|------|
| `-o` | Result root; artifacts go under `<dir>/assay_backbone/` |
| `--data-path` | Uncompressed tab-separated `combined.txt` |
| `--use-cc2 strict` | Strict CC2 whitelist for masks and CLS aggregation |
| `--save-foundation-embeddings` | **Required for CC2 plots** — exports foundation CLS used as plot input |
| `--embedding-cc2-viz` | UMAP/t-SNE of foundation CLS in seven CC2 buckets |
| `--embedding-methods umap,tsne` | Methods to run (default: `umap,tsne`) |

**Outputs from this command** (under `<result-path>/assay_backbone/`):

- Checkpoints: `assay_backbone_best.pt`, `foundation_model.pt`, …
- Probes (Phases 2–4): `probe.csv`, `report.csv`, …
- Plots: `embeddings/cc2_bucket_embedding/cls_cc2_buckets_umap.png`, `cls_cc2_buckets_tsne.png`, …

**Extra dependencies for visualization:** `matplotlib`, `umap-learn` (UMAP; t-SNE uses scikit-learn).

### Shipped teacher NPZ (separate export step)

The bundled file `assay_cls_agg_full_cls_only_f16.npz` was produced with a **compact deposit** export (cls-only, float16 NPZ), not by the reference command above. To regenerate that file after training:

```bash
cd Code

python model.py \
  -o .. \
  --data-path ../Data/combined.txt \
  --use-cc2 strict \
  --skip-probe-phases \
  --cls-only-embeddings \
  --embedding-format npz \
  --embedding-dtype float16
```

Or convert an existing large PKL with `slim_assay_cls_pkl.py` (development tree; not bundled here).

### Minimal retrain (no probes, no plots)

```bash
cd Code
python model.py -o .. --data-path ../Data/combined.txt --use-cc2 strict
```

### Environment used for bundled artifacts

Record your own versions when re-running; the reference environment was:

| Component | Version |
|-----------|---------|
| Python | 3.11.5 |
| PyTorch | 2.10.0+cu128 |

Install dependencies:

```bash
pip install -r requirements.txt
```

GPU recommended for training; CPU works for loading checkpoints and NPZ.

---

## Pipeline phases and outputs

| Phase | Description | Main outputs |
|-------|-------------|--------------|
| **1** | Pretrain on 70/15/15 SMILES split | `assay_backbone_best.pt`, `assay_backbone_last.pt` |
| **2–4** | Outcome / AC50 probes (optional) | `probe.csv`, `report.csv`, … |
| **5** | Retrain on 100% QC | `foundation_model.pt` (not in this deposit) |
| **6** | Extract teacher CLS | `embeddings/assay_cls_agg_full*.npz`, `chem_table.csv` |

Preprocessing: `preprocessing/vocabs.pkl`, `preprocessing/norm_stats.pkl`, `PKLs/splits.pk`.

The default **cls teacher** is built from **`assay_backbone_best.pt`**, not from `foundation_model.pt`.

---

## Input data (`combined.txt`)

Tab-separated replicate-level table. This deposit ships `Data/combined.txt.gz` for storage; decompress to `combined.txt` before training (see [Prepare input data](#prepare-input-data)). Minimum columns:

| Column | Description |
|--------|-------------|
| `Curve_class2` | Tox21 curve class |
| `DATA0`–`DATA14`, `CONC0`–`CONC14` | Responses and concentrations |
| `Assay_outcome` | Replicate outcome |
| `Protocol_name` | Protocol id |
| `Target_category`, `Cell_type`, `Mode`, `Technology` | Assay metadata |
| `Sample_data_type` | Used to derive `is_ratio` |
| `SMILES` | Structure id for splits and pairing |

Optional: `--chem-table PATH` if `SMILES` is not in the data file (CSV with `Tox21_id`, `SMILES`). This deposit includes `embeddings/chem_table.csv`.

---

## Optional flags (reference)

| Flag | Default | Purpose |
|------|---------|---------|
| `-o`, `--output-dir` | **required** | Result root (`<dir>/assay_backbone/`) |
| `--data-path` | **required** | Uncompressed `combined.txt` |
| `--use-cc2` | `strict` | `strict` or `loose` CC2 whitelist |
| `--skip-probe-phases` | off | Skip Phases 2–4 |
| `--cls-only-embeddings` | off | Omit `dr_tokens` in Phase 6 |
| `--embedding-format` | `pkl` | `pkl`, `npz`, or `both` |
| `--embedding-dtype` | `float32` | `float32` or `float16` |
| `--save-foundation-embeddings` | off | Full-QC CLS from `foundation_model.pt` |
| `--embedding-cc2-viz` | off | UMAP/t-SNE plots (needs foundation export) |
| `--chem-table` | off | External `Tox21_id` / `SMILES` map |

Full list: `python model.py --help`.

---

## Command-line reference (extended)

See `python model.py --help` for all flags, including ablations (`--random-encoder`, `--shuffle-assay-context`, `--no-aux-supervision`, `--skip-probe-phases`, `--cls-only-embeddings`, …).

---

## Reproducibility checklist

- [x] Reference command (see [Run training](#run-training-reference-command))
- [x] `combined.txt.gz` MD5 (bundled gzip): `e5af0bf16d30de98755ffaa1295afec9` — decompress before `--data-path`
- [x] `assay_backbone_best.pt` MD5: `5be3a40b6a53c538cff11fee3d64c375`
- [x] Teacher NPZ MD5: `a9ac72876054a2a212c8a8a6dcdac663`
- [x] `vocabs.pkl` / `norm_stats.pkl` bundled with the same checkpoint
- [x] Cls teacher from split backbone (`assay_backbone_best.pt`), not foundation
- [x] Python 3.11.5; PyTorch 2.10.0+cu128 (update when re-running on a new stack)

---

## License

U.S. Government work — public domain under [17 U.S.C. § 105](https://www.copyright.gov/title17/92chap1.html#105). See [LICENSE](LICENSE) and [NOTICE](NOTICE).

---

## Citation

When using this software or bundled embeddings, please cite your manuscript (add reference here before release) and acknowledge the Tox21 program, for example:

- Tox21: https://tripod.nih.gov/tox21/
- Attene-Ramos MS, et al. The Tox21 10K compound library: collaborative chemistry advancing toxicology. *Drug Discovery Today* (2015). [PubMed](https://pubmed.ncbi.nlm.nih.gov/26443507/)

Add EPA / NIH / agency-specific data citations if required by your data-use agreement.
