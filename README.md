# MANNER: Morphology-Aware Neural Network for Expression Recovery
MANNER is a deep learning framework for spatial transcriptomics denoising guided by morphological features extracted from paired histology images.
**Manuscript:** [Link coming soon]

## Installation

### MANNER Installation
To install MANNER, open a terminal (Linux/macOS) or Anaconda Prompt (Windows), and run:
```bash
git clone https://github.com/your-repo/MANNER.git
cd MANNER
conda env create -f MANNER_environment.yaml
conda activate MANNER
```

> GPU acceleration is strongly recommended. CUDA 11.8 and a compatible NVIDIA driver are required. `MANNER_environment.yaml` lists the major dependencies only. For a complete list of all resolved dependencies, see [`MANNER_environment_full.yml`](MANNER_codes/MANNER_environment_full.yml).


### External Dependencies (HistoSweep and iStar)

#### HistoSweep

MANNER uses [HistoSweep](https://github.com/amesch441-o1/HistoSweep) to create tissue masks. Please follow the installation instructions in the HistoSweep repository.

#### iStar

Morphological feature extraction is performed via [iStar](https://github.com/daviddaiweizhang/istar/tree/master), which implements [HIPT](https://github.com/mahmoodlab/HIPT)-based patch-level image embeddings. iStar should be installed as a **separate conda environment** from MANNER.

> **Note:** MANNER relies on slightly modified versions of iStar's `rescale.py` and `utils.py`, provided as [`rescale_modified.py`](istar_mod/rescale_modified.py) and [`utils_modified.py`](istar_mod/utils_modified.py) under `istar_mod/`.

---
## Tutorial

A complete end-to-end tutorial is provided using the publicly available [Visium HD Human Colorectal Cancer Patient 2 (Sample P2 CRC)](https://www.10xgenomics.com/platforms/visium/product-family/dataset-human-crc) dataset.

> All Visium HD analyses in the MANNER manuscript were performed on 8 µm binned gene expression data. MANNER is also compatible with 2 µm and 16 µm resolutions, provided that the paired histology image is scaled accordingly during preprocessing.

### Step 1 — Preprocessing

The preprocessing pipeline:
1. Generates a tissue mask from the paired H&E image (`.btf`) using HistoSweep
2. Extracts patch-level morphological features for each spatial bin using iStar/HIPT
3. Constructs a binary adjacency matrix from morphological features for use as GCN input

A fully annotated preprocessing script is provided at: [`visHD_CRC_P2_input_preprocessing.py`](visHD_CRC_P2_input_preprocessing.py)

### Step 2 — GCN Training and Embedding Extraction

Using the preprocessed data as input, a Graph Convolutional Network (GCN) is trained on the top 300
principal components of the log1p-transformed gene expression, and a 64-dimensional embedding is
extracted for each bin:

```bash
python /path/to/MANNER/train_MANNER_GCN_seeded.py \
    --input_file /path/to/MANNER/visHD_CRC_P2/MANNER_preprocessed/visHD_crc_p2_masked_fulldata0_with_hipt_50PCs_NO_spatial_knn.h5ad \
    --edge_index /path/to/MANNER/visHD_CRC_P2/MANNER_preprocessed/visHD_crc_p2_masked_fulldata0_hipt_50pc_KNN_25_edge_index.pt \
    --outdir /path/to/MANNER/visHD_CRC_P2/MANNER_preprocessed/GCN_embedding/ \
    --output_prefix visHD_crc_p2_300_gene_PCs \
    --n_gene_PC 300 --seed 0
```

This writes `visHD_crc_p2_300_gene_PCs_seed0_GCN_embedding_cleaned.h5ad` (raw counts and the GCN embedding in
`obsm["X_gcn"]`), the input for Step 3, together with the trained model, the training-loss history and plot,
and a run summary. 

### Step 3 — MANNER Denoising

Once the gene expression matrix and GCN embeddings are prepared, run MANNER denoising as follows:

```bash
python /path/to/MANNER/Run_MANNER.py \
    /path/to/MANNER/visHD_CRC_P2/MANNER_preprocessed/GCN_embedding/visHD_crc_p2_300_gene_PCs_seed0_GCN_embedding_cleaned.h5ad \
    /path/to/MANNER/visHD_CRC_P2/MANNER_output/ \
    visHD_crc_p2_300_gene_PCs_MANNER_denoised.h5ad \
    --batch_size 64 --lam 1.0 --seed 0
```

**Positional arguments:**
| Position | Description |
|----------|-------------|
| 1 | Path to the preprocessed `.h5ad` file containing raw gene expression counts (`X`) and GCN embeddings (`obsm["X_gcn"]`) |
| 2 | Output folder (created if it does not exist) |
| 3 | File name of the denoised output `.h5ad` |

**Optional arguments:**
| Argument | Default | Description |
|----------|---------|-------------|
| `--batch_size` | 64 | Minibatch size for decoder training |
| `--lam` | 1.0 | Weight of the dropout (KL) regularization; 0 uses the likelihood only |
| `--seed` | 0 | Random seed (train/validation split and weight initialization) |
| `--learning_rate` | 1e-4 | Learning rate of the Adam optimizer |
| `--nper` | 1000 | Bootstrap iterations for estimating gene-level dropout rates |
| `--decoder` | `v3` | `v3`: low-memory decoder (counts kept sparse); `v1`: original dense decoder |
| `--output_genes` | `all` | `all`, or a text file with one gene name per line to save only those genes (training always uses all genes) |
| `--num_workers` | 4 | Number of data-loading workers |
| `--memmap_path` | none | Optional `.npy` path to store the denoised matrix on disk instead of in memory (for very large datasets) |
| `--gcn_embedding_file` | none | Optional `.h5ad` whose `obsm["X_gcn"]` replaces the embedding in the input file (matched by spot name), e.g. a GCN trained with a different seed |

**Outputs** (in the output folder):
- `<output name>.h5ad`: denoised expression in `X` (empirical Bayes posterior mean), with run parameters in `uns["manner_params"]`
- `<output name>_gene_stats.csv`: per-gene mean, observed and reference dropout rates
- `training_logs/<output name>/`: per-epoch training and validation loss

---









