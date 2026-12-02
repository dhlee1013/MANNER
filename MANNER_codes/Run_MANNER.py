"""
Run MANNER's denoising decoder on an .h5ad file containing raw counts and a GCN embedding
(obsm["X_gcn"], produced by train_MANNER_GCN_seeded.py).

Counts are used as raw counts (no library-size normalization).

Example:
    python Run_MANNER.py GCN_embedding/sample_GCN_embedding_cleaned.h5ad MANNER_output/ \
        sample_MANNER_denoised.h5ad --batch_size 64 --lam 1.0 --seed 0
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "MANNER_codes"))
import time
import argparse
import subprocess

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import torch
import pytorch_lightning as pl
from scipy.sparse import issparse
from pytorch_lightning.utilities import rank_zero_only

from Get_Disp import *
from Decoder_NBC import *
from Bootstrap_NB import *

# Precision of float32 matrix multiplications: "high" uses TensorFloat-32 where available
# (faster, slightly less precise than the default "highest")
torch.set_float32_matmul_precision('high')


@rank_zero_only
def save_adata(adata2, output_path, output_filename):
    """Write the output (only on the first process when running on several GPUs)."""
    adata2.write_h5ad(os.path.join(output_path, output_filename), compression='gzip')
    print("MANNER output has been saved!")


def setup_device():
    """Select the GPU with the most free memory, or the CPU if no GPU is available."""
    if torch.cuda.is_available():
        try:
            result = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,nounits,noheader"],
                                             encoding="utf-8")
            free_mem_list = [int(x) for x in result.strip().split("\n")]
            best_gpu = max(range(len(free_mem_list)), key=lambda i: free_mem_list[i])
            device = torch.device(f'cuda:{best_gpu}')
            print(f"[nvidia-smi] Using CUDA device: {torch.cuda.get_device_name(best_gpu)} "
                  f"(cuda:{best_gpu}) with {free_mem_list[best_gpu]/1024:.2f} GB free")
        except Exception as e:
            device = torch.device("cuda:0")
            print(f"nvidia-smi failed ({e}), using CUDA device: {torch.cuda.get_device_name(0)} (cuda:0)")
    else:
        device = torch.device("cpu")
        print("CUDA device not available, using CPU")
    return device


@rank_zero_only
def count_gpus():
    return torch.cuda.device_count()


@rank_zero_only
def print_gpu_info():
    print(f"Number of GPUs available: {count_gpus()}")


def load_sparse(filename):
    """Load counts and keep them sparse (float32 CSR); report NaN, negative and non-integer values."""
    import scipy.sparse as sp
    adata = sc.read_h5ad(filename)
    print(adata)
    if not sp.issparse(adata.X):
        print("adata.X is dense; converting to sparse CSR...")
        adata.X = sp.csr_matrix(adata.X)
    adata.X = adata.X.tocsr().astype(np.float32)
    d = adata.X.data
    print(f"NaN values: {int(np.isnan(d).sum())} | negative values: {bool((d < 0).any())} | "
          f"all integers: {bool(np.all(np.mod(d, 1) == 0))} | nonzeros: {adata.X.nnz:,}")
    return adata


def load_dense(filename):
    """Load counts as a dense float32 matrix (for the v1 decoder); report NaN, negative and non-integer values."""
    adata = sc.read_h5ad(filename)
    print(adata)
    if adata.X.dtype != np.float32:
        adata.X = adata.X.astype(np.float32)
    if issparse(adata.X):
        adata.X = adata.X.toarray()
    print(f"NaN values: {int(np.isnan(adata.X).sum())} | negative values: {bool(np.any(adata.X < 0))} | "
          f"all integers: {bool(np.all(np.equal(np.mod(adata.X, 1), 0)))}")
    return adata


def swap_gcn_embedding(adata, gcn_embedding_file, key="X_gcn"):
    """
    Replace adata.obsm[key] with the embedding stored in another .h5ad (e.g. a GCN trained with a
    different seed), matched by spot name. Only obs/obsm of that file are read (backed mode).
    Returns a dict describing the embedding for the run record.
    """
    emb = ad.read_h5ad(gcn_embedding_file, backed="r")
    if key not in emb.obsm:
        raise KeyError(f"obsm['{key}'] not found in {gcn_embedding_file}")
    emb_names = emb.obs_names.astype(str)
    if emb_names.has_duplicates:
        raise ValueError("Duplicate spot names in the GCN embedding file.")
    names = adata.obs_names.astype(str)
    missing = names.difference(emb_names)
    if len(missing):
        raise KeyError(f"{len(missing):,} spots of the input have no embedding in {gcn_embedding_file}, "
                       f"e.g. {list(missing[:3])}")
    E = np.asarray(emb.obsm[key], dtype=np.float32)[emb_names.get_indexer(names)]
    if not np.isfinite(E).all():
        raise ValueError("The new embedding contains NaN or infinite values.")
    old_shape = adata.obsm[key].shape if key in adata.obsm else None
    if old_shape is not None and old_shape[1] != E.shape[1]:
        print(f"WARNING: embedding width changes from {old_shape[1]} to {E.shape[1]}.")
    info = dict(emb.uns["gcn_training"]) if "gcn_training" in emb.uns else {}
    emb.file.close()
    adata.obsm[key] = E
    print(f"Replaced obsm['{key}'] (was {old_shape}) with {E.shape} from {gcn_embedding_file}"
          + (f" | GCN seed {info.get('seed')}" if info else ""))
    return dict(gcn_embedding_file=gcn_embedding_file,
                gcn_seed=info.get("seed", "unknown"),
                gcn_epochs=info.get("epochs", "unknown"))


def _parse_output_genes(arg):
    """'all', or a text file with one gene name per line."""
    if arg == "all":
        return arg
    with open(arg) as f:
        return [line.strip() for line in f if line.strip()]


def main(filename, output_path, output_filename, batch_size=256, lam=1.0, seed=0,
         nper=1000, learning_rate=1e-4, decoder="v3", output_genes="all",
         num_workers=4, memmap_path=None, gcn_embedding_file=None):

    # Reproducible train/validation split and weight initialization
    pl.seed_everything(seed, workers=True)
    print(f"MANNER parameters: batch_size={batch_size}, lam={lam}, seed={seed}, "
          f"nper={nper}, learning_rate={learning_rate}")
    device = setup_device()

    # All processes load the data
    if decoder == "v3":
        adata_filtered = load_sparse(filename)       # counts stay sparse
    else:
        adata_filtered = load_dense(filename)        # dense counts (v1 decoder)

    # Optionally replace the GCN embedding (e.g. a GCN trained with another seed); counts unchanged
    gcn_info = {}
    if gcn_embedding_file is not None:
        gcn_info = swap_gcn_embedding(adata_filtered, gcn_embedding_file)
    else:
        print("Using the GCN embedding stored in the input file (obsm['X_gcn']).")

    denoising_start_time = time.time()
    if decoder == "v3":
        adata2 = Decoder_NB_GCN_v3(adata_filtered, device, batch_size=batch_size, lam=lam,
                                   nper=nper, learning_rate=learning_rate, seed=seed,
                                   output_genes=output_genes, num_workers=num_workers,
                                   memmap_path=memmap_path,
                                   log_dir=os.path.join(output_path, "training_logs",
                                                        os.path.splitext(output_filename)[0]))
    else:
        adata2 = Decoder_NB_GCN(adata_filtered, device, batch_size=batch_size, lam=lam,
                                nper=nper, learning_rate=learning_rate)
    print(f"Denoising step completed in {time.time() - denoising_start_time:.2f} seconds.")
    print("Denoising completed! Starting post-processing...")

    @rank_zero_only
    def postprocess_and_save_adata(adata2, output_path, output_filename):
        """Save per-gene statistics, trim var/uns, record the run parameters and write the output."""
        print("Denoised output adata2: ")
        print(adata2)
        print(f"X matrix dtype: {adata2.X.dtype}")

        # Per-gene results of the dispersion and dropout estimation, saved to a separate file
        stem = os.path.splitext(output_filename)[0]
        os.makedirs(output_path, exist_ok=True)
        gene_cols = [c for c in ["gene_ids", "n_cells", "mu", "Dropout", "FittedDropout",
                                 "RefDropout", "is.DEN"] if c in adata2.var.columns]
        adata2.var[gene_cols].to_csv(os.path.join(output_path, f"{stem}_gene_stats.csv"))
        print(f"Per-gene Detect_Genes results -> {stem}_gene_stats.csv")
        train_info = dict(adata2.uns.get("train_info", {}))

        # Keep only gene annotations in var
        columns_to_keep = ['gene_ids', 'genome', 'n_cells']
        adata2.var = adata2.var[[col for col in columns_to_keep if col in adata2.var.columns]]
        print("Selected columns in adata2.var:", list(adata2.var.columns))

        # Keep only 'spatial' in uns, and record the run parameters
        adata2.uns = {'spatial': adata2.uns['spatial']} if 'spatial' in adata2.uns else {}
        adata2.uns["manner_params"] = dict(batch_size=batch_size, lam=lam, seed=seed,
                                           nper=nper, learning_rate=learning_rate,
                                           decoder=decoder, input_file=filename, **train_info,
                                           **gcn_info)
        print(adata2.uns)

        os.makedirs(output_path, exist_ok=True)
        save_adata(adata2, output_path, output_filename)

    postprocess_and_save_adata(adata2, output_path, output_filename)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run MANNER on a specified h5ad file.')
    parser.add_argument('filename', type=str, help='Path to the input h5ad file')
    parser.add_argument('output_path', type=str, help='Path for the output h5ad file')
    parser.add_argument('output_filename', type=str, help='Filename for the output h5ad file')
    parser.add_argument('--batch_size', type=int, default=256, help='Minibatch size for decoder training')
    parser.add_argument('--lam', type=float, default=1.0, help='Weight of the dropout KL term (0 = likelihood only)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed (train/validation split, initialization)')
    parser.add_argument('--nper', type=int, default=1000, help='Bootstrap iterations in Detect_Genes')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Adam learning rate')
    parser.add_argument('--decoder', choices=['v3', 'v1'], default='v3',
                        help='v3 = low-memory sparse decoder (default); v1 = original dense decoder')
    parser.add_argument('--output_genes', default='all',
                        help="'all', or a text file with one gene per line (genes to save; training uses all genes)")
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers (v3)')
    parser.add_argument('--gcn_embedding_file', default=None,
                        help='Optional .h5ad whose obsm["X_gcn"] replaces the input file\'s embedding '
                             '(matched by spot name), e.g. a GCN trained with another seed')
    parser.add_argument('--memmap_path', default=None,
                        help='Optional .npy path: store the output matrix on disk instead of RAM (v3)')
    args = parser.parse_args()

    print_gpu_info()

    full_start_time = time.time()
    main(args.filename, args.output_path, args.output_filename,
         batch_size=args.batch_size, lam=args.lam, seed=args.seed,
         nper=args.nper, learning_rate=args.learning_rate, decoder=args.decoder,
         output_genes=_parse_output_genes(args.output_genes),
         num_workers=args.num_workers, memmap_path=args.memmap_path,
         gcn_embedding_file=args.gcn_embedding_file)
    print(f"Entire Denoising Process completed in {time.time() - full_start_time:.2f} seconds.")
