"""
Train MANNER's GCN with a fixed random seed and save a MANNER-ready .h5ad with obsm["X_gcn"].

Example (one run per seed gives independent GCN embeddings of the same dataset):

    for SEED in 0 1 2 3 4; do
        python train_MANNER_GCN_seeded.py \
            --input_file  data/sample_with_hipt_PCs.h5ad \
            --edge_index  data/sample_hipt_KNN_25_edge_index.pt \
            --n_gene_PC 300 --hidden_dim 128 --output_dim 64 --seed $SEED \
            --outdir GCN_embedding
    done

The seed controls weight initialization and dropout during GCN training. The gene-expression PCs
(computed with a fixed random state) and the edge index do not depend on it, so differences between
seeds come from GCN training only. The PCs are computed once and cached (--pca_cache), so later runs
skip the PCA. 

Output names contain the number of gene PCs, and _hd<hidden_dim>_od<output_dim> when either differs
from the defaults (128, 64), so runs with different settings do not overwrite each other.
Peak CPU memory (process RSS) and peak GPU memory (PyTorch allocated and reserved) are recorded for
the PCA, training and embedding stages; GPU figures exclude the CUDA context.
--reuse_larger_pca: if a cached PCA with more components exists for the same input, its first
n_gene_PC components are used instead of running a new PCA.

Outputs (in --outdir; names include the PC count and the seed):
  <prefix>_seed<k>_GCN_model.pth              trained weights
  <prefix>_seed<k>_GCN_output.pt              embedding tensor (spots x output_dim)
  <prefix>_seed<k>_GCN_embedding_cleaned.h5ad MANNER input: counts + obsm["X_gcn"]
  <prefix>_seed<k>_loss_history.csv           total MSE loss per epoch
  <prefix>_seed<k>_run_summary.json           settings, epochs, final loss, timings, memory
  plots/<prefix>_seed<k>_loss_plot.png        training-loss curve
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "MANNER_codes"))
import glob
import json
import time
import random
import argparse
import resource
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import issparse

import torch
from torch_geometric.data import Data

from Train_GCN import GCNWithDecoder2

# ----------------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Seeded GCN training for MANNER")
parser.add_argument("--input_file", required=True, help="raw-count .h5ad (also the base of the output .h5ad)")
parser.add_argument("--edge_index", required=True, help="edge index .pt file (2 x n_edges)")
parser.add_argument("--n_gene_PC", type=int, default=300, help="number of gene-expression PCs (GCN node features)")
parser.add_argument("--hidden_dim", type=int, default=128, help="GCN hidden layer size")
parser.add_argument("--output_dim", type=int, default=64, help="GCN embedding size")
parser.add_argument("--seed", type=int, default=0, help="random seed for GCN training")
parser.add_argument("--lr", type=float, default=0.005, help="learning rate")
parser.add_argument("--max_epochs", type=int, default=5000, help="maximum number of training epochs")
parser.add_argument("--tol", type=float, default=1e-7, help="early-stopping tolerance on the loss")
parser.add_argument("--weight_decay", type=float, default=5e-4, help="weight decay")
parser.add_argument("--update_interval", type=int, default=100, help="epochs between progress messages")
parser.add_argument("--no_log1p", action="store_true", help="skip log1p before PCA (default: apply log1p)")
parser.add_argument("--outdir", default="GCN_embedding", help="output folder")
parser.add_argument("--output_prefix", default=None,
                    help="default: <input stem>_<n_gene_PC>_gene_PCs_<edge-index tag>")
parser.add_argument("--pca_cache", default=None,
                    help="cached gene PCs (.npy); default <outdir>/<input stem>_log1p_<n_gene_PC>PCs.npy")
parser.add_argument("--reuse_larger_pca", action="store_true",
                    help="use the first n_gene_PC components of a cached PCA with more components, if one exists")
parser.add_argument("--deterministic", action="store_true",
                    help="request deterministic PyTorch/cuDNN algorithms (slower; warns where unavailable)")
args = parser.parse_args()

os.makedirs(args.outdir, exist_ok=True)
plotdir = os.path.join(args.outdir, "plots")
os.makedirs(plotdir, exist_ok=True)

input_stem = os.path.splitext(os.path.basename(args.input_file))[0]
edge_tag = os.path.splitext(os.path.basename(args.edge_index))[0].replace("_edge_index", "")
DEFAULT_HIDDEN, DEFAULT_OUTPUT = 128, 64
dim_tag = ("" if (args.hidden_dim, args.output_dim) == (DEFAULT_HIDDEN, DEFAULT_OUTPUT)
           else f"_hd{args.hidden_dim}_od{args.output_dim}")
prefix = args.output_prefix or f"{input_stem}_{args.n_gene_PC}_gene_PCs_{edge_tag}{dim_tag}"
run_tag = f"{prefix}_seed{args.seed}"
pca_cache = args.pca_cache or os.path.join(
    args.outdir, f"{input_stem}_{'raw' if args.no_log1p else 'log1p'}_{args.n_gene_PC}PCs.npy")
print(f"Run: {run_tag}")


# ----------------------------------------------------------------------------
# Seeds
# ----------------------------------------------------------------------------
def set_seed(seed, deterministic=False):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)


set_seed(args.seed, args.deterministic)

# the first visible GPU (job schedulers usually restrict visibility via CUDA_VISIBLE_DEVICES)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

# ----------------------------------------------------------------------------
# Memory tracking
# ----------------------------------------------------------------------------
memory = {}                                      # stage -> {cpu_peak_rss_gb, gpu_peak_allocated_gb, ...}


def cpu_peak_rss_gb():
    """Peak resident memory of this process so far (Linux reports ru_maxrss in KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def gpu_reset_peak():
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def record_memory(stage):
    """Store and print the peak CPU memory so far and the peak GPU memory since the last reset."""
    m = {"cpu_peak_rss_gb": round(cpu_peak_rss_gb(), 2)}
    if device.type == "cuda":
        m["gpu_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
        m["gpu_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved(device) / 1e9, 3)
    memory[stage] = m
    print(f"[memory] {stage}: " + ", ".join(f"{k} = {v}" for k, v in m.items()), flush=True)

# ----------------------------------------------------------------------------
# 1. Gene-expression PCs (cached across seeds)
# ----------------------------------------------------------------------------
t0 = time.time()
adata = sc.read_h5ad(args.input_file)
print(adata)

pca_variance = None
pca_source = "computed"
if args.reuse_larger_pca and not os.path.exists(pca_cache) and args.pca_cache is None:
    log_tag = "raw" if args.no_log1p else "log1p"
    candidates = []
    for f in glob.glob(os.path.join(args.outdir, f"{input_stem}_{log_tag}_*PCs.npy")):
        try:
            k = int(os.path.basename(f).rsplit("_", 1)[1].replace("PCs.npy", ""))
        except ValueError:
            continue
        if k > args.n_gene_PC:
            candidates.append((k, f))
    if candidates:
        k, f = min(candidates)                      # the smallest larger PCA
        X_np = np.load(f, mmap_mode="r")[:, :args.n_gene_PC].astype(np.float32)
        if X_np.shape[0] != adata.n_obs:
            raise ValueError(f"cached PCs {f} have {X_np.shape[0]} spots, expected {adata.n_obs}")
        np.save(pca_cache, X_np)
        pca_source = f"first {args.n_gene_PC} of {k} cached PCs ({os.path.basename(f)})"
        print(f"Using the {pca_source}; saved as {pca_cache}")
    else:
        print("No larger cached PCA found; computing the PCA")
if os.path.exists(pca_cache) and pca_source == "computed" and args.pca_cache is None and \
        np.load(pca_cache, mmap_mode="r").shape[1] == args.n_gene_PC:
    pca_source = "cache"
if os.path.exists(pca_cache):
    X_np = np.load(pca_cache)
    if X_np.shape != (adata.n_obs, args.n_gene_PC):
        raise ValueError(f"cached PCs {pca_cache} have shape {X_np.shape}, "
                         f"expected {(adata.n_obs, args.n_gene_PC)}; delete the cache or pass --pca_cache")
    print(f"Loaded cached gene PCs: {pca_cache}")
else:
    pca_input = adata.copy()
    if not args.no_log1p:
        print("Applying log1p before PCA ...")
        sc.pp.log1p(pca_input)
    print(f"Running PCA ({args.n_gene_PC} PCs, zero_center=False) ...")
    sc.tl.pca(pca_input, n_comps=args.n_gene_PC, zero_center=False)   # fixed random_state (scanpy default 0)
    X_np = np.asarray(pca_input.obsm["X_pca"][:, :args.n_gene_PC], dtype=np.float32)
    pca_variance = float(np.sum(pca_input.uns["pca"]["variance_ratio"]) * 100)
    print(f"Variance explained by {args.n_gene_PC} PCs: {pca_variance:.2f}%")
    del pca_input
    np.save(pca_cache, X_np)
    print(f"Cached gene PCs: {pca_cache}")
if issparse(X_np):
    X_np = X_np.toarray()
t_pca = time.time() - t0
record_memory("after_pca")

# ----------------------------------------------------------------------------
# 2. Graph
# ----------------------------------------------------------------------------
edge_index = torch.load(args.edge_index).to(torch.long)
if edge_index.dim() != 2 or edge_index.shape[0] != 2:
    raise ValueError(f"edge index must have shape (2, n_edges); got {tuple(edge_index.shape)}")
if int(edge_index.max()) >= adata.n_obs:
    raise ValueError(f"edge index refers to node {int(edge_index.max())}, but the data have {adata.n_obs} spots")
data = Data(x=torch.tensor(X_np, dtype=torch.float32), edge_index=edge_index)
print(f"GCN input: {data.num_nodes:,} spots, {data.num_node_features} features, {data.num_edges:,} edges")

# ----------------------------------------------------------------------------
# 3. Train
# ----------------------------------------------------------------------------
set_seed(args.seed, args.deterministic)          # re-seed right before weight initialization
model = GCNWithDecoder2(args.n_gene_PC, args.hidden_dim, args.output_dim).to(device)
if device.type == "cuda":
    torch.cuda.empty_cache()
gpu_reset_peak()                                 # GPU peak of the training stage only

t0 = time.time()
loss_history = model.fit(batches=[data], lr=args.lr, max_epochs=args.max_epochs,
                         update_interval=args.update_interval, weight_decay=args.weight_decay,
                         tol=args.tol, early_stopping=True, device=device)
t_train = time.time() - t0
print(f"Training: {len(loss_history)} epochs in {t_train:.1f} s; final loss {loss_history[-1]:.6f}")
record_memory("training")

torch.save(model.state_dict(), os.path.join(args.outdir, f"{run_tag}_GCN_model.pth"))
pd.DataFrame({"epoch": np.arange(len(loss_history)), "total_mse_loss": loss_history}).to_csv(
    os.path.join(args.outdir, f"{run_tag}_loss_history.csv"), index=False)

plt.figure()
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Total MSE Loss")
plt.title(f"GCN training loss (seed {args.seed}; {args.n_gene_PC} PCs; {edge_tag}; lr={args.lr})", fontsize=8)
plt.savefig(os.path.join(plotdir, f"{run_tag}_loss_plot.png"), dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 4. Embedding from the trained model (eval mode: no dropout)
# ----------------------------------------------------------------------------
t0 = time.time()
gpu_reset_peak()                                 # GPU peak of the embedding stage only
model.eval()
embeddings = model.predict(data, device=device).detach().cpu()
print(f"Embedding: {tuple(embeddings.shape)} in {time.time() - t0:.1f} s")
if not torch.isfinite(embeddings).all():
    raise ValueError("embedding contains NaN or infinite values")
torch.save(embeddings, os.path.join(args.outdir, f"{run_tag}_GCN_output.pt"))
record_memory("embedding")

# ----------------------------------------------------------------------------
# 5. MANNER input .h5ad: counts + embedding, without fields MANNER does not use
# ----------------------------------------------------------------------------
adata.obsm["X_gcn"] = embeddings.numpy().astype(np.float32)
for key in ["array_coords", "neighbors", "spatial"]:
    if key in adata.uns:
        del adata.uns[key]
if "hipt_spatial" in adata.obsm:
    del adata.obsm["hipt_spatial"]
adata.obsp.clear()
adata.var.drop(columns=["feature_types", "genome"], inplace=True, errors="ignore")
for c in ["hipt_x", "hipt_y"]:
    if c in adata.obs.columns:
        adata.obs[c] = adata.obs[c].astype(np.int32)
record_memory("end")
peak_memory = dict(
    cpu_peak_rss_gb=memory["end"]["cpu_peak_rss_gb"],
    gpu_peak_allocated_gb=max((m.get("gpu_peak_allocated_gb", 0) for m in memory.values()), default=None)
    if device.type == "cuda" else None,
    gpu_peak_reserved_gb=max((m.get("gpu_peak_reserved_gb", 0) for m in memory.values()), default=None)
    if device.type == "cuda" else None)
print(f"[memory] overall peaks: {peak_memory}")
adata.uns["gcn_training"] = dict(seed=args.seed, n_gene_PC=args.n_gene_PC, pca_source=pca_source,
                                 **{k: v for k, v in peak_memory.items() if v is not None},
                                 hidden_dim=args.hidden_dim,
                                 output_dim=args.output_dim, lr=args.lr, epochs=len(loss_history),
                                 edge_index=os.path.basename(args.edge_index))
print(adata)

out_h5ad = os.path.join(args.outdir, f"{run_tag}_GCN_embedding_cleaned.h5ad")
adata.write_h5ad(out_h5ad, compression="gzip")
print(f"Saved MANNER input: {out_h5ad}")

record_memory("after_write")                     # writing the .h5ad can raise the CPU peak
peak_memory["cpu_peak_rss_gb"] = memory["after_write"]["cpu_peak_rss_gb"]
summary = dict(run=run_tag, seed=args.seed, input_file=args.input_file, edge_index=args.edge_index,
               n_gene_PC=args.n_gene_PC, hidden_dim=args.hidden_dim, output_dim=args.output_dim,
               lr=args.lr, weight_decay=args.weight_decay, tol=args.tol, max_epochs=args.max_epochs,
               log1p=not args.no_log1p, deterministic=args.deterministic, pca_cache=pca_cache,
               pca_source=pca_source,
               pca_variance_explained_pct=pca_variance, n_spots=int(adata.n_obs),
               n_edges=int(edge_index.shape[1]), epochs_trained=len(loss_history),
               final_loss=float(loss_history[-1]), seconds_pca=round(t_pca, 1),
               seconds_train=round(t_train, 1), torch_version=torch.__version__,
               peak_memory=peak_memory, memory_by_stage=memory,
               device=str(device), gpu_name=torch.cuda.get_device_name(0) if device.type == "cuda" else None)
with open(os.path.join(args.outdir, f"{run_tag}_run_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
