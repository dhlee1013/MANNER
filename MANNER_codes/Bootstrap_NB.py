"""
MANNER's denoising decoder.

Decoder_NB_GCN_v3 (default) is the low-memory implementation: counts stay sparse and prediction is
batch-wise. Decoder_NB_GCN (dense) and Decoder_NB_GCN_v2 (chunk-wise output) fit the same model.

All decoders take raw counts in adata.X and the GCN embedding in adata.obsm["X_gcn"], estimate each
gene's reference dropout rate (Detect_Genes), train the negative binomial decoder (NBR_plnet), and
return the empirical Bayes posterior mean of each gene's expression in each spot.
"""
import os
import scanpy as sc
import anndata as ad

from Get_Disp import *
from Decoder_NBC import *


def NormalizeMat(Xmat):
    """Standardize each column to zero mean and unit variance."""
    Means = np.mean(Xmat, axis=0)
    Stds = np.std(Xmat, axis=0)
    NMat = (Xmat - Means) / Stds
    return NMat


def Decoder_NB_GCN(adata, device, min_cells=10, embed_size=None, batch_size=64, n_hidden1=128, n_hidden2=256, detect_outliers=False,
               learning_rate=1e-4, max_epochs=100, min_delta=1e-4, patience=6, lam=1.0, nper=1000):
    """
    Dense implementation of MANNER's decoder (the whole count matrix is held in memory).

    Parameters
    ----------
    adata : AnnData
        Raw counts in adata.X and the GCN embedding in adata.obsm["X_gcn"].
    device : torch.device
        Name of the GPU to be used.
    min_cells : int
        Genes expressed in fewer spots are removed.
    embed_size : int or None
        Width of the decoder input; None uses the width of obsm["X_gcn"].
    batch_size : int
        Minibatch size for training.
    n_hidden1, n_hidden2 : int
        Sizes of the decoder's hidden layers.
    detect_outliers : bool
        If True, denoise only genes flagged by Detect_Genes (var["is.DEN"] != 0).
    learning_rate, max_epochs, min_delta, patience :
        Optimizer and early-stopping settings.
    lam : float
        Weight of the dropout (KL) regularization.
    nper : int
        Bootstrap iterations in Detect_Genes.

    Returns
    -------
    AnnData with the posterior mean in X, and the decoder's prior mean, shape and rate in
    uns["predicted"], uns["pred_con"] and uns["pred_rate"].
    """
    print("No normalization or log1p transformation will be performed!")
    print("Filter out zero expressed genes")
    ## remove genes that are expressed in less than min_cell number of cells
    sc.pp.filter_genes(adata, min_cells=min_cells)
    print(f"Number of genes remaining after filtering (min_cells={min_cells}): {adata.n_vars}")

    print("Estimate dispersion and reference dropout rates: input must be RAW COUNTS!")
    adata2 = Detect_Genes(adata, nper = nper, quantile = 0.95, permutated="gene", threshold_value=0.99)

    print("Prepare the input for de-noising")
    if detect_outliers:
        den_ids = np.where(adata2.var["is.DEN"] != 0)[0]
        den_adata = adata2[:, den_ids]
    else:
        den_ids = np.arange(adata2.shape[1])
        den_adata = adata2

    Ymat = den_adata.X  # raw counts
    Y = torch.tensor(Ymat, dtype=torch.float32).to(device)

    print("Using GCN embedding as input")
    X1 = torch.tensor(adata2.obsm["X_gcn"], dtype=torch.float32, device=device)
    # decoder input width = width of obsm["X_gcn"] (64 for the GCN embedding; e.g. 300 for gene PCs)
    if embed_size is None:
        embed_size = X1.shape[1]
    elif embed_size != X1.shape[1]:
        raise ValueError(f"embed_size={embed_size} but obsm['X_gcn'] has {X1.shape[1]} columns")
    print(f"Decoder input: obsm['X_gcn'] with {embed_size} dimensions")

    # Reference dropout per denoised gene (optimized phi), used by the KL term
    ref_dropout = torch.tensor(adata2.var["RefDropout"].to_numpy()[den_ids], dtype=torch.float32)

    n_sample, n_gene = Y.shape
    Trdataset = TrDataset(X1=X1, Y=Y)
    nval = int(len(Y) * 0.2)
    ntrain = len(Y) - nval
    train_set, val_set = random_split(Trdataset, [ntrain, nval])

    Train_dataloader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    Val_dataloader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)

    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=min_delta, patience=patience, verbose=True, mode="min")

    # one GPU; with several GPUs, Lightning's 'ddp' strategy is used
    num_gpus = 1

    if num_gpus > 1:
        strategy = 'ddp'
        trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=[early_stop_callback],
            accelerator='gpu',
            devices=num_gpus,
            strategy=strategy
        )
    else:
        trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=[early_stop_callback],
            accelerator='gpu',
            devices=num_gpus
        )

    plmodel = NBR_plnet(n_embed=embed_size, n_hidden1=n_hidden1, n_hidden2=n_hidden2, n_output=n_gene,
                        ref_dropout=ref_dropout, lam=lam, learning_rate=learning_rate)
    trainer.fit(plmodel, train_dataloaders=Train_dataloader, val_dataloaders=Val_dataloader)

    print("Calculating denoised matrix")
    pred_con_gpu, pred_rate_gpu = plmodel(X1)

    # Prior mean, shape and rate, moved to the CPU in batches to limit GPU memory
    batch_size = 5000
    ypreds_list = []
    pred_rate_list = []
    pred_con_list = []

    for i in range(0, Y.shape[0], batch_size):
        batch_pred_con = pred_con_gpu[i:i + batch_size]
        batch_pred_rate = pred_rate_gpu[i:i + batch_size]

        # prior mean of the Gamma-Poisson distribution: alpha / beta (con / rate)
        batch_ypreds = batch_pred_con / batch_pred_rate

        ypreds_list.append(batch_ypreds.detach().cpu().numpy())
        pred_con_list.append(batch_pred_con.detach().cpu().numpy())
        pred_rate_list.append(batch_pred_rate.detach().cpu().numpy())


    ypreds = np.vstack(ypreds_list)
    pred_con = np.vstack(pred_con_list)
    pred_rate = np.vstack(pred_rate_list)

    del pred_con_gpu, pred_rate_gpu
    del ypreds_list, pred_con_list, pred_rate_list, batch_pred_con, batch_pred_rate
    torch.cuda.empty_cache()

    print("Empirical bayes estimation")
    Y = Y.detach().cpu().numpy()
    ypost = (Y + pred_rate * ypreds) / (pred_rate + 1)
    # posterior mean, rounded to 4 decimals (float32)
    adata2[:, den_ids] = np.round(ypost, 4).astype(np.float32)

    # prior mean, shape and rate, rounded to 3 decimals (float32)
    ypreds = np.round(ypreds, 3).astype(np.float32)
    pred_con = np.round(pred_con, 3).astype(np.float32)
    pred_rate = np.round(pred_rate, 3).astype(np.float32)

    adata2.uns["predicted"] = ypreds
    adata2.uns["pred_con"] = pred_con
    adata2.uns["pred_rate"] = pred_rate

    return adata2


def Decoder_NB_GCN_v2(adata, device, min_cells=10, embed_size=None, batch_size=64, 
                   n_hidden1=128, n_hidden2=256, detect_outliers=False,
                   learning_rate=1e-4, max_epochs=100, min_delta=1e-4, patience=6,
                   output_path=None, output_filename=None, n_chunks=4, batch_size_pred=5000,
                   lam=1.0, nper=1000
                   ):
    """
    MANNER's decoder (same model as Decoder_NB_GCN) with chunk-wise prediction, optionally saving each
    chunk of spots as a separate .h5ad file.

    Parameters
    ----------
    adata : AnnData
        Raw counts in adata.X and the GCN embedding in adata.obsm["X_gcn"].
    device : torch.device
        CUDA or CPU device.
    Other model and training parameters are as in Decoder_NB_GCN.
    output_path : str, optional
        Directory to save output .h5ad files.
    output_filename : str, optional
        Base filename for output .h5ad files.
    n_chunks : int, default 4
        Number of chunks to split the dataset for memory efficiency.
    batch_size_pred : int, default 5000
        Batch size for GPU prediction within each chunk.
    
    Returns
    -------
    AnnData or None
        The concatenated chunks if output_path/output_filename are not given; otherwise None (the chunks
        are saved as files).
    """

    print("No normalization or log1p transformation will be performed!")
    print("Filter out zero expressed genes")
    sc.pp.filter_genes(adata, min_cells=min_cells)

    adata2 = Detect_Genes(adata, nper=nper, quantile=0.95, permutated="gene", threshold_value=0.99)
    if detect_outliers:
        den_ids = np.where(adata2.var["is.DEN"] != 0)[0]
        den_adata = adata2[:, den_ids]
    else:
        den_ids = np.arange(adata2.shape[1])
        den_adata = adata2

    # dataset tensors stay on the CPU
    Ymat = den_adata.X
    Y = torch.tensor(Ymat, dtype=torch.float32)
    X1 = torch.tensor(adata2.obsm["X_gcn"], dtype=torch.float32)
    # decoder input width = width of obsm["X_gcn"] (64 for the GCN embedding; e.g. 300 for gene PCs)
    if embed_size is None:
        embed_size = X1.shape[1]
    elif embed_size != X1.shape[1]:
        raise ValueError(f"embed_size={embed_size} but obsm['X_gcn'] has {X1.shape[1]} columns")
    print(f"Decoder input: obsm['X_gcn'] with {embed_size} dimensions")
    ref_dropout = torch.tensor(adata2.var["RefDropout"].to_numpy()[den_ids], dtype=torch.float32)

    n_sample, n_gene = Y.shape
    Trdataset = TrDataset(X1=X1, Y=Y)

    nval = int(len(Y) * 0.2)
    ntrain = len(Y) - nval
    train_set, val_set = random_split(Trdataset, [ntrain, nval])

    # one DataLoader worker per CPU core
    num_cores = os.cpu_count()
    num_workers = num_cores if num_cores is not None else 4

    Train_dataloader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    Val_dataloader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=min_delta, patience=patience, verbose=True, mode="min")

    num_gpus = 1
    trainer_kwargs = dict(max_epochs=max_epochs, callbacks=[early_stop_callback],
                          accelerator='gpu', devices=num_gpus)
    if num_gpus > 1:
        trainer_kwargs["strategy"] = "ddp"
    trainer = pl.Trainer(**trainer_kwargs)

    plmodel = NBR_plnet(n_embed=embed_size, n_hidden1=n_hidden1, n_hidden2=n_hidden2, 
                        n_output=n_gene, ref_dropout=ref_dropout, lam=lam, learning_rate=learning_rate)

    trainer.fit(plmodel, train_dataloaders=Train_dataloader, val_dataloaders=Val_dataloader)

    # chunk-wise prediction with the trained model
    chunk_size = n_sample//n_chunks

    adata_chunks = []

    for i in range(n_chunks):
        start = i * chunk_size
        end = n_sample if i == n_chunks - 1 else (i + 1) * chunk_size

        print(f"Predicting chunk {i+1}/{n_chunks}: spots {start} to {end}")

        pred_con_list, pred_rate_list, ypreds_list = [], [], []
        for j in range(start, end, batch_size_pred):
            batch_X = X1[j:min(j + batch_size_pred, end)].to(device)
            batch_con, batch_rate = plmodel(batch_X)

            con_np = batch_con.detach().cpu().numpy()
            rate_np = batch_rate.detach().cpu().numpy()

            pred_con_list.append(con_np)
            pred_rate_list.append(rate_np)

            ypreds_list.append(con_np / rate_np)

        pred_con_chunk = np.vstack(pred_con_list).astype(np.float32)
        pred_rate_chunk = np.vstack(pred_rate_list).astype(np.float32)
        ypred_chunk = np.vstack(ypreds_list).astype(np.float32)

        # empirical Bayes posterior mean
        Y_cpu_chunk = Y[start:end, :].detach().cpu().numpy()
        ypost_chunk = (Y_cpu_chunk + (pred_rate_chunk * ypred_chunk)) / (pred_rate_chunk + 1)
        ypost_chunk = np.round(ypost_chunk, 4).astype(np.float32)

        if output_path is not None and output_filename is not None:
            chunk_filename = f"{os.path.splitext(output_filename)[0]}_chunk{i+1}.h5ad"
            os.makedirs(output_path, exist_ok=True)

            ad_chunk = ad.AnnData(X=ypost_chunk)
            ad_chunk.obs = adata2.obs[start:end].copy()
            ad_chunk.var = adata2.var.copy()

            ad_chunk.uns["pred_con"] = np.round(pred_con_chunk, 3)
            ad_chunk.uns["pred_rate"] = np.round(pred_rate_chunk, 3)
            ad_chunk.uns["predicted"] = np.round(ypred_chunk, 3)

            ad_chunk.write_h5ad(os.path.join(output_path, chunk_filename), compression="gzip")
            print(f"Chunk {i+1} saved: {chunk_filename}")

            del pred_con_chunk, pred_rate_chunk, ypred_chunk, ypost_chunk
            del pred_con_list, pred_rate_list, ypreds_list
            torch.cuda.empty_cache()
            
        else:
            adata_chunks.append(ad.AnnData(X=ypost_chunk))

    if not adata_chunks:
        return None
    else:
        return ad.concat(adata_chunks, axis=0)


class SparseRowDataset(torch.utils.data.Dataset):
    """Returns spot indices; SparseRowCollate builds dense minibatches from the CSR matrix."""
    def __init__(self, n_spots):
        self.n = n_spots

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return index


class SparseRowCollate:
    """Densify only the rows of the current minibatch (picklable for DataLoader workers)."""
    def __init__(self, X1, Y_csr):
        self.X1 = X1          # torch.FloatTensor (n_spots, n_embed), CPU
        self.Y = Y_csr        # scipy.sparse.csr_matrix, float32

    def __call__(self, indices):
        idx = np.asarray(indices, dtype=np.int64)
        x1 = self.X1[torch.from_numpy(idx)]
        y = torch.from_numpy(self.Y[idx].toarray())
        return x1, y


def _resolve_output_genes(var_names, output_genes):
    """'all' (or None) -> every gene; list/array of gene names -> those genes."""
    if output_genes is None or (isinstance(output_genes, str) and output_genes == "all"):
        return np.arange(len(var_names))
    wanted = set(output_genes)
    cols = np.array([i for i, g in enumerate(var_names) if g in wanted], dtype=np.int64)
    if len(cols) == 0:
        raise ValueError(f"No genes selected for output (output_genes={output_genes!r}).")
    return cols


def Decoder_NB_GCN_v3(adata, device, min_cells=10, embed_size=None, batch_size=256,
                      n_hidden1=128, n_hidden2=256, detect_outliers=False,
                      learning_rate=1e-4, max_epochs=100, min_delta=1e-4, patience=6,
                      lam=1.0, nper=1000, seed=0,
                      output_genes="all", pred_batch_size=5000, num_workers=4,
                      memmap_path=None, log_dir=None):
    """
    Low-memory implementation of MANNER's decoder (default); same model and training objective as
    Decoder_NB_GCN:
      - counts stay sparse (CSR); minibatches are densified on the fly
      - Detect_Genes statistics are computed from the sparse matrix
      - prediction and the empirical Bayes posterior are computed batch-wise under
        torch.inference_mode(), written straight into one preallocated output array
      - output_genes restricts the SAVED genes (training always uses all genes):
          "all" | list of gene names
      - memmap_path: if given, the output matrix is a disk-backed .npy memmap instead of RAM
      - log_dir: if given, per-epoch train/val loss, NLL and KL are written there (CSVLogger)
    uns["train_info"] records the stopping epoch, best validation loss and optimized rho.
    Posterior mean: E[lambda | Y] = (Y + alpha) / (1 + beta), identical to
    (Y + beta * mu) / (beta + 1) with mu = alpha / beta.
    """
    import scipy.sparse as sp

    print("No normalization or log1p transformation will be performed!")
    if not sp.issparse(adata.X):
        adata.X = sp.csr_matrix(adata.X)
    adata.X = adata.X.tocsr().astype(np.float32)

    sc.pp.filter_genes(adata, min_cells=min_cells)
    print(f"Number of genes remaining after filtering (min_cells={min_cells}): {adata.n_vars}")

    adata2 = Detect_Genes(adata, nper=nper, quantile=0.95, permutated="gene", threshold_value=0.99)
    if detect_outliers:
        den_ids = np.where(adata2.var["is.DEN"] != 0)[0]
    else:
        den_ids = np.arange(adata2.n_vars)

    Y_csr = adata2.X[:, den_ids].tocsr() if detect_outliers else adata2.X
    X1 = torch.tensor(adata2.obsm["X_gcn"], dtype=torch.float32)          # CPU
    # decoder input width = width of obsm["X_gcn"] (64 for the GCN embedding; e.g. 300 for gene PCs)
    if embed_size is None:
        embed_size = X1.shape[1]
    elif embed_size != X1.shape[1]:
        raise ValueError(f"embed_size={embed_size} but obsm['X_gcn'] has {X1.shape[1]} columns")
    print(f"Decoder input: obsm['X_gcn'] with {embed_size} dimensions")
    ref_dropout = torch.tensor(adata2.var["RefDropout"].to_numpy()[den_ids], dtype=torch.float32)
    n_sample, n_gene = Y_csr.shape
    den_names = adata2.var_names[den_ids]
    print(f"Counts kept sparse: {Y_csr.nnz:,} nonzeros "
          f"({Y_csr.nnz / (n_sample * n_gene):.2%} of {n_sample:,} x {n_gene:,})")

    # ---- training: sparse rows densified per minibatch ----
    dataset = SparseRowDataset(n_sample)
    nval = int(n_sample * 0.2)
    gen = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [n_sample - nval, nval], generator=gen)
    collate = SparseRowCollate(X1, Y_csr)
    loader_kw = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=collate,
                     pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    Train_dataloader = DataLoader(train_set, shuffle=True, **loader_kw)
    Val_dataloader = DataLoader(val_set, shuffle=False, **loader_kw)

    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=min_delta,
                                        patience=patience, verbose=True, mode="min")
    logger = True
    if log_dir is not None:
        from pytorch_lightning.loggers import CSVLogger
        logger = CSVLogger(save_dir=log_dir, name="manner")
    trainer = pl.Trainer(max_epochs=max_epochs, callbacks=[early_stop_callback],
                         accelerator="gpu", devices=1, logger=logger)
    plmodel = NBR_plnet(n_embed=embed_size, n_hidden1=n_hidden1, n_hidden2=n_hidden2,
                        n_output=n_gene, ref_dropout=ref_dropout, lam=lam,
                        learning_rate=learning_rate)
    trainer.fit(plmodel, train_dataloaders=Train_dataloader, val_dataloaders=Val_dataloader)
    best = early_stop_callback.best_score
    train_info = dict(stopped_epoch=int(trainer.current_epoch),
                      best_val_loss=float(best) if best is not None else float("nan"),
                      optimized_rho=float(np.ravel(adata2.uns["optimized_rho"])[0]),
                      metrics_csv=(os.path.join(logger.log_dir, "metrics.csv")
                                   if log_dir is not None else ""))
    print(f"Training info: {train_info}")

    # ---- inference: batch-wise, no autograd, one preallocated output ----
    out_cols = _resolve_output_genes(den_names, output_genes)
    out_cols_t = torch.as_tensor(out_cols, device=device)
    Y_out = Y_csr[:, out_cols].tocsr() if len(out_cols) < n_gene else Y_csr
    n_out = len(out_cols)
    print(f"Writing posterior for {n_out:,} of {n_gene:,} genes "
          f"({n_sample * n_out * 4 / 1e9:.1f} GB float32)")

    if memmap_path is not None:
        ypost = np.lib.format.open_memmap(memmap_path, mode="w+", dtype=np.float32,
                                          shape=(n_sample, n_out))
    else:
        ypost = np.empty((n_sample, n_out), dtype=np.float32)

    plmodel = plmodel.to(device).eval()
    with torch.inference_mode():
        for start in range(0, n_sample, pred_batch_size):
            end = min(start + pred_batch_size, n_sample)
            con, rate = plmodel(X1[start:end].to(device, non_blocking=True))
            con, rate = con[:, out_cols_t], rate[:, out_cols_t]
            y = torch.from_numpy(Y_out[start:end].toarray()).to(device, non_blocking=True)
            post = torch.round((y + con) / (rate + 1.0), decimals=4)
            ypost[start:end] = post.cpu().numpy()
    if memmap_path is not None:
        ypost.flush()
    torch.cuda.empty_cache()

    out = ad.AnnData(X=ypost, obs=adata2.obs.copy(), var=adata2.var.iloc[den_ids[out_cols]].copy())
    for k in adata2.obsm.keys():
        out.obsm[k] = adata2.obsm[k]
    if "spatial" in adata2.uns:
        out.uns["spatial"] = adata2.uns["spatial"]
    out.uns["train_info"] = train_info

    if torch.cuda.is_available():
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    return out
