"""
Preprocessing utilities for MANNER and for the benchmarked methods.

  generate_gene_stats_table   summary statistics (mean, median, SD, dropout rate, rank) of selected genes
  create_GCN_random_batch     GCN inputs: per spot, the histology-embedding PCs and the neighborhood
                              graph (edge index), optionally for random batches of spots
  create_saver_input_batches  SAVER inputs: count matrices (Parquet) and spot coordinates for random batches
  create_dca_input            DCA input: .h5ad compatible with the older AnnData version used by DCA
"""
import os
import gc

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse
from scipy.sparse import issparse
from anndata import read_h5ad
from sklearn.decomposition import PCA
from tqdm import tqdm
import h5py
import hnswlib
import torch


def generate_gene_stats_table(adata, gene_list, outdir):
    """
    Mean, median, standard deviation, dropout rate (fraction of zero spots) and overall expression rank
    of selected genes; saved as outdir/marker_gene_mean_SD_dropout_rank_table.csv.

    The gene search is case-insensitive.

    :param adata: anndata.AnnData object containing gene expression data.
    :param gene_list: A list of gene names (strings) to analyze.
    :param outdir: Output folder.
    :return: A pandas DataFrame with the calculated statistics.
    """
    # Create a case-insensitive mapping of gene names to their indices
    adata_gene_map = {gene.lower(): gene for gene in adata.var_names}
    
    # Filter the input gene list to only include genes present in adata.var_names,
    # making the search case-insensitive.
    present_genes = []
    for gene in gene_list:
        gene_lower = gene.lower()
        if gene_lower in adata_gene_map:
            present_genes.append(adata_gene_map[gene_lower])

    if len(present_genes) != len(gene_list):
        not_found_count = len(gene_list) - len(present_genes)
        print(f"Warning: {not_found_count} genes were not found in adata.var_names and will be skipped.")
    
    # Total expression of every gene, for the overall rank
    print("Calculating overall gene expression sums for ranking...")
    try:
        total_gene_sums = np.array(adata.X.sum(axis=0)).flatten()
    except AttributeError:
        # Handle cases where adata.X is already a numpy array
        total_gene_sums = np.array(adata.X.sum(axis=0)).flatten()
        
    # Rank of each gene by total expression (1 = highest)
    ranked_gene_indices = np.argsort(total_gene_sums)[::-1]
    
    rank_map = {idx: i + 1 for i, idx in enumerate(ranked_gene_indices)}
    
    gene_stats = []

    print("Calculating statistics for specified genes...")
    for gene in tqdm(present_genes):
        gene_index = adata.var_names.get_loc(gene)
        try:
            expression_data = adata[:, gene].X.toarray().flatten()
        except AttributeError:
            # Handle cases where adata.X is already a numpy array
            expression_data = adata[:, gene].X.flatten()

        mean_expr = np.mean(expression_data)
        median_expr = np.median(expression_data)
        std_dev_expr = np.std(expression_data)
        
        # dropout rate: proportion of spots with zero counts
        num_zeros = np.sum(expression_data == 0)
        dropout_rate = num_zeros / len(expression_data)
        
        rank = rank_map.get(gene_index, "N/A")

        gene_stats.append({
            "Gene": gene,
            "Mean": mean_expr,
            "Median": median_expr,
            "SD": std_dev_expr,
            "Dropout Rate": dropout_rate,
            "Rank": rank
        })
        
    stats_df = pd.DataFrame(gene_stats)
    stats_df = stats_df.sort_values(by="Mean", ascending=False).reset_index(drop=True)

    os.makedirs(outdir, exist_ok=True)
    stats_df.to_csv(os.path.join(outdir, "marker_gene_mean_SD_dropout_rank_table.csv"), index=False)
    
    return stats_df

def create_GCN_random_batch(adata, hipt_data, batch_outdir, output_header, n_XY_knn=None, 
                     n_HIPT_knn=25, n_hipt_PC = 50, remove_low_genes=False,
                     batch_size = 0, verbose=True, apply_log1p=False, xy_coords="raw"):
    """
    Build GCN inputs for the whole dataset or for random batches of spots: an .h5ad with the raw counts
    and the first n_hipt_PC PCs of each spot's HIPT image embedding (obsm["hipt_embedding"]), and the
    neighborhood graph as an edge_index tensor (.pt).

    Keep the counts raw (apply_log1p=False): MANNER's dispersion and dropout estimation requires raw counts.

    Parameters
    ----------
    adata : AnnData
        Raw counts, with obs columns array_row, array_col, hipt_x and hipt_y (the spot's position in the
        HIPT embedding grid), and raw_x, raw_y if xy_coords="raw".
    hipt_data : np.ndarray
        HIPT embedding of shape (576, y, x).
    batch_outdir : str
        Output folder.
    output_header : str
        Prefix of the output file names (followed by the batch number).
    n_XY_knn, n_HIPT_knn : int or None
        Numbers of spatial and morphological neighbors (see below).
    n_hipt_PC : int
        Number of PCs of the HIPT embedding used for the morphological KNN.
    remove_low_genes : bool
        Remove genes below the 25th percentile of mean expression.
    batch_size : int
        Number of random batches of spots; 0 = the whole dataset as one batch.
    apply_log1p : bool
        Apply log1p to the counts (not recommended; see above).
    xy_coords : {"raw", "hipt", "array"}
        Coordinates used for the spatial KNN: raw_x/raw_y, hipt_x/hipt_y or array_row/array_col.

    Neighborhood graph:
      n_HIPT_knn > 0, n_XY_knn None   -> morphology only (HIPT-embedding KNN, cosine) [default MANNER]
      n_HIPT_knn > 0, n_XY_knn > 0    -> ALTERNATING UNION of morphology and spatial KNN: exactly
                                         n_HIPT_knn + n_XY_knn - 1 neighbors per spot (the spot itself,
                                         n_HIPT_knn - 1 morphological and n_XY_knn - 1 spatial), taken
                                         alternately from the two ranked lists; a neighbor already chosen
                                         is skipped and replaced by the next-ranked neighbor of the same
                                         list, so overlap between the graphs never reduces the count.
                                         e.g. n_HIPT_knn=13, n_XY_knn=13 -> 25 neighbors per spot
      n_HIPT_knn None/0, n_XY_knn > 0 -> spatial only
    Both graphs list k neighbors per spot INCLUDING the spot itself, as edges (spot -> neighbor),
    i.e. edge_index[0] = query spot.
    """

    ## Check the neighborhood-graph arguments
    use_hipt_knn = n_HIPT_knn is not None and n_HIPT_knn > 0
    use_xy_knn = n_XY_knn is not None and n_XY_knn > 0
    if not (use_hipt_knn or use_xy_knn):
        raise ValueError("At least one of n_HIPT_knn or n_XY_knn must be a positive integer.")
    xy_coord_cols = {"raw": ("raw_x", "raw_y"), "hipt": ("hipt_x", "hipt_y"),
                     "array": ("array_row", "array_col")}
    if use_xy_knn:
        if xy_coords not in xy_coord_cols:
            raise ValueError(f"xy_coords must be one of {list(xy_coord_cols)}, got {xy_coords!r}")
        missing_cols = [c for c in xy_coord_cols[xy_coords] if c not in adata.obs.columns]
        if missing_cols:
            raise KeyError(f"adata.obs is missing {missing_cols} needed for xy_coords={xy_coords!r}")
    # neighbors per spot: single graph = its k; alternating union = n_HIPT_knn + n_XY_knn - 1 (each k includes
    # the spot itself, which is counted once). For the union, each graph is queried for k_total candidates so
    # that neighbors skipped as duplicates can always be replaced by the next-ranked ones.
    use_union = use_hipt_knn and use_xy_knn
    k_total = (n_HIPT_knn + n_XY_knn - 1) if use_union else (n_HIPT_knn if use_hipt_knn else n_XY_knn)
    k_query_hipt = k_total if use_union else n_HIPT_knn
    k_query_xy = k_total if use_union else n_XY_knn
    if k_total >= adata.n_obs:
        raise ValueError(f"{k_total} neighbors requested, but the data have only {adata.n_obs} spots")
    graph_type = (f"hipt+xy alternating union ({k_total} neighbors per spot)" if use_union else
                  "hipt only" if use_hipt_knn else "xy only")
    print(f"neighborhood graph: {graph_type} (n_HIPT_knn={n_HIPT_knn}, n_XY_knn={n_XY_knn}"
          + (f", xy_coords='{xy_coords}'" if use_xy_knn else "") + ")")

    os.makedirs(batch_outdir, exist_ok=True)

    if scipy.sparse.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = adata.X.astype(np.float32)

    # MANNER's dropout-rate estimation requires raw counts 
    if apply_log1p:
        print("Applying log(x + 1) transformation to adata.X...")
        sc.pp.log1p(adata)
        print(adata)
    else:
        print("SKIPPING log(x + 1) transformation!!!")

    if remove_low_genes:
        print("Removing 25th percentile of genes based on on mean expression!")
        if issparse(adata.X):
            print("adata.X is sparse!")
            gene_means = np.array(adata.X.mean(axis=0)).flatten()  
        else:
            print("adata.X is NOT sparse!")
            gene_means = np.mean(adata.X, axis=0)

        q1_threshold = np.percentile(gene_means, 25)

        genes_to_keep = np.where(gene_means >= q1_threshold)[0]

        adata_filtered = adata[:, genes_to_keep]
        adata = adata_filtered
        print("adata with lowest 25th percentile genes removed: ", adata)
    else:
        print("Using all genes in the dataset!!")

    # PCs of the HIPT embedding (576, y, x) -> (n_hipt_PC, y, x), for the morphological KNN
    hipt_data_reshaped = hipt_data.reshape(576, -1)  # (576, y * x)
    pca = PCA(n_components=n_hipt_PC)
    hipt_data_PC_flat = pca.fit_transform(hipt_data_reshaped.T).T  # Transpose before and after PCA

    cumulative_variance = np.sum(pca.explained_variance_ratio_)
    print(f"Variance explained by the first {n_hipt_PC} PCs: {cumulative_variance * 100:.2f}%")
    hipt_data_PC = hipt_data_PC_flat.reshape(n_hipt_PC, hipt_data.shape[1], hipt_data.shape[2])

    print("Reduced hipt_data shape:", hipt_data_PC.shape)

    def construct_knn_graph_hnsw_adata(adata, embedding_key="hipt_embedding", k=25, space="cosine"):
            """
            Constructs a KNN graph using hnswlib from the specified embedding in adata.obsm.

            Parameters:
            - adata: AnnData object containing the embedding in obsm.
            - embedding_key: Key in adata.obsm where the embedding is stored.
            - k: Number of nearest neighbors to find.
            - space: Distance metric for HNSW ('l2', 'cosine', etc.).

            Returns:
            - edge_index: PyTorch tensor of shape (2, num_edges), representing the adjacency list of the KNN graph.
            """
            data = adata.obsm[embedding_key].astype(np.float32)
            num_samples, dim = data.shape

            # approximate nearest neighbors (HNSW index)
            p = hnswlib.Index(space=space, dim=dim)
            p.init_index(max_elements=num_samples, ef_construction=200, M=16)
            p.add_items(data)

            p.set_ef(50)
            indices, distances = p.knn_query(data, k=k)

            row_indices = np.repeat(np.arange(num_samples), k)
            col_indices = indices.flatten()
            edge_index = torch.tensor(np.vstack((row_indices, col_indices)), dtype=torch.long)

            return edge_index

    def construct_knn_graph_xy(coords, k=25):
        """
        Exact Euclidean KNN on 2-D spot coordinates (k neighbors INCLUDING the spot itself,
        matching the HIPT graph convention). Returns edge_index as a (2, n*k) NumPy array,
        row 0 = query spot, row 1 = neighbor.
        """
        from sklearn.neighbors import NearestNeighbors
        coords = np.asarray(coords, dtype=np.float64)
        nn = NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(coords)
        _, indices = nn.kneighbors(coords)
        rows = np.repeat(np.arange(coords.shape[0]), k)
        return np.vstack((rows, indices.ravel())).astype(np.int64)

    def alternating_union_edge_index(idx_a, idx_b, quota_a, quota_b):
        """
        Exactly 1 + quota_a + quota_b neighbors per spot: the spot itself, then neighbors taken alternately
        from the ranked lists idx_a and idx_b (rows: spots; columns: neighbors from nearest to farthest),
        starting with idx_a. A neighbor already chosen (including the spot itself, which may appear anywhere
        among tied neighbors) is skipped and the same list moves to its next entry, so each list contributes
        its quota of distinct neighbors. If a list runs out of candidates, the other list fills the gap.
        Returns (edge_index (2, n * k), stats dict); edge_index[0] = query spot, as in the other graphs.
        """
        idx_a = np.asarray(idx_a, dtype=np.int64)
        idx_b = np.asarray(idx_b, dtype=np.int64)
        n = idx_a.shape[0]
        k = 1 + quota_a + quota_b
        out = np.empty((n, k), dtype=np.int64)
        n_a = np.zeros(n, dtype=np.int64)
        n_b = np.zeros(n, dtype=np.int64)
        n_dup = np.zeros(n, dtype=np.int64)
        n_short = 0
        for s_ in range(n):
            chosen, seen = [s_], {s_}
            a_list, b_list = idx_a[s_], idx_b[s_]
            ia = ib = 0
            na = nb = 0
            turn_a = True
            while len(chosen) < k:
                use_a = na < quota_a and (turn_a or nb >= quota_b)
                if use_a and ia >= len(a_list):
                    use_a = False                         # list a exhausted
                if not use_a and ib >= len(b_list):
                    if ia < len(a_list):
                        use_a = True                      # list b exhausted: fill from a
                    else:
                        break
                if use_a:
                    cand = a_list[ia]; ia += 1
                else:
                    cand = b_list[ib]; ib += 1
                if cand in seen:
                    if cand != s_:
                        n_dup[s_] += 1
                    continue                              # same list moves to its next entry
                seen.add(cand)
                chosen.append(cand)
                if use_a:
                    na += 1
                else:
                    nb += 1
                turn_a = not use_a
            if len(chosen) < k:                           # only if both lists were too short
                n_short += 1
                chosen += [s_] * (k - len(chosen))
            out[s_] = chosen
            n_a[s_], n_b[s_] = na, nb
        edge_index = np.vstack((np.repeat(np.arange(n), k), out.ravel())).astype(np.int64)
        stats = dict(k=k, mean_from_a=float(n_a.mean()), mean_from_b=float(n_b.mean()),
                     mean_duplicates_skipped=float(n_dup.mean()), spots_short=int(n_short))
        return edge_index, stats

    raw_x_range = (adata.obs['array_row'].min(), adata.obs['array_row'].max())
    raw_y_range = (adata.obs['array_col'].min(), adata.obs['array_col'].max())

    print(f"raw data X range: {raw_x_range}")
    print(f"raw data Y range: {raw_y_range}") 

    # Random batches of spots (batch_size = number of batches; 0 = whole dataset)
    if batch_size > 0:
        n_spots = adata.n_obs
        np.random.seed(42)
        all_indices = np.random.permutation(n_spots)
        split_size = n_spots // batch_size
        batch_indices = []

        for i in range(batch_size):
            start = i * split_size
            end = (i + 1) * split_size if i < batch_size - 1 else n_spots  # last batch gets the remainder
            batch_indices.append(all_indices[start:end])
        for i, idx in enumerate(batch_indices):
            print(f"Batch {i+1}: {len(idx)} spots")
    else:
        batch_indices = [0]  # entire dataset as a single batch


    for i, idx in enumerate(batch_indices):
        subset_tmp = adata if batch_size == 0 else adata[idx].copy()
        
        # coordinates for the spatial KNN, taken before array_row/array_col are moved to .uns
        if use_xy_knn:
            xy_matrix = subset_tmp.obs[list(xy_coord_cols[xy_coords])].to_numpy(dtype=np.float64)
            if xy_coords == "hipt":
                xy_matrix = np.round(xy_matrix)               # same rounding as the HIPT matching below
            n_tied = subset_tmp.n_obs - np.unique(xy_matrix, axis=0).shape[0]
            if n_tied > 0:
                print(f"NOTE: {n_tied:,} spots share their {xy_coords} coordinates with another spot; "
                      "their spatial neighbors among tied spots are arbitrary.")

        subset_tmp.uns["array_coords"] = subset_tmp.obs[["array_row", "array_col"]].copy()

        subset_tmp.obs = subset_tmp.obs.drop(columns=["array_row", "array_col"])

        # integer positions in the HIPT embedding grid
        subset_tmp.obs['hipt_x'] = subset_tmp.obs['hipt_x'].round().astype(int)
        subset_tmp.obs['hipt_y'] = subset_tmp.obs['hipt_y'].round().astype(int)

        subset_tmp.obsm['hipt_spatial'] = subset_tmp.obs[['hipt_x', 'hipt_y']].values

        # spatial KNN: exact KNN on the chosen coordinates (a fixed number of neighbors per spot)
        if use_xy_knn:
            edge_index_xy = construct_knn_graph_xy(xy_matrix, k=k_query_xy)
            print(f"(x,y)-based KNN computed on {xy_coords} coordinates: {edge_index_xy.shape[1]:,} edges")
        else:
            print("n_XY_knn is None, skipping (x,y)-based KNN computation.")

        # HIPT-embedding PCs of each spot, matched by its (hipt_x, hipt_y) position in the embedding grid
        hipt_match = pd.DataFrame({
            "spot_ID": subset_tmp.obs.index,
            "hipt_x": subset_tmp.obs["hipt_x"].astype(int),
            "hipt_y": subset_tmp.obs["hipt_y"].astype(int)
        })

        # keep positions inside the embedding grid
        max_x, max_y = hipt_data_PC.shape[2], hipt_data_PC.shape[1]
        valid_mask = (hipt_match["hipt_x"] < max_x) & (hipt_match["hipt_y"] < max_y)
        hipt_match = hipt_match[valid_mask]

        # PCs of each unique position, merged back to the spots
        unique_coords = hipt_match[["hipt_x", "hipt_y"]].drop_duplicates()

        def extract_pc(row):
            return hipt_data_PC[:, row["hipt_y"], row["hipt_x"]]

        unique_coords["hipt_PC"] = unique_coords.apply(extract_pc, axis=1)

        hipt_PC_cols = [f"PC{j+1}" for j in range(hipt_data_PC.shape[0])]
        pc_values_df = pd.DataFrame(unique_coords["hipt_PC"].to_list(), index=unique_coords.index, columns=hipt_PC_cols)

        hipt_match = hipt_match.merge(pd.concat([unique_coords, pc_values_df], axis=1).drop(columns="hipt_PC"), on=["hipt_x", "hipt_y"], how="left")

        hipt_pcs = hipt_match.set_index("spot_ID").loc[subset_tmp.obs.index, [f"PC{j}" for j in range(1, n_hipt_PC + 1)]]

        hipt_embedding_array = hipt_pcs.to_numpy()
        subset_tmp.obsm["hipt_embedding"] = hipt_embedding_array

        # counts as float32
        if scipy.sparse.issparse(subset_tmp.X):
            if subset_tmp.X.dtype != np.float32:
                subset_tmp.X = subset_tmp.X.astype(np.float32)
                print("Converted sparse matrix to float32.")
            else:
                print("Sparse matrix is already float32.")
        else:
            if subset_tmp.X.dtype != np.float32:
                subset_tmp.X = subset_tmp.X.astype(np.float32)
                print("Converted dense matrix to float32.")
            else:
                print("Dense matrix is already float32.")

        print("Added hipt_embedding with shape:", subset_tmp.obsm["hipt_embedding"].shape)

        if use_xy_knn:
            output_with_knn_filename = f"{output_header}{i}_with_hipt_{n_hipt_PC}PCs_spatial_knn.h5ad"
        else:
            output_with_knn_filename = f"{output_header}{i}_with_hipt_{n_hipt_PC}PCs_NO_spatial_knn.h5ad"

        subset_tmp.write_h5ad(os.path.join(batch_outdir, output_with_knn_filename), compression='gzip')
        print('output saved in directory: ', os.path.join(batch_outdir, output_with_knn_filename))

        # morphological KNN on the HIPT-embedding PCs
        n_nodes = subset_tmp.n_obs
        if use_hipt_knn:
            edge_index_pcs = construct_knn_graph_hnsw_adata(adata=subset_tmp, embedding_key="hipt_embedding",
                                                            k=k_query_hipt, space="cosine").numpy().astype(np.int64)
            print("HIPT-based Edge Index shape:", edge_index_pcs.shape)

        if use_union:
            # alternating union of the morphological and spatial KNN: exactly k_total neighbors per spot
            # both functions list each spot's neighbors as one consecutive block, so each graph's
            # neighbor table is edge_index[1] reshaped to (spots, k_query)
            hipt_table = edge_index_pcs[1].reshape(n_nodes, k_query_hipt)
            xy_table = edge_index_xy[1].reshape(n_nodes, k_query_xy)
            combined_edge_index, stats = alternating_union_edge_index(
                hipt_table, xy_table, quota_a=n_HIPT_knn - 1, quota_b=n_XY_knn - 1)
            print(f"Alternating union Edge Index shape: {combined_edge_index.shape} "
                  f"({stats['k']} neighbors per spot, including the spot itself; on average "
                  f"{stats['mean_from_a']:.1f} morphological and {stats['mean_from_b']:.1f} spatial; "
                  f"{stats['mean_duplicates_skipped']:.1f} duplicates skipped per spot)")
            if stats["spots_short"]:
                print(f"WARNING: {stats['spots_short']} spots had too few candidates and were padded "
                      "with self-edges")
            tensor_filename = (f"{output_header}{i}_{xy_coords}_xy_and_hipt_{n_hipt_PC}pc_altunion_KNN_"
                               f"{n_XY_knn}_{n_HIPT_knn}_edge_index.pt")
        elif use_xy_knn:
            # spatial KNN only
            combined_edge_index = edge_index_xy
            print("(x,y)-KNN only Edge Index shape:", combined_edge_index.shape)
            tensor_filename = f"{output_header}{i}_{xy_coords}_xy_KNN_{n_XY_knn}_edge_index.pt"
        else:
            # morphological KNN only (MANNER's default)
            combined_edge_index = edge_index_pcs
            print("HIPT-KNN only Edge Index shape:", combined_edge_index.shape)
            tensor_filename = f"{output_header}{i}_hipt_{n_hipt_PC}pc_KNN_{n_HIPT_knn}_edge_index.pt"

        combined_edge_index_tensor = torch.tensor(combined_edge_index, dtype=torch.long)
        tensor_filepath = os.path.join(batch_outdir, tensor_filename)
        torch.save(combined_edge_index_tensor, tensor_filepath)
        print('pytorch tensor of edge indices saved in directory: ', tensor_filepath)
        print("Final Edge Index shape:", combined_edge_index_tensor.shape)

        # free memory before the next batch
        subset_tmp.obsm.clear()
        subset_tmp.uns.clear()
        subset_tmp.obs.drop(subset_tmp.obs.index, inplace=True)
        del subset_tmp
        gc.collect()
       

def create_saver_input_batches(gcn_preprocess_dir, gcn_filename, batch_size, saver_output_header, saver_outdir):
    """
    SAVER inputs for random batches of spots: for each batch, the count matrix (genes x spots, Parquet)
    and the spots' array coordinates (CSV). SAVER does not use spatial neighbors, so the batches are random
    samples of spots.

    Parameters
    ----------
    gcn_preprocess_dir, gcn_filename : str
        Folder and name of the .h5ad written by create_GCN_random_batch.
    batch_size : int
        Number of batches.
    saver_output_header : str
        Prefix of the output file names (followed by the batch number).
    saver_outdir : str
        Output folder.
    """
    adata = read_h5ad(os.path.join(gcn_preprocess_dir, gcn_filename))
    print(adata)


    # array coordinates back from uns['array_coords']
    adata.obs["array_row"] = adata.uns["array_coords"]["array_row"].astype(np.float32)
    adata.obs["array_col"] = adata.uns["array_coords"]["array_col"].astype(np.float32)

    # remove fields SAVER does not need
    for col in ["hipt_x", "hipt_y"]:
        if col in adata.obs.columns:
            del adata.obs[col]

    if "feature_types" in adata.var.columns:
        del adata.var["feature_types"]
    adata.uns.clear()
    adata.obsm.clear()
    print("Cleaned adata for SAVER batch creation:")
    print(adata)

    # random batches of spots
    n_spots = adata.n_obs
    np.random.seed(42)
    all_indices = np.random.permutation(n_spots)
    split_size = n_spots // batch_size
    batch_indices = []

    for i in range(batch_size):
        start = i * split_size
        end = (i + 1) * split_size if i < batch_size - 1 else n_spots  # last batch gets the remainder
        batch_indices.append(all_indices[start:end])
    for i, idx in enumerate(batch_indices):
        print(f"Batch {i+1}: {len(idx)} spots")

    for i, idx in enumerate(batch_indices):
        adata_batch = adata[idx].copy()

        # count matrix as genes x spots, with a gene_id column
        data_matrix = adata_batch.X.toarray() if issparse(adata_batch.X) else adata_batch.X

        cell_ids = adata_batch.obs.index.values
        gene_ids = adata_batch.var.index.values
        gene_counts_df = pd.DataFrame(data=data_matrix.T, index=gene_ids, columns=cell_ids)

        gene_counts_df['gene_id'] = gene_counts_df.index
        gene_counts_df2 = gene_counts_df.reset_index(drop=True)
        print(gene_counts_df2)

        # spot coordinates
        spot_loc_df = adata_batch.obs[['array_row', 'array_col']].copy()

        spot_loc_df.index = adata_batch.obs.index.values
        print(spot_loc_df)

        os.makedirs(saver_outdir, exist_ok=True)
        saver_count_filename = f"{saver_output_header}{i}_Counts.parquet"
        gene_counts_df2.to_parquet(os.path.join(saver_outdir, saver_count_filename))
        print(f"Count data saved in {os.path.join(saver_outdir, saver_count_filename)}")

        saver_spot_meta_filename = f"{saver_output_header}{i}_Spot_metadata_batch.csv"
        spot_loc_df.to_csv(os.path.join(saver_outdir, saver_spot_meta_filename))
        print(f"Spot metadata saved in {os.path.join(saver_outdir, saver_spot_meta_filename)}")


def create_dca_input(gcn_preprocess_dir, gcn_filename, dca_prep_dir, dca_filename):
    """
    DCA input: a dense-count .h5ad readable by the older AnnData version (0.7.x) used with DCA.

    Parameters
    ----------
    gcn_preprocess_dir, gcn_filename : str
        Folder and name of the .h5ad written by create_GCN_random_batch.
    dca_prep_dir, dca_filename : str
        Output folder and file name.
    """

    os.makedirs(dca_prep_dir, exist_ok=True)

    adata = read_h5ad(os.path.join(gcn_preprocess_dir, gcn_filename))

    cols_to_drop = [col for col in ['hipt_x', 'hipt_y'] if col in adata.obs.columns]

    if cols_to_drop:
        adata.obs.drop(columns=cols_to_drop, inplace=True)
        print(f"Dropped columns: {cols_to_drop}")
    else:
        print("Columns 'hipt_x' and 'hipt_y' not found in obs.")

    # DCA needs raw counts: revert a log1p transformation if present
    if 'log1p' in adata.uns:
        print("Log transformation detected! Reverting to raw counts...")
        adata.X = np.expm1(adata.X)

    # dense float32 counts
    if issparse(adata.X):
        print("adata.X is a sparse matrix. Converting to a dense float32 matrix for DCA...")
        adata.X = adata.X.astype(np.float32)
        adata.X = adata.X.toarray()
    else:
        print("adata.X is already a dense matrix.")

    print("adata.X data type: ", adata.X.dtype)

    # remove fields the older AnnData version cannot read
    adata.uns.clear()
    adata.obsm.clear()
    if "feature_types" in adata.var:
        del adata.var["feature_types"]

    if "genome" in adata.var:
        del adata.var["genome"]

    print("Updated AnnData:")
    print(adata)

    # format version readable by AnnData 0.7.x
    adata.uns["format-version"] = "0.1.0"
    adata.write_h5ad(os.path.join(dca_prep_dir, dca_filename), compression="gzip", as_dense=("X",))
    print("H5AD file written in a format compatible with the AnnData version used by DCA")

    # remove groups the older AnnData version cannot read
    with h5py.File(os.path.join(dca_prep_dir, dca_filename), "r+") as f:
        keys_to_delete = ["layers", "obsm", "obsp", "varm", "varp", "uns"]
        for key in keys_to_delete:
            if key in f:
                del f[key]
                print(f"`{key}` deleted from HDF5 file.")
            else:
                print(f"`{key}` was not present in the HDF5 file.")
