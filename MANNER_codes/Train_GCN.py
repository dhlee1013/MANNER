"""
Graph convolutional network (GCN) for MANNER's spot embeddings.

Inputs:
  - node features: principal components of the (log1p-transformed) gene expression of each spot
  - edge_index: a (2, n_edges) tensor of the neighborhood graph (by default, k nearest neighbors
    in the space of the histology-image embeddings)

The GCN (two graph-convolution layers) maps the gene-expression PCs of each spot to a
low-dimensional embedding; a two-layer MLP decoder reconstructs the PCs from the embedding, and the
model is trained with the mean squared reconstruction error.
"""
import numpy as np
import scanpy as sc
from anndata import read_h5ad
from scipy.sparse import issparse
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data


def create_gcn_input(gcn_preprocess_dir, gcn_filename, edge_index_filename, n_gene_PC=300, HVG=None,
                     apply_log1p=False):
    """
    Create a PyTorch Geometric `Data` object for GCN input from a preprocessed AnnData file.

    Parameters
    ----------
    gcn_preprocess_dir : str
        Directory containing the input files.
    gcn_filename : str
        Filename of the AnnData object (.h5ad) with raw counts.
    edge_index_filename : str
        Filename of the edge index (.pt).
    n_gene_PC : int or None
        Number of gene-expression PCs used as node features; None uses the expression matrix as is.
    HVG : int or None
        If given, select this many highly variable genes before PCA.
    apply_log1p : bool
        Whether to apply a log1p transformation before PCA.

    Returns
    -------
    data : torch_geometric.data.Data
        Node features (data.x) and edges (data.edge_index).
    """
    adata = read_h5ad(gcn_preprocess_dir + gcn_filename)
    print(f"Loaded AnnData: {adata}")

    if apply_log1p:
        print("Applying log1p transformation...")
        sc.pp.log1p(adata)
    else:
        print("Skipping log1p transformation.")

    if HVG is not None:
        print(f"Selecting top {HVG} highly variable genes before PCA...")
        sc.pp.highly_variable_genes(adata, n_top_genes=HVG, subset=True)

    if n_gene_PC is not None:
        print(f"Running PCA to extract {n_gene_PC} PCs...")
        sc.tl.pca(adata, n_comps=n_gene_PC, zero_center=False)
        X_np = adata.obsm["X_pca"][:, :n_gene_PC]
        explained_var = np.sum(adata.uns["pca"]["variance_ratio"]) * 100
        print(f"Variance explained by {n_gene_PC} PCs: {explained_var:.2f}%")
    else:
        print("No PCA: using the gene expression matrix as is.")
        X_np = adata.X

    if issparse(X_np):
        X_np = X_np.toarray()

    X = torch.tensor(X_np, dtype=torch.float32)
    print("GCN input X shape:", X.shape)

    edge_index = torch.load(gcn_preprocess_dir + edge_index_filename)
    print("Edge index shape:", edge_index.shape)

    data = Data(x=X, edge_index=edge_index)
    print(data)
    print(f"Nodes: {data.num_nodes} | edges: {data.num_edges} | node features: {data.num_node_features} | "
          f"isolated nodes: {data.has_isolated_nodes()} | self-loops: {data.has_self_loops()} | "
          f"directed: {data.is_directed()}")
    return data


class GCNWithDecoder2(torch.nn.Module):
    """Two-layer GCN encoder (input_dim -> hidden_dim -> output_dim) with a two-layer MLP decoder
    (output_dim -> hidden_dim -> input_dim)."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(output_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, data):
        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_weight
        edge_index = edge_index.to(torch.long)

        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)

        reconstructed = self.decoder(x)
        return x, reconstructed

    def fit(self, batches, lr=0.001, max_epochs=5000, update_interval=10,
            weight_decay=5e-4, tol=1e-6, early_stopping=True, device='cuda'):
        """
        Train the GCN with the mean squared reconstruction error.

        Parameters
        ----------
        batches : list of torch_geometric.data.Data
            Graphs with node features (data.x) and edges (data.edge_index).
        lr : float
            Learning rate of the Adam optimizer.
        max_epochs : int
            Maximum number of training epochs.
        update_interval : int
            Print the loss every update_interval epochs.
        weight_decay : float
            L2 regularization of the Adam optimizer.
        tol : float
            Early stopping: training stops once the change in total loss between successive epochs
            has been smaller than tol in 10 epochs.
        early_stopping : bool
            Enable early stopping.
        device : str or torch.device
            'cuda' or 'cpu'.

        Returns
        -------
        loss_history : list of float
            Total loss per epoch.
        """
        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        loss_history = []
        previous_loss = None
        small_change_count = 0
        patience = 10

        for epoch in tqdm(range(max_epochs), desc="Training Epochs"):
            total_loss = 0
            batch_iterator = tqdm(batches, desc=f"Epoch {epoch}", leave=False)

            for batch_data in batch_iterator:
                batch_data = batch_data.to(device)
                embeddings, reconstructed = self(batch_data)
                loss = F.mse_loss(reconstructed, batch_data.x)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            batch_iterator.set_postfix(loss=loss.item())
            loss_history.append(total_loss)

            if early_stopping and previous_loss is not None:
                if abs(previous_loss - total_loss) < tol:
                    small_change_count += 1
                if small_change_count >= patience:
                    print(f"Early stopping at epoch {epoch}: loss change < tol in {patience} epochs.")
                    break

            previous_loss = total_loss

            if epoch % update_interval == 0:
                print(f"Epoch {epoch}: Total Loss = {total_loss:.4f}")

        print("Training completed.")
        return loss_history

    def predict(self, data=None, X=None, edge_index=None, edge_weight=None, device='cuda'):
        """
        Compute spot embeddings from a PyG Data object or from raw arrays.

        Parameters
        ----------
        data : torch_geometric.data.Data, optional
            Graph with `x`, `edge_index` and optionally `edge_weight`.
        X : np.ndarray or torch.Tensor, optional
            Node features (used if `data` is None).
        edge_index : np.ndarray or torch.Tensor, optional
            Edge indices (used if `data` is None).
        edge_weight : np.ndarray or torch.Tensor, optional
            Edge weights (used if `data` is None).
        device : str or torch.device
            'cuda' or 'cpu'.

        Returns
        -------
        embeddings : torch.Tensor
            Spot embeddings, on the CPU.
        """
        self.eval()

        if data is not None:
            data = data.to(device)
        else:
            if X is None or edge_index is None:
                raise ValueError("Either `data` or both `X` and `edge_index` must be provided.")
            X = X.to(device) if torch.is_tensor(X) else torch.FloatTensor(X).to(device)
            edge_index = (edge_index.to(device) if torch.is_tensor(edge_index)
                          else torch.LongTensor(edge_index).to(device))
            if edge_weight is not None:
                edge_weight = (edge_weight.to(device) if torch.is_tensor(edge_weight)
                               else torch.FloatTensor(edge_weight).to(device))
            data = Data(x=X, edge_index=edge_index, edge_weight=edge_weight)

        with torch.no_grad():
            embeddings, _ = self(data)

        return embeddings.cpu()
