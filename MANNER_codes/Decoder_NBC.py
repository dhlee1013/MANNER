"""
MANNER's negative binomial (Gamma-Poisson) decoder.

NBR_plnet maps each spot's GCN embedding to the shape (alpha) and rate (beta) of a Gamma prior on every
gene's expression rate; with Poisson counts, the marginal distribution of the counts is negative binomial.
The model is trained with the negative log-likelihood of the counts plus a Kullback-Leibler (KL) term that
keeps each gene's implied dropout rate close to its reference dropout rate (from Detect_Genes).
"""
import torch
from pyro.distributions import GammaPoisson
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping


def gammapoisson_nll(concentration, rate, y):
    """Mean negative log-likelihood of the counts y under a Gamma-Poisson (negative binomial) distribution."""
    dist = GammaPoisson(concentration=concentration, rate=rate)
    loss = (-1) * dist.log_prob(y)
    return loss.mean()


def dropout_kl(concentration, rate, ref_dropout, eps=1e-6):
    """
    Bernoulli KL divergence KL(ref || model) of the gene-level dropout rate, averaged over genes.

      model dropout  q_g = (1/B) * sum_s P(Y_gs = 0 | alpha_gs, beta_gs)
                         = (1/B) * sum_s (beta_gs / (1 + beta_gs)) ** alpha_gs
      reference      p_g = (phi / (mu_g + phi)) ** phi   (optimized phi from Detect_Genes)
      KL_g = p_g log(p_g / q_g) + (1 - p_g) log((1 - p_g) / (1 - q_g))

    Computed in log space: log P(Y=0) = -alpha * log(1 + 1/beta).
    """
    log_p0 = -concentration * torch.log1p(1.0 / rate)
    q = torch.exp(log_p0).mean(dim=0).clamp(eps, 1.0 - eps)
    one_minus_q = (-torch.expm1(log_p0)).mean(dim=0).clamp(eps, 1.0 - eps)   # 1 - q, without cancellation
    p = ref_dropout.clamp(eps, 1.0 - eps)
    kl = p * (torch.log(p) - torch.log(q)) + (1.0 - p) * (torch.log1p(-p) - torch.log(one_minus_q))
    return kl.mean()


class NBR_plnet(pl.LightningModule):
    def __init__(self, n_embed, n_hidden1, n_hidden2, n_output, ref_dropout, lam=1.0,
                 learning_rate=1e-5):
        """
        n_embed     : width of the input (GCN embedding)
        n_hidden1   : size of the first hidden layer
        n_hidden2   : size of the second hidden layer
        n_output    : number of genes
        ref_dropout : per-gene reference dropout rate (length n_output), from Detect_Genes
        lam         : weight of the dropout KL term relative to the mean negative log-likelihood
        learning_rate : learning rate of the Adam optimizer
        """
        super(NBR_plnet, self).__init__()
        self.learning_rate = learning_rate
        self.lam = lam
        self.hidden1 = torch.nn.Linear(n_embed, n_hidden1)
        self.hidden2 = torch.nn.Linear(n_hidden1, n_hidden2)
        self.predict_con = torch.nn.Linear(n_hidden2, n_output)   # shape (alpha)
        self.predict_rate = torch.nn.Linear(n_hidden2, n_output)  # rate (beta)
        # buffer: moves with the model between devices, not trained
        self.register_buffer("ref_dropout", torch.as_tensor(ref_dropout, dtype=torch.float32))
        self.eps = 1e-6

    def forward(self, x1):
        x1 = x1.to(self.device)

        x = F.relu(self.hidden1(x1))
        x = F.relu(self.hidden2(x))

        con_raw = self.predict_con(x)
        rate_raw = self.predict_rate(x)

        # softplus keeps the shape and rate positive
        cal_con = F.softplus(con_raw) + self.eps
        cal_rate = F.softplus(rate_raw) + self.eps

        # bounded for numerical stability
        cal_con = torch.clamp(cal_con, min=self.eps, max=1e6)
        cal_rate = torch.clamp(cal_rate, min=self.eps, max=1e6)

        return cal_con, cal_rate

    def _shared_step(self, batch, batch_idx, stage):
        x1, y = batch
        x1 = x1.to(self.device)
        cal_con, cal_rate = self.forward(x1)
        y = y.to(self.device, dtype=cal_con.dtype)

        loss1 = gammapoisson_nll(concentration=cal_con, rate=cal_rate, y=y)   # mean over spots x genes
        loss2 = dropout_kl(cal_con, cal_rate, self.ref_dropout, eps=self.eps) # mean over genes
        loss = loss1 + self.lam * loss2

        if not torch.isfinite(loss):
            print(f"\nNon-finite {stage} loss in batch {batch_idx}: "
                  f"nll={loss1.item()}, kl={loss2.item()}")
            return None

        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=False)
        self.log(f"{stage}_nll", loss1, on_step=False, on_epoch=True, prog_bar=False)
        self.log(f"{stage}_kl", loss2, on_step=False, on_epoch=True, prog_bar=False)

        if batch_idx == 0 and self.current_epoch == 0:
            print(f"Initial {stage} loss (first batch, epoch 0): {loss.item():.4f} "
                  f"(nll={loss1.item():.4f}, kl={loss2.item():.6f}, lam={self.lam})")
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "val")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer


class TrDataset(torch.utils.data.Dataset):
    """Pairs of (embedding, counts) per spot, for the dense decoders."""
    def __init__(self, X1, Y):
        self.x1 = X1
        self.y = Y

    def __getitem__(self, index):
        return self.x1[index], self.y[index]

    def __len__(self):
        return len(self.x1)
