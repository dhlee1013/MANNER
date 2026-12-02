"""
Gene-level dispersion and dropout-rate estimation for MANNER (Detect_Genes).

Detect_Genes requires RAW COUNTS (not log1p-transformed), because the estimation assumes a negative
binomial distribution of the counts.
"""
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from scipy.optimize import fmin_l_bfgs_b as optim
from sklearn.linear_model import LinearRegression


def _col_mean_var(X):
    """Column mean and population variance (ddof=0, same as np.var) without densifying."""
    if issparse(X):
        X = X.tocsr().astype(np.float64)
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    else:
        X = np.asarray(X, dtype=np.float64)
        mean = X.mean(axis=0)
        mean_sq = (X ** 2).mean(axis=0)
    return mean, np.maximum(mean_sq - mean ** 2, 0.0)


def _col_zero_fraction(X):
    """Fraction of zero entries per column (explicitly stored zeros count as zeros)."""
    if issparse(X):
        return 1.0 - np.asarray((X != 0).sum(axis=0)).ravel() / X.shape[0]
    return np.mean(X == 0, axis=0)


def Detect_Genes(adata, nper=1000, quantile=0.95, permutated="gene", threshold_value=0.99):
    """
    Estimate the negative binomial dispersion shared by all genes and each gene's reference dropout rate.

    The dispersion rho (phi in the Methods; Var = mu + mu^2 / rho) is estimated by regressing
    (variance - mean) on mean^2 across genes, excluding genes above the threshold_value quantile of
    (variance - mean) as outliers. Its uncertainty is assessed by bootstrapping genes
    (permutated="gene") or spots (permutated="spot") nper times. The dispersion is then optimized so that
    the predicted dropout rates match the bootstrap medians, and each gene's reference dropout rate
    (used by the decoder's KL term) is computed from it.

    Parameters
    ----------
    adata : AnnData
        Raw counts in adata.X (dense or sparse).
    nper : int
        Number of bootstrap iterations.
    quantile : float
        Upper quantile of the bootstrap dropout rates (the lower quantile is 1 - quantile); genes whose
        observed dropout rate lies outside this interval are flagged in var["is.DEN"].
    permutated : {"gene", "spot"}
        Resampling unit of the bootstrap.
    threshold_value : float
        Quantile of (variance - mean) above which genes are excluded from the regression.

    Returns
    -------
    adata : AnnData
        With var["mu"], var["Dropout"] (observed), var["FittedDropout"] (from the regression),
        var["RefDropout"] (from the optimized dispersion), var["is.DEN"] (0: within the interval,
        1: observed dropout below, 2: above), and uns["optimized_rho"].
    """
    print("fit regression and calculate dropout rate")
    X = adata.X                      # kept sparse if sparse: no dense copy
    nspot, ngene = adata.shape
    mus, vars = _col_mean_var(X)

    # Regression of (variance - mean) on mean^2; genes above the threshold_value quantile of
    # (variance - mean) are excluded from the dispersion estimate only (dropout rates are still
    # computed for all genes)
    ys = vars - mus
    threshold = np.percentile(ys, threshold_value * 100)
    mask = ys < threshold
    XX = (mus ** 2)[mask].reshape(-1, 1)
    y = ys[mask].reshape(-1, 1)
    n_gene_masked = XX.shape[0]

    # rho == phi in Methods: NB dispersion, Var = mu + mu^2/phi
    lm_model = LinearRegression(fit_intercept=False).fit(X=XX, y=y)
    rho = 1 / lm_model.coef_
    print(f"Observed Dropout Parameter (rho)= {rho}")
    observedDropouts = _col_zero_fraction(X)
    predDropouts = ((rho / (mus + rho)) ** rho).reshape(-1)

    print(f"NaNs in predDropouts: {np.isnan(predDropouts).sum()}")
    print(f"Positive infs in predDropouts: {np.isposinf(predDropouts).sum()}")
    print(f"Negative infs in predDropouts: {np.isneginf(predDropouts).sum()}")
    if np.any(predDropouts < 0):
        print("predDropouts contains negative values!")
    else:
        print("predDropouts has no negative values.")

    print("Start the bootstrap")
    preds = []
    i = 0          # valid bootstrap iterations
    attempts = 0   # all attempts, including invalid ones

    while i < nper:
        attempts += 1
        try:
            if permutated == "gene":
                # resample genes among those kept for the regression
                ids = np.random.choice(n_gene_masked, n_gene_masked)
                Xnew = XX[ids]
                ynew = y[ids]
            else:
                # resample spots and recompute the gene statistics, with the same outlier exclusion
                ids = np.random.choice(nspot, nspot)
                Xmat = X[ids, :]
                New_mus, New_vars = _col_mean_var(Xmat)
                New_ys = New_vars - New_mus
                Xnew = (New_mus ** 2).reshape(len(mus), 1)
                ynew = New_ys.reshape(len(mus), 1)
                threshold = np.percentile(ynew, threshold_value * 100)
                mask = ynew.flatten() < threshold
                Xnew = Xnew[mask]
                ynew = ynew[mask]

            lm_model_new = LinearRegression(fit_intercept=False).fit(X=Xnew, y=ynew)
            rho_new = 1 / lm_model_new.coef_
            if not np.isfinite(rho_new).all() or np.any(rho_new <= 0):
                print(f"Invalid rho in attempt {attempts}. Skipping...")
                continue

            with np.errstate(divide='ignore', invalid='ignore'):
                predDropoutsNew = (rho_new / (mus + rho_new)) ** rho_new
            if not np.isfinite(predDropoutsNew).all():
                print(f"NaNs or infs in predDropoutsNew in attempt {attempts}. Skipping...")
                continue

            preds.append(predDropoutsNew.reshape(-1))
            i += 1
        except Exception as e:
            print(f"Exception in bootstrap attempt {attempts}: {e}")
            continue

    print(f"Completed {nper} valid bootstraps in {attempts} attempts.")

    preds = pd.DataFrame(np.array(preds), columns=adata.var_names)
    quantile1 = 1 - quantile
    quantile2 = quantile
    df_quantile = preds.quantile([quantile1, 0.5, quantile2])
    lower_bound = df_quantile.iloc[0, :]
    middle_bound = df_quantile.iloc[1, :]
    upper_bound = df_quantile.iloc[2, :]
    adata.var["mu"] = mus
    adata.var["{:.2f}".format(quantile1)] = lower_bound
    adata.var["{:.2f}".format(0.5)] = middle_bound
    adata.var["{:.2f}".format(quantile2)] = upper_bound
    adata.var['Dropout'] = observedDropouts
    adata.var['FittedDropout'] = predDropouts

    def opt_f(params, *args):
        """Squared difference between the bootstrap median and the predicted dropout rates."""
        rho_opt = np.clip(params[0], 1e-6, 1e3)
        middle_bound = np.array(args[0])
        mus = np.array(args[1])
        epsilon = 1e-6
        try:
            predicted = (rho_opt / (mus + rho_opt + epsilon)) ** rho_opt
            if not np.all(np.isfinite(predicted)):
                return np.inf
            cost_res = np.sum((middle_bound - predicted) ** 2)
        except Exception as e:
            print(f"Exception in opt_f: {e}")
            cost_res = np.inf
        return cost_res

    rho_opt_res = optim(opt_f, x0=rho, args=(middle_bound, mus), bounds=[(1e-6, 1e3)], approx_grad=1)
    rho_opt = float(np.ravel(rho_opt_res[0])[0])

    # Reference dropout rate for the KL term of the decoder, from the optimized dispersion
    adata.var["RefDropout"] = (rho_opt / (mus + rho_opt)) ** rho_opt
    ix_impute = np.where(observedDropouts > upper_bound)[0]
    ix_downgrade = np.where(observedDropouts < lower_bound)[0]
    print(f"{len(ix_impute) + len(ix_downgrade)} genes need to be de-noised.")
    print(f"Among them, {len(ix_impute)} will be **imputed** (observed dropout > expected)")
    print(f"And {len(ix_downgrade)} will be **downgraded** (observed dropout < expected)")

    den_indicator = np.zeros(ngene)
    den_indicator[ix_impute] = 2
    den_indicator[ix_downgrade] = 1
    adata.var["is.DEN"] = den_indicator
    adata.uns["optimized_rho"] = rho_opt

    del adata.var["{:.2f}".format(quantile1)]
    del adata.var["{:.2f}".format(0.5)]
    del adata.var["{:.2f}".format(quantile2)]

    return adata
