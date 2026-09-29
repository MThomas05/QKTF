from ERA5_preprocessing import file_path, load_ERA5
from qktf import qktf
from QKTFlocal import QKTFlocal
from QKTFglobal import QKTFglobal
from glskf import GLSKF
import numpy as np
import cupy as cp
import time
import os

# ----- Reproducibility -----
seed = 5678

def reset_seed(seed):
    """Function that sets the seed.
    
    Inputs:
        seed (int): Seed for reproducibility.
    """
    cp.random.seed(seed)
    np.random.seed(seed)

reset_seed(seed)

os.makedirs("results", exist_ok=True)

precip = load_ERA5(file_path)
I = np.asarray(precip.values)
mask_original = ~np.isnan(I)  

assert I.shape == (37, 31, 365)

# ----- Mask Construction -----
def mask_construct(I, mask_original, seed, missing):
    """function that constructs the artificial masks.
    
    Inputs:
        I (ndarray): Input tensor.
        mask_original (ndarray): Original mask on the data.
        seed (int): Seed for reproducibility.
        missing (float): Missingness fraction.
    Outputs:
        I_true (ndarray): The true input tensor.
        I_train (ndarray): The train tensor.
        I_test (ndarray): The test tensor.
        mask_train (ndarray): Mask for training.
        mask_test (ndarray): Mask for testing."""
    rng = np.random.RandomState(seed)

    observed_entries = np.where(mask_original.ravel())[0]
    observed_entries = rng.permutation(observed_entries)

    n_observed = len(observed_entries)
    n_missing = int(round(missing*n_observed))

    train_entries = observed_entries[n_missing:]
    test_entries = observed_entries[:n_missing]

    mask_train = np.zeros(I.size, dtype=bool)
    mask_test = np.zeros(I.size, dtype=bool)
    mask_train[train_entries] = True
    mask_test[test_entries] = True
    mask_train = mask_train.reshape(I.shape)
    mask_test = mask_test.reshape(I.shape)

    assert not np.any(mask_train & mask_test)
    assert int(mask_train.sum() + mask_test.sum()) == int(mask_original.sum())

    I_true = np.where(mask_original, I, 0.0)
    I_train = I_true.copy()
    I_train[~mask_train] = 0.0
    I_test = I_true.copy()
    I_test[~mask_test] = 0.0

    assert np.all(I_train[mask_test] == 0)
    assert np.all(I_test[mask_train] == 0)

    return I_true, I_train, I_test, mask_train, mask_test

def evalute_method(method, X, I,
                   mask_train, mask_test, missing,
                   runtime, tau,
                   M=None, Rtensor=None):
    """Evaluate reconstruction on artifically hidden observations only.
        
    Inputs:
        method (string): Method that is run.
        X (ndarray): Output tensor from the method.
        Rtensor (ndarray): Output local tensor.
        M (ndarray): Output global tensor.
        I (ndarray): Input tensor.
        mask_train (ndarray): Mask for training.
        mask_test (ndarray): Mask for testing.
        missing (float): Missingness fraction for mask.
        runtime (float): Total runtime for each method.
        tau (ndararay): Quantile parameter."""
    mae = float(cp.mean(cp.abs(I[mask_test] - X[mask_test])))
    medae = float(cp.median(cp.abs(I[mask_test] - X[mask_test])))
    rmse = float(cp.sqrt(cp.mean((I[mask_test] - X[mask_test])**2)))
    rr = float(1 - (cp.linalg.norm(I[mask_test] - X[mask_test]) / 
                    cp.linalg.norm(I[mask_test])))
    pinball = float(cp.mean(cp.where(I[mask_test] - X[mask_test] >= 0,
                                     tau*(I[mask_test] - X[mask_test]),
                                     (1 - tau)*-(I[mask_test] - X[mask_test]))))

    metrics = {
        "method": method, "missing": missing,
        "n_train": int(mask_train.sum().item()),
        "n_test": int(mask_test.sum().item()),
        "test_pinball": pinball, "test_mae": mae,
        "test_medae": medae, "test_rmse": rmse,
        "test_rr": rr, "runtime": runtime,
        "x_norm": float(cp.linalg.norm(X)),
        "rtensor_norm": float(cp.linalg.norm(Rtensor)) if Rtensor is not None else 0.0,
        "M_norm": float(cp.linalg.norm(M)) if M is not None else 0.0
    }

    return metrics

psi, sigma, qktf_gamma, lambda_, tau = 1e-5, 1e-4, 1, 1e-2, 0.7
rho, glskf_gamma = 0.25, 0.25

qktf_params = {
    "lengthscaleU": [3000, 2000], "lengthscaleR": [500, 600],
    "varianceU": [1, 1], "varianceR": [1, 1],
    "d_MaternU": 3, "d_MaternR": 3,
    "tapering_range": 3000, "R": 20,
    "psi": psi, "sigma": sigma, "gamma": qktf_gamma,
    "lamda_": lambda_, "tau": tau,
    "inner_maxiter": 500, "max_iter": 100, "K0": 40,
    "seed": seed, "epsilon": 1e-4
}
qktflocal_params = {
    "lengthscaleR": [500, 600], "varianceR": 1, 
    "d_MaternR": 3, "tapering_range": 3000, "R": 20,
    "gamma": qktf_gamma, "lambda_": lambda_, "tau": tau,
    "inner_maxiter": 500, "max_iter": 100, "epsilon": 1e-4
}
qktfglobal_params = {
    "lengthscaleU": [3000, 2000], "varianceU": 1,
    "d_MaternU": 3, "R": 20, "psi": psi, "sigma": sigma,
    "inner_maxiter": 500, "max_iter": 100,
    "seed": seed, "epsilon": 1e-4
}
glskf_params = {
    "lengthscaleU": [3000, 2000], "lengthscaleR": [500, 600],
    "varianceU": 1, "varianceR": 1,
    "d_MaternU": 3, "d_MaternR": 3,
    "tapering_range": 3000, "R": 20,
    "rho": rho, "gamma": glskf_gamma,
    "maxiter": 100, "K0": 40,
    "seed": seed, "epsilon": 1e-4
}





