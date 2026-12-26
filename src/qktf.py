"""Quantile Kernelised Tensor Factorisation (QKTF).

Tensor completion using a low-rank global component and a locally
correlated reisudal, fitted under the quantile (pinball) loss by ADMM.
"""
from dataclasses import dataclass, field

import cupy as cp
import numpy as np
from cupyx.scipy.linalg import khatri_rao
from cupyx.scipy.sparse import linalg, eye, csr_matrix
from tqdm import tqdm

@dataclass(frozen=True)
class QKTFConfig:
    """Settings for QKTF run.
    
    Attributes:
        lengthscale_u: Lengthscales of the global kernels.
        lengthscale_r: Lengthscales of the local kernels.
        variance_u: Variances of the global kernels.
        variance_r: Variances of the local kernels.
        tapering_range: Distance beyond which local covariance is zero.
        matern_u: Matern degree of the global kernels.
        matern_r: Matern degree of the local kernels.
        rank: CP rank of the global component.
        psi: Global regularisation parameter.
        sigma: ADMM penalty parameter of the global update.
        gamma: Local regularisation parameter.
        lambda_: ADMM penalty parameter of the local update.
        tau: Quantile level, between 0 and 1.
        max_iter: Maximum number of outer iterations.
        k0: Outer iterations before the local component is introduced.
        epsilon: Tolerance on the relative change between iterations.
        inner_maxiter: Maximum number of ADMM sweeps per update.
        cg_maxiter: Maximum number of CG steps per solve.
        seed: Seed for reproducibility.
        rel_tol: Relative ADMM tolerance.
        abs_tol: Absolute ADMM tolerance.
        cg_tol: Absolute CG tolerance.
    """

    lengthscale_u: tuple
    lengthscale_r: tuple
    variance_u: tuple
    variance_r: tuple
    tapering_range: float
    matern_u: int
    matern_r: int
    rank: int
    psi: float
    sigma: float
    gamma: float
    lambda_: float
    tau: float
    max_iter: int
    k0: int
    epsilon: float
    inner_maxiter: int
    cg_maxiter: int
    seed: int
    rel_tol: float = 1e-4
    abs_tol: float = 1e-4
    cg_tol: float = 1e-4

    def __post_init__(self):
        if not 0 < self.tau < 1:
            raise ValueError("tau must be between 0 and 1")
        if self.rank < 1:
            raise ValueError("rank must be at least 1")
        for name in ("psi", "sigma", "gamma", "lambda_"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("max_iter", "inner_maxiter", "cg_maxiter"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        for name in ("matern_u", "matern_r"):
            if getattr(self, name) not in (1, 3, 5, 7):
                raise ValueError(f"{name} must be either 1, 3, 5, or 7")
        if not 0 <= self.k0 < self.max_iter:
            raise ValueError("k0 must be between 0 and max_iter - 1")

@dataclass
class ADMMStats:
    """Convergence record for ADMM update.
    
    Attributes:
        name: Label used in the summary, e.g. "global ADMM".
        cap: Maximum number of sweeps allowed per call.
        sweeps: Number of sweeps used in each call.
        hit_cap: Number of calls that did not converge within the cap.
        cg_failures: Total numer of CG solves that did not converge.
    """

    name: str
    cap: int
    sweeps: list = field(default_factory=list)
    hit_cap: int = 0
    cg_failures: int = 0

    def record(self, sweeps: int, converged: bool,
               cg_failures: int) -> None:
        """Add the outcome of one ADMM call.

        Args:
            sweeps: Number of sweeps the call used.
            converged: Whether the call met its tolerance.
            cg_failures: Number of CG solves in the call that
                         did not converge.
        """
        self.sweeps.append(sweeps)
        if not converged:
            self.hit_cap += 1
        self.cg_failures += cg_failures

    def summary(self) -> str:
        """Summarise all recorded calls.
        
        Returns:
            One line of text with the number of calls,
            cap hits, and CG failures.
        """
        if not self.sweeps:
            return f"{self.name}: not run"
        n = len(self.sweeps)
        return (f"{self.name}: {n} calls, "
                f"mean sweeps {np.mean(self.sweeps):.1f} (cap {self.cap}), "
                f"hit cap {self.hit_cap} / {n}, "
                f"CG failures {self.cg_failures}")

def pairwise_distance(x: cp.ndarray) -> cp.ndarray:
    """Return the matrix of pairwise distances.

    Args:
        x: Coorrdinates, shape (n, ), or a precomputed distance matrix,
           shape (n, n), which is returned unchanged.
    
    Returns:
        Distance matrix, shape (n, n).
    """
    if x.ndim == 2:
        return x
    return cp.abs(x[:, None] - x[None, :])

def cov_matern(dist: int, lengthscale: float,
               variance: float, degree: int) -> cp.ndarray:
    """Compute a Matern covariance matrix.
    
    Args:
        dist: Distance matrix, shape (n, n).
        lengthscale: Kernel lengthscale.
        variance: Kernel variance.
        degree: Matern degree.
    
    Returns:
        Covariance matrix, shape (n, n).
        """
    t = np.sqrt(degree)*dist/lengthscale

    if degree == 1:
        poly = 1
    elif degree == 3:
        poly = 1 + t
    elif degree == 5:
        poly = 1 + t*(1 + t/3)
    elif degree == 7:
        poly = 1 + t*(1 + t*(6 + t)/15)
    else:
        raise ValueError(f"degree must be 1, 3, 5, or 7, got {degree}")

    return variance*poly*cp.expt(-t)
                                                                               
def bohman(dist: cp.ndarray, tapering_range: float) -> cp.ndarray:
    """Compute a Bohman taper matrix.

    Args:
        dist: Distance matrix, shape (n, n).
        tapering_range: Distance at which the taper reaches zero.

    Returns:
        Bohman taper matrix.
    """
    r = cp.minimum(dist/tapering_range, 1)
    k = (1 - r)*cp.cos(cp.pi*r) + cp.sin(cp.pi*r)/cp.pi
    k[k < 1e-16] = 0
    k[cp.isnan(k)] = 0

    return k

def unfold(tensor: cp.ndarray, mode: int) -> cp.ndarray:
    """Perform mode-d unfolding of a tensor.

    Args:
        tensor: Tensor to be unfolded.
        mode: Mode along which to unfold the tensor.

    Returns:
        Unfolded tensor, shape (I_d, N/I_d).
    """
    return cp.reshape(cp.moveaxis(tensor, mode, 0),
                      (tensor.shape[mode], -1), 
                      order='F')

def fold(mat: cp.ndarray, dims: np.ndarray,
         mode: int) -> cp.ndarray:
    """Perform mode-d folding of a matrix.

    Args:
        mat: Matrix to be folded.
        dims: Dimensions of the original tensor.
        mode: Mode along which to fold the matrix.

    Returns:
        Folded tensor.
    """
    index = [mode] + [i for i in range(dims.shape[0]) if i != mode]
    return cp.moveaxis(cp.reshape(mat, list(dims[index]), order='F'),
                       0, 
                       mode)

def build_khatri_rao(factors: list[cp.ndarray],
                     modes: list[int]) -> cp.ndarray:
    """Build the Khatri-Rao product of selected factor matrices.

    Args:
        factors: Factor matrices, one per mode, shape (I_d, rank).
        modes: Modes to include, in increasing order. The product
               is taken from the highest mode to lowest.

    Returns:
        Khatri-Rao product, with one column per rank component.
    """
    result = factors[modes[-1]]
    for mode in reversed(modes[:-1]):
        result = khatri_rao(result, factors[mode])
    return result

def reconstruct_tensor(factors: list[cp.ndarray],
                       shape: np.ndarray) -> cp.ndarray:
    """Reconstruct the global component from its factor matrices.
    
    Args:
        factors: Factor matrices, one per mode, shape (I_d, rank).
        shape: Size of each mode.
        
    Returns:
        Global component, with the given shape.
    """
    kr_u = build_khatri_rao(factors, list(range(1, len(shape))))
    return (factors[0] @ kr_u.T).reshape(shape, order='F')

def prox_map(v: cp.ndarray, alpha: float,
             tau: float) -> cp.ndarray:
    """"Apply the proximal operator of the pinball loss.
    
    Args:
        v: Input array.
        alpha: Proximal parameter.
        tau: Quantile level.
        
    Returns:
        Array of minimisers, with the same shape as v.
    """
    return v - cp.clip(v, (tau - 1)/alpha, tau/alpha)

def global_operator(vec: cp.ndarray, gram: cp.ndarray, 
                    q_u: cp.ndarray, psi: float,
                    sigma: float, rank: int,
                    mode_size: int) -> cp.ndarray:
    """Multiply a vector by the matrix of the global u-update.

    Args:
        vec: Vector to be multiplied, shape (rank*I_d, ).
        gram: One (rank, rank) matrix per mode index, shape (rank*I_d, rank*I_d).
        q_u: Inverse covariance for the current mode, shape (I_d, I_d).
        psi: Global regularisation parameter.
        sigma: ADMM penalty parameter.
        rank: CP rank.
        mode_size: Size of the current mode.

    Returns:
        The operator applied to vec
    """
    x = vec.reshape(rank, mode_size, order='F') 
    a_p1 = sigma*(gram @ x.T[:, :, None])[:, :, 0].T 
    a_p2 = (psi / (rank*mode_size))*(x @ q_u) 

    return (a_p1 + a_p2).ravel(order='F')

class GlobalBlock:
    """ADMM update for one factor matrix, updating u, z,
       and theta, in place.
    """

    def __init__(self, mask_t: cp.ndarray, q_u: cp.ndarray, 
                 u0: cp.ndarray, num_obs: int, 
                 config: QKTFConfig) -> None:
        """"Initialises the variables for global ADMM update.
        
        Args:
            mask_t: Transposed mask unfolding, shape (N/I_d, I_d).
            q_u: Inverse covariance, shape (I_d, I_d).
            u0: Starting factor matrix, shape (I_d, rank).
            num_obs: Number of observed entries.
            config: Settings for the run.
        """
        self.mask_t = mask_t
        self.q_u = q_u
        self.num_obs = num_obs
        self.config = config
        self.mode_size = mask_t.shape[1]
        self.u = u0.T.ravel(order='F')
        self.z = cp.zeros(mask_t.shape)
        self.theta = cp.zeros(mask_t.shape)

    @property
    def factor(self):
        """Factor matrix U_d, shape (mode_size, rank)."""
        return self.u.reshape(self.config.rank, self.mode_size, order='F').T

    def update(self, kr_u: cp.ndarray, 
               target: cp.ndarray) -> tuple[int, bool, int]:
        """Runs ADMM. Returns (sweeps, converged, cg_failures).
        
        Args:
            kr_u: Khatri-Rao product of the other factor matrices,
                  shape (N/I_d, rank).
            target: Transposed mode-d unfolding of the masked data with
                    the local component removed, shape (N/I_d, I_d).
            
        Returns:
            sweeps: Number of ADMM sweeps performed.
            converged: Whether both residuals met their tolerances.
            cg_failures: Number of CG solves that did not converge.
        """
        cfg = self.config
        rank, sigma = cfg.rank, cfg.sigma
        kr_u_t = kr_u.T
        target_norm = cp.linalg.norm(target)

        pairs = (kr_u[:, :, None]*kr_u[:, None, :]).reshape(-1, rank*rank)
        gram = (self.mask_t.T.astype(target.dtype) @ pairs).reshape(self.mode_size, rank, rank)

        def matvec(vec):
            return global_operator(vec, gram, self.q_u, 
                                   cfg.psi, sigma, rank, 
                                   self.mode_size)

        size = rank*self.mode_size
        operator = linalg.LinearOperator((size, size), matvec=matvec,
                                         dtype=target.dtype)

        cg_failures = 0

        for sweep in range(1, cfg.inner_maxiter + 1):
            z_prev = self.z

            # u-update
            bmat = self.mask_t*(sigma*(target - self.z) + self.theta)
            b = (kr_u_t @ bmat).ravel(order='F')
            self.u, info = linalg.cg(operator, b, x0=self.u,
                                     atol=cfg.cg_tol, maxiter=cfg.cg_maxiter)
            if info != 0:
                cg_failures += 1
            fitted = self.mask_t*(kr_u @ self.factor.T)

            # z-update
            self.z = prox_map(target - fitted + self.theta/sigma,
                              self.num_obs*sigma, cfg.tau)

            # theta-update
            res_pri = fitted + self.z - target
            self.theta = self.theta - sigma*res_pri

            # convergence
            res_dual = sigma*(kr_u_t @ (self.mask_t*(self.z - z_prev)))
            eps_pri = (np.sqrt(self.num_obs)*cfg.abs_tol
                       + cfg.rel_tol*max(cp.linalg.norm(fitted),
                                          cp.linalg.norm(self.z),
                                          target_norm))
            eps_dual = (np.sqrt(size)*cfg.abs_tol
                        + cfg.rel_tol*cp.linalg.norm(kr_u_t @ self.theta))

            if (cp.linalg.norm(res_pri) <= eps_pri
                and cp.linalg.norm(res_dual) <= eps_dual):
                return sweep, True, cg_failures

        return cfg.inner_maxiter, False, cg_failures

def kronecker_mvm(covariances: list[csr_matrix], vec: cp.ndarray,
                  shape: np.ndarray) -> cp.ndarray:
    """Multiply a vector by a Kronecker product of covariances.
    
    Args:
        covariances: Covariance matrix for each mode, shape (I_d, I_d).
        vec: Column-major vectorised tensor, shape (N, ).
        shape: Size of each mode.
        
    Returns:
        The product, shape (N, ).
    """
    x = vec.reshape(shape, order='F')
    for d, covariance in enumerate(covariances):
        x = fold(covariance @ unfold(x, d), shape, d)
    return x.ravel(order='F')

def local_operator(vec: cp.ndarray, pos_obs:tuple[cp.ndarray],
                   covariances: list[csr_matrix], gamma: float,
                   lambda_: float, shape: np.ndarray, total_data: int,
                   buffer: cp.ndarray) -> cp.ndarray:
    """Multiply a vector by the matrix of the local-w update.
    
    Args:
        vec: Vector to be multiplied, shape (num_obs, ).
        pos_obs: Positions of the observed entries.
        covariances: Covariance matrix for each mode, shape (I_d, I_d).
        gamma: Local regularisation parameter.
        lambda_: ADMM penalty parameter of the local update.
        shape: Size of each mode.
        total_data: Total number of entires in the tensor, N.
        buffer: Work array, shape (N, ).
        
    Returns:
        The operator appliedto vec, shape (num_obs, ).
    """
    buffer[:] = 0.0
    buffer[pos_obs] = vec
    product = kronecker_mvm(covariances, buffer, shape)
    return lambda_*product[pos_obs] + (gamma/total_data)*vec

class LocalBlock:
    """ADMM udpate for the local component.
    """

    def __init__(self, covariances: list[csr_matrix],
                 pos_obs, shape, config):
        """Initialises the variables for the local ADMM update.
        
        Args:
            covariances: Sparse, tapered covariance for each mode,
                         shape (I_,d I_d).
            pos_obs: Positions of the observed entries.
            shape: Size of each mode.
            config: Settings for the run.
        """
        self.covariances = covariances
        self.pos_obs = pos_obs
        self.shape = shape
        self.config = config
        self.num_obs = pos_obs.shape[0]
        self.total_data = int(np.prod(shape))
        self.w = cp.zeros(self.num_obs)
        self.x = cp.zeros(self.num_obs)
        self.xi = cp.zeros(self.num_obs)
        self.buffer = cp.zeros(self.total_data)
        self.component = cp.zeros(self.shape)
        self.operator = linalg.LinearOperator((self.num_obs, self.num_obs),
                                              matvec=self._matvec, dtype=cp.float64)

        def _matvec(self, vec: cp.ndarray) -> cp.ndarray:
            """Mutliply a vector by the matrix of the local CG system.
            
            Args:
                vec: Vector to be multiplied, shape (num_obs, ).
            
            Returns:
                The operator applied to vec, shape (num_obs, ).
            """
            return local_operator(vec, self.pos_obs, self.covariances,
                                  self.config_gamma, self.config.lambda_,
                                  self.shape, self.total_data,
                                  buffer=self.buffer)
                                
        def update(self, target: cp.ndarray) -> tuple[int, bool, int]:
            """Run ADMM, updating w, x, xi, and component in place.

            Args:
                target: Centred data with the global component removed,
                        with the shape of the full tensor.
            
            Returns:
                sweeps: Number of ADMM sweeps performed.
                converged: Whether both residuals met their tolerances.
                cg_failures: Number of CG solves that did not converge.
            """
            cfg = self.config
            lam = cfg.lambda_
            y_obs = target.ravel(order='F')[self.pos_obs]
            y_norm = cp.linalg.norm(y_obs)
            cg_failures, converged = 0, False

            for sweep in range(1, cfh.inner_maxiter + 1):
                x_prev = self.x

                # w-update
                b = lam*(y_obs - self.x) + self.xi
                self.w, info = linalg.cg(self.operator, b, x0=self.w,
                                        atol=cfg.cg_tol,
                                        maxiter=cfg.cg_maxiter)
                if info != 0:
                    cg_failures += 1
                self.buffer[self.pos_obs] = self.w
                r = kronecker_mvm(self.covariances, self.buffer, self.shape)
                r_obs = r[self.pos_obs]

                # x-update
                self.x = prox_map(y_obs - r_obs + self.xi/lam,
                                  self.num_obs*lam, cfg.tau)

                # xi-update
                res_pri = r_obs + self.x - y_obs
                self.xi = self.xi - lam*res_pri

                # convergence
                res_dual = lam*(self.x - x_prev)
                eps_pri = (np.sqrt(self.num_obs)*cfg.abs_tol
                           + cfg.rel_tol*max(cp.linalg.norm(r_obs),
                                             cp.linalg.norm(self.x),
                                             y_norm))
                eps_dual = (np.sqrt(self.total_data)*cfg.abs_tol
                            cfg.rel_tol*cp.linalg.norm(self.xi))

                if (cp.linalg.norm(res_pri) <= eps_pri
                    and cp.linalg.norm(res_dual) <= eps_dual):
                    converged = True
                    break
            
            self.component = r.reshape(self.shape, order='F')
            return sweep, converged, cg_failures

def qktf(I, Omega, 
         lengthscaleU: list, lengthscaleR: list, 
         varianceU: list, varianceR: list,
         tapering_range, d_MaternU, d_MaternR, R, 
         psi, sigma, gamma, lambda_, tau,
         max_iter, K0, epsilon, inner_maxiter, cg_maxiter=500,
         distance_matrix=None, verbose=False, seed=None):
    """Quantile Kernelised Tensor Factorisation (QKTF) algorithm for tensor completion.  

    Args:
        I (ndarray): input data tensor.
        Omega (ndarray): binary mask - same shape as I.
        lengthscaleU (list): list of lengthscales for the global covariance tapering in each dimension.
        varianceU (list): list of variances for the global covariance tapering in each dimension.
        tapering_range (float): range parameter for the global covariance tapering.
        d_maternU (float): degree of Matern kernel for global covariance tapering.
        R (int): CP decomposition rank used in reconstruction of global component.
        psi (float): smoothness parameter for covariance tapering.
        sigma (float): ADMM penalty parameter.
        tau (float): quantile parameter for ADMM algorithm.
        max_iter (int): maximum number of iterations for the ADMM algorithm.
        epsilon (float): convergence threshold for the ADMM algorithm.

    Returns:
        M_component (ndarray): reconstructed global component of the tensor.
    """
    N = I.shape 
    N = np.array(N)     
    D = I.ndim

    if I.shape != Omega.shape:
        raise ValueError("I and Omega must have the same shape")
    if R < 1:
        raise ValueError("R must be at least 1")
    if not 0 < tau < 1:
        raise ValueError("tau must be between 0 and 1")
    for name, values in (("lengthscaleU", lengthscaleU),
                         ("lengthscaleR", lengthscaleR),
                         ("varianceU", varianceU),
                         ("varianceR", varianceR)):
        if len(values) != D-1:
            raise ValueError(f"{name} needs {D-1} values")

    # ----- Pre-processing -----
    Omega = Omega.astype(bool) 
    pos_miss = cp.where(Omega == 0)
    num_obs = int(cp.sum(Omega).item()) 
    total_data = int(np.prod(N)) 

    mask_matrix = [unfold(Omega, d) for d in range(D)] 
    mask_matrixT = [mask_matrix[d].T for d in range(D)] 
    mask_flat = [mask_matrix[d].ravel(order='F') for d in range(D)] 
    pos_obs = [cp.where(mask_flat[d] == 1) for d in range(D)] 

    train_matrix = I[Omega] 
    centre = cp.mean(train_matrix)
    Isubmean = I - centre

    T = cp.where(Omega, Isubmean, 0.0) 

    hyper_Ku, hyper_Kr = [None]*D, [None]*D 
    Ku, Kr = [None]*D, [None]*D 
    inv_Ku = [None]*D 

    for d in range(D-1): 
        if distance_matrix is not None and distance_matrix[d] is not None:
            a = distance_matrix[d]
        else:
            a = cp.arange(N[d]) 

        hyper_Ku[d] = [cp.log(lengthscaleU[d]), 
                       cp.log(varianceU[d])] 
        Ku[d] = cov_matern(d_MaternU, 
                           hyper_Ku[d], 
                           a) 
        inv_Ku[d] = cp.linalg.inv(Ku[d]) 

        hyper_Kr[d] = [cp.log(lengthscaleR[d]), 
                       cp.log(varianceR[d]), 
                       cp.log(tapering_range)]
        TaperM = bohman([hyper_Kr[d][2]], 
                        a)
        Kr[d] = csr_matrix(cov_matern(d_MaternR, 
                                      hyper_Kr[d][:2], 
                                      a)*TaperM) 

    inv_Ku[D-1] = cp.eye(N[D-1])
    Kr[D-1] = csr_matrix(eye(N[D-1])) 

    # ----- Initialisations -----
    X = T.copy() 

    rng = np.random.default_rng(seed)

    z, theta = [], []

    for d in range(D):
        dims = [N[i] for i in range(D) if i != d]
        unfold_shape = (int(cp.prod(cp.array(dims))), N[d])
        z.append(cp.zeros(unfold_shape))
        theta.append(cp.zeros(unfold_shape))

    U = [cp.asarray(rng.standard_normal((N[d], R))) for d in range(D)] 
    UTvector = [U[d].T.ravel(order='F') for d in range(D)] 

    Rtensor = cp.zeros(N) 
    w_warm = cp.zeros(num_obs)
    x = cp.zeros(num_obs) 
    xi = cp.zeros(num_obs) 

    d_all = cp.arange(D) 
    train_norm = cp.linalg.norm(T) 
    last_ten = T.copy() 
    pbar = tqdm(total=max_iter, desc="QKTF Iterations") 
    iter = 0 

    global_sweep_history = [] 
    global_hit_cap = 0
    global_cg_nonconverged = 0
    local_sweep_history = []
    local_hit_cap = 0
    local_cg_nonconverged = 0

    while True: 
        Gtensor = X - Rtensor 
        Gtensor_mask = Gtensor * Omega

        # Global component iteration
        global_sweeps = []
        l_sweeps, l_converged = None, None

        for d in range(D): 
            dsub = [m for m in range(D) if m != d]
            Gtensor_unfold = unfold(Gtensor_mask, d).T 
            KrU = build_khatri_rao(U, dsub) 

            # Actual Global ADMM optimisation call.
            UTvector[d], z[d], theta[d], g_sweeps, g_converged, gcg_nonconverged = global_admm(
                inv_Ku[d], KrU, mask_matrixT[d], Gtensor_unfold,
                UTvector[d], z[d], theta[d], psi, sigma, inner_maxiter, tau, R,
                num_obs, cg_maxiter=cg_maxiter, rel_tol=1e-4, abs_tol=1e-4, verbose=verbose
                )
            U[d] = (UTvector[d].reshape(R, N[d], order = 'F')).T 
            global_sweep_history.append(g_sweeps)
            global_sweeps.append(g_sweeps)
            if not g_converged:
                global_hit_cap += 1
            global_cg_nonconverged += gcg_nonconverged
        
        M = reconstruct_tensor(U, N) 
        X[pos_miss] = M[pos_miss] + Rtensor[pos_miss] 
        
        if iter >= K0:
            Ltensor = X - M 
            Ltensor_mask = Ltensor * Omega 

            # Actual Local ADMM optimisation call.
            Rvector, w_warm, x, xi, l_sweeps, l_converged, lcg_nonconverged = local_admm(
                lambda_, gamma, w_warm, xi, x, Kr, pos_obs[0], total_data,
                Ltensor_mask, inner_maxiter, tau, cg_maxiter=cg_maxiter, rel_tol=1e-4, abs_tol=1e-4, verbose=verbose
                )

            local_sweep_history.append(l_sweeps)
            if not l_converged:
                local_hit_cap += 1
            local_cg_nonconverged += lcg_nonconverged

            Rtensor = Rvector.reshape(N, order = 'F')
        else:
            Rtensor[:] = 0.0 

        X[pos_miss] = M[pos_miss] + Rtensor[pos_miss]
        Xori = X + centre 

        # Convergence checks
        iter += 1 
        tol = cp.linalg.norm((X - last_ten))/train_norm 
        last_ten = X.copy() 
        
        pbar.update(1)
        pbar.set_postfix({
            'tol': f'{tol:.2e}',
            'g_sweeps (max)': int(max(global_sweeps)),
            'g_hit_cap': sum(1 for s in global_sweeps if s >= inner_maxiter),
            'l_sweeps': ('-' if l_sweeps is None else l_sweeps)
        })
        
        if not cp.isfinite(tol):
            pbar.close()
            raise FloatingPointError(f"QKTF diverged at iteration {iter}")
        
        if (tol < epsilon and iter > K0) or (iter >= max_iter):
            pbar.close()
            if (iter >= max_iter):
                print("Maximum number of iterations reached.")
            break

    # ========== ADMM convergence summary ==========
    if len(global_sweep_history) > 0:
        g_arr = np.array(global_sweep_history)
        print(f"global_admm: {len(g_arr)} calls, sweeps used avg={g_arr.mean():.1f} "
              f"max={g_arr.max()} (cap={inner_maxiter}); hit cap in {global_hit_cap}/{len(g_arr)} "
              f"calls ({100 * global_hit_cap / len(g_arr):.1f}%) "
              f"{global_cg_nonconverged} inner CG solve(s) did not reach atol within cg_maxiter={cg_maxiter}")
        
    if len(local_sweep_history) > 0:
        l_arr = np.array(local_sweep_history)
        print(f"local_admm: {len(l_arr)} calls, sweeps used avg={l_arr.mean():.1f} "
              f"max={l_arr.max()} (cap={inner_maxiter}); hit cap in {local_hit_cap}/{len(l_arr)} "
              f"calls ({100 * local_hit_cap / len(l_arr):.1f}%) "
              f"{local_cg_nonconverged} inner CG solve(s) did not reach atol within cg_maxiter={cg_maxiter}")
        
    return Xori, Rtensor, M + centre