"""Radial Basis Function (RBF) Interpolation Module.

This module provides a collection of functions to work with Radial Basis Function (RBF) networks,
which are commonly used for interpolation, regression, and function approximation tasks. The RBFs
are computed using Gaussian kernel functions (GKF) and are capable of modeling complex paths and signals.

All functions work with RBFs computed using Gaussian kernels, which are expressed as:

$GKF(x) = exp(-((x - c)^2 / (2 * sigma2)))$

Where `x` is the path parameter, `c` is the center of the kernel, and `sigma2` is the variance of the kernel.

The recursive regression methods applied in `updateRBF` use a least-squares approach to iteratively update the weights,
while other functions provide tools for decoding paths, calculating derivatives, and working with quaternions or Cartesian coordinates.

Copyright (c) 2024- Jozef Stefan Institute

Authors: Leon Zlajpah.
"""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from robotblockset.tools import _eps, isscalar, isvector
from robotblockset.rbs_typing import ArrayLike, Poses3DType, QuaternionsType


RBFType = Dict[str, Any]


def _kernel_values(
    x: np.ndarray, c: np.ndarray, sigma2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return numerically stable Gaussian kernel values and intermediates."""
    tmp1 = x - c
    tmp2 = -0.5 * tmp1**2
    tmp3 = tmp2 / sigma2

    # Normalized RBF values are invariant to a common scale factor. Shifting
    # each row prevents all kernels from underflowing far from their centers.
    f = np.exp(tmp3 - np.max(tmp3, axis=1, keepdims=True))
    h = np.sum(f, axis=1)
    return tmp1, tmp3, f, h


def _validate_rbf(RBF: RBFType) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and return the center, variance, and weight arrays."""
    try:
        c = np.asarray(RBF["c"], dtype=float)
        sigma2 = np.asarray(RBF["sigma2"], dtype=float)
        w = np.asarray(RBF["w"], dtype=float)
    except KeyError as exc:
        raise ValueError(f"RBF is missing required entry {exc.args[0]!r}") from exc

    if c.ndim != 1 or c.size < 2:
        raise ValueError("RBF centers must be a vector with at least two elements")
    if sigma2.shape != c.shape:
        raise ValueError("RBF sigma2 must have the same shape as the centers")
    if not np.all(np.isfinite(c)) or not np.all(np.isfinite(sigma2)):
        raise ValueError("RBF centers and sigma2 must contain only finite values")
    if np.any(sigma2 <= 0):
        raise ValueError("RBF sigma2 values must be positive")
    if w.ndim != 2 or w.shape[0] != c.size:
        raise ValueError("RBF weights must have shape (number of centers, outputs)")
    if not np.all(np.isfinite(w)):
        raise ValueError("RBF weights must contain only finite values")
    return c, sigma2, w


def _normalize_quaternion_path(q: np.ndarray) -> np.ndarray:
    """Normalize quaternions and choose signs continuously along the path."""
    norms = np.linalg.norm(q, axis=1)
    if np.any(norms <= _eps):
        raise ValueError("Decoded RBF contains a zero-norm quaternion")

    q = q / norms[:, np.newaxis]
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] = -q[i]
    return q


def encodeRBF(x: ArrayLike, y: ArrayLike, N: int = 25, c: Optional[ArrayLike] = None, sigma2: Optional[ArrayLike] = None, bc: Optional[ArrayLike] = None, coff: float = 0.02, sfac: float = 3.0) -> RBFType:
    """
    Encode path y(x) with Radial Basis Functions (RBF) by calculating weights for Gaussian Kernel Functions (GKF).

    The Gaussian Kernel Function (GKF) is defined as:

    $GKF(x) = $exp(-((x - c)^2 / (2 * sigma2)))$

    The Radial Basis Function (RBF) is a weighted sum of these Gaussian kernel functions:
    RBF(x) = $sum(w * GKF(x)) / sum(GKF(x))$

    Optionally, initial and final velocity and acceleration boundary conditions can be defined, which will be
    included in the matrix for solving the RBF weights.

    A dictionary containing the RBF parameters is defined as follows:

        - RBF["N"] : Number of Gaussian kernel functions (N)
        - RBF["w"] : Weights of the GKF (N, m)
        - RBF["c"] : Centers of the GKF (N,)
        - RBF["sigma2"] : Standard deviation of the GKF (N,)

    Parameters
    ----------
    x : ArrayLike
        Path parameter (n, ). A 1D array representing the path or domain of the function.
    y : ArrayLike
        Measured signals (n, m). A 2D array of shape (n, m) where each column corresponds to a signal.
    N : int, optional
        The number of Gaussian kernel functions (GKF) used. Default is 25.
    c : ArrayLike, optional
        equidistantly or set to `x` if `n == N`.
    sigma2 : ArrayLike, optional
        `(diff(c) * 0.75)**2`.
    bc : ArrayLike, optional
        Boundary conditions of the form `[ydot(0), ydot(end), yddot(0), yddot(end)]` (4, m), where m is the number of signals.
        If not provided, no boundary conditions are applied.
    coff : float, optional
        The relative offset for auxiliary GKF centers. Default is 0.02, with typical values between 0.01 and 0.05.
    sfac : float, optional
        A scaling factor for sigma2 in auxiliary GKF. Default is 3.0.

    Returns
    -------
    RBFType
        A dictionary containing the RBF parameters
    Raises
    ------
    ValueError
        If the input parameters are incorrect, such as mismatched dimensions.

    Notes
    -----
    - The function applies Radial Basis Function (RBF) interpolation to the input path `x` and corresponding measured signals `y`.
    - The boundary conditions `bc` are applied if provided, influencing the RBF computation.
    - The solution involves constructing a matrix `A` and solving for the weights `w` by using a pseudo-inverse.
    """

    if not isinstance(N, (int, np.integer)) or isinstance(N, bool) or N < 2:
        raise ValueError("N must be an integer greater than or equal to two")
    if not isvector(x):
        raise ValueError("Parameter x is not vector")
    x = np.asarray(x, dtype="float")
    y = np.asarray(y, dtype="float")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Parameters x and y must contain only finite values")
    if y.ndim == 1:
        y = y[:, np.newaxis]
    elif y.ndim != 2:
        raise ValueError("Parameter y must have shape (n,) or (n, m)")
    n = len(x)
    if y.shape[0] != n:
        raise ValueError(f"Parameter x and y do not have corresponding shapes {x.shape} and {y.shape}")

    if c is None:
        if N == n:
            c = x.copy()
        else:
            c = np.linspace(np.min(x), np.max(x), N)
    else:
        c = np.asarray(c, dtype=float)
        if c.ndim != 1 or c.size < 2:
            raise ValueError("Parameter c must be a vector with at least two elements")
        N = c.size

    if not np.all(np.isfinite(c)):
        raise ValueError("Parameter c must contain only finite values")
    if np.any(np.diff(c) <= 0):
        raise ValueError("RBF centers must be strictly increasing")

    if sigma2 is None:
        sigma2 = (np.diff(c) * 0.75) ** 2
        sigma2 = np.concatenate((sigma2, [sigma2[-1]]))
    elif isscalar(sigma2):
        sigma_scale = float(np.asarray(sigma2).item())
        if not np.isfinite(sigma_scale) or sigma_scale <= 0:
            raise ValueError("Scalar sigma2 must be finite and positive")
        _sigma2 = (np.diff(c) * sigma_scale) ** 2
        sigma2 = np.concatenate((_sigma2, [_sigma2[-1]]))
    else:
        sigma2 = np.asarray(sigma2, dtype=float)
        if sigma2.shape != c.shape:
            raise ValueError("Parameter sigma2 must have the same shape as c")

    if not np.all(np.isfinite(sigma2)) or np.any(sigma2 <= 0):
        raise ValueError("Parameter sigma2 must contain finite positive values")

    if bc is not None:
        bc = np.asarray(bc, dtype=float)
        if bc.shape != (4, y.shape[1]):
            raise ValueError(f"Parameter bc must have shape {(4, y.shape[1])}")
        if not np.all(np.isfinite(bc)):
            raise ValueError("Parameter bc must contain only finite values")
        if not np.isfinite(coff) or coff <= 0:
            raise ValueError("Parameter coff must be finite and positive")
        if not np.isfinite(sfac) or sfac <= 0:
            raise ValueError("Parameter sfac must be finite and positive")

        dc = np.diff(c) * coff
        c = np.concatenate((c, [c[0] + dc[0], c[-1] - dc[-1], c[0] + 2 * dc[0], c[-1] - 2 * dc[-1]]))
        sigma2 = np.concatenate((sigma2, sigma2[[0, -1, 0, -1]] / sfac**2))
        y = np.concatenate((y, bc), axis=0)
        N = c.size

    x = x.reshape(-1, 1)
    RBF = {"N": N, "c": c, "sigma2": sigma2}

    tmp1, tmp3, f, h = _kernel_values(x, c, sigma2)

    if bc is not None:
        tmp6 = -tmp1 / sigma2
        fd = tmp6 * f
        hd = np.sum(fd, axis=1)
        u = fd * h[:, np.newaxis] - f * hd[:, np.newaxis]
        Ad = u / (h**2)[:, np.newaxis]

        tmp8 = (-2 * tmp3 - 1) / sigma2
        fdd = tmp8 * f
        hdd = np.sum(fdd, axis=1)

        a1 = fdd / h[:, np.newaxis]
        a2 = 2 * fd * hd[:, np.newaxis] / (h**2)[:, np.newaxis]
        a3 = 2 * f * (hd**2)[:, np.newaxis] / (h**3)[:, np.newaxis]
        a4 = f * hdd[:, np.newaxis] / (h**2)[:, np.newaxis]
        Add = a1 - a2 + a3 - a4

        A = np.concatenate(
            (
                f / h[:, np.newaxis],
                Ad[[0, -1], :],
                Add[[0, -1], :],
            ),
            axis=0,
        )
    else:
        A = f / h[:, np.newaxis]

    AI = np.linalg.pinv(A)
    RBF["w"] = np.dot(AI, y)

    return RBF


def decodeRBF(x: ArrayLike, RBF: RBFType, calc_derivative: int = 0) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Generate path at points `x` encoded by Gaussian Radial Basis Functions (RBF) with Gaussian Kernel Functions (GKF).

    The Gaussian Kernel Function (GKF) is defined as:

    $GKF(x) = exp(-((x - c)^2 / (2 * sigma2)))$

    The Radial Basis Function (RBF) is a weighted sum of these Gaussian kernel functions:

    $RBF(x) = sum(w * GKF(x)) / sum(GKF(x))$

    Optionally, derivatives of the path (velocity, acceleration, jerk) can be calculated by setting the `calc_derivative` parameter.

    A dictionary containing the RBF parameters is defined as follows:

        - RBF["N"] : Number of Gaussian kernel functions (N)
        - RBF["w"] : Weights of the GKF (N, m)
        - RBF["c"] : Centers of the GKF (N,)
        - RBF["sigma2"] : Standard deviation of the GKF (N,)

    Parameters
    ----------
    x : ArrayLike
        Path parameter (n,). A 1D array of the path or domain where the RBF will be evaluated.
    RBF : RBFType
        A dictionary containing the RBF parameters
    calc_derivative : int, optional
        The order of the derivative to calculate from 0 to 3(default is 0, which means no derivatives). The options are:

    Returns
    -------
    y : np.ndarray
        Path values (n, m). The values of the path at the points `x`.
    yd : np.ndarray, optional
        Path velocities (n, m), returned if `calc_derivative >= 1`.
    ydd : np.ndarray, optional
        Path accelerations (n, m), returned if `calc_derivative >= 2`.
    yddd : np.ndarray, optional
        Path jerks (n, m), returned if `calc_derivative == 3`.

    Raises
    ------
    ValueError
        If input parameters are invalid or mismatched in dimensions.

    Notes
    -----
    The function uses Gaussian kernel functions to generate the path and
    analytically computes the requested derivatives.
    """
    if not isinstance(calc_derivative, (int, np.integer)) or isinstance(calc_derivative, bool) or calc_derivative not in (0, 1, 2, 3):
        raise ValueError("calc_derivative must be an integer from 0 to 3")
    if not isvector(x):
        raise ValueError("Parameter x is not a vector")

    x = np.asarray(x, dtype="float")
    if not np.all(np.isfinite(x)):
        raise ValueError("Parameter x must contain only finite values")
    x = x.reshape(-1, 1)
    c, sigma2, w = _validate_rbf(RBF)

    # Compute the Gaussian kernel function for the given input
    tmp1, tmp3, f, h = _kernel_values(x, c, sigma2)
    A = f / h[:, np.newaxis]

    # Compute the path values
    y = np.dot(A, w)

    # Compute the first derivative (velocity) if requested
    if calc_derivative == 0:
        return y
    else:
        tmp6 = -tmp1 / sigma2
        fd = tmp6 * f
        hd = np.sum(fd, axis=1)
        u = fd * h[:, np.newaxis] - f * hd[:, np.newaxis]
        Ad = u / (h**2)[:, np.newaxis]

        ydot = np.dot(Ad, w)

        if calc_derivative == 1:
            return y, ydot
        else:
            # Compute the second derivative (acceleration)
            tmp8 = (-2 * tmp3 - 1) / sigma2
            fdd = tmp8 * f
            hdd = np.sum(fdd, axis=1)

            a1 = fdd / h[:, np.newaxis]
            a2 = 2 * fd * hd[:, np.newaxis] / (h**2)[:, np.newaxis]
            a3 = 2 * f * (hd**2)[:, np.newaxis] / (h**3)[:, np.newaxis]
            a4 = f * hdd[:, np.newaxis] / (h**2)[:, np.newaxis]
            Add = a1 - a2 + a3 - a4

            yddot = np.dot(Add, w)

            if calc_derivative == 2:
                return y, ydot, yddot
            else:
                # Compute the third derivative (jerk)
                tmp9 = (2 * tmp3 + 3) / sigma2
                tmp10 = -tmp6 * tmp9
                fddd = tmp10 * f
                hddd = np.sum(fddd, axis=1)

                b1 = fddd * (h**2)[:, np.newaxis] + fdd * (2 * h * hd)[:, np.newaxis]
                b2 = 2 * (fdd * (h * hd)[:, np.newaxis] + fd * (hd**2)[:, np.newaxis] + fd * (h * hdd)[:, np.newaxis])
                b3 = 2 * (fd * (hd**2)[:, np.newaxis] + f * (2 * hd * hdd)[:, np.newaxis])
                b4 = fd * (h * hdd)[:, np.newaxis] + f * (hd * hdd)[:, np.newaxis] + f * (h * hddd)[:, np.newaxis]

                c1 = (b1 - b2 + b3 - b4) / (h**3)[:, np.newaxis]
                c2 = 3 * Add * hd[:, np.newaxis] / h[:, np.newaxis]

                Addd = c1 - c2
                ydddot = np.dot(Addd, w)

                return y, ydot, yddot, ydddot


def decodeQuaternionRBF(x: ArrayLike, RBF: RBFType) -> QuaternionsType:
    """
    Generate quaternion path at points `x` encoded by Gaussian Radial Basis Functions (RBF) with Gaussian Kernel Functions (GKF).

    The Gaussian Kernel Function (GKF) is defined as:
    GKF(x) = exp(-((x - c)^2 / (2 * sigma2)))

    The Radial Basis Function (RBF) is a weighted sum of these Gaussian kernel functions:
    RBF(x) = sum(w * GKF(x)) / sum(GKF(x))

    This function decodes the quaternion path `y(x)` encoded by the RBF, ensuring the resulting path is normalized to unit quaternions.

    A dictionary containing the RBF parameters is defined as follows:

        - RBF["N"] : Number of Gaussian kernel functions (N)
        - RBF["w"] : Weights of the GKF (N, m)
        - RBF["c"] : Centers of the GKF (N,)
        - RBF["sigma2"] : Standard deviation of the GKF (N,)

    Parameters
    ----------
    x : ArrayLike
        Path parameter (n,). A 1D array representing the path or domain where the quaternion path is evaluated.
    RBF : RBFType
        A dictionary containing the RBF parameters

    Returns
    -------
    path : QuaternionsType
        The computed quaternion path values (n, 4). The path is represented as unit quaternions at the points `x`.

    Raises
    ------
    ValueError
        If the input parameters are invalid or mismatched in dimensions.

    Notes
    -----
    - The function normalizes the resulting quaternion path to ensure that each quaternion has unit magnitude.
    - The quaternion is represented as a 4-dimensional vector, and the function ensures that each decoded quaternion lies on the unit sphere in 4D space.
    """
    if not isvector(x):
        raise ValueError("Parameter x is not a vector")
    _, _, w = _validate_rbf(RBF)
    if w.shape[1] != 4:
        raise ValueError("RBF is not encoding quaternion path")

    q = decodeRBF(x, RBF, calc_derivative=0)
    return _normalize_quaternion_path(q)


def decodeCartesianRBF(x: ArrayLike, RBF: RBFType) -> Poses3DType:
    """
    Generate Cartesian path at points `x` encoded by Gaussian Radial Basis Functions (RBF) with Gaussian Kernel Functions (GKF).

    The Gaussian Kernel Function (GKF) is defined as:
    GKF(x) = exp(-((x - c)^2 / (2 * sigma2)))

    The Radial Basis Function (RBF) is a weighted sum of these Gaussian kernel functions:
    RBF(x) = sum(w * GKF(x)) / sum(GKF(x))

    This function decodes the Cartesian path `y(x)` encoded by the RBF. It assumes that the path includes 3D spatial data
    along with quaternion orientations in 7-dimensional space (x, y, z, qw, qx, qy, qz).

    A dictionary containing the RBF parameters is defined as follows:

        - RBF["N"] : Number of Gaussian kernel functions (N)
        - RBF["w"] : Weights of the GKF (N, m)
        - RBF["c"] : Centers of the GKF (N,)
        - RBF["sigma2"] : Standard deviation of the GKF (N,)

    Parameters
    ----------
    x : ArrayLike
        Path parameter (n,). A 1D array representing the path or domain where the Cartesian path is evaluated.
    RBF : RBFType
        A dictionary containing the RBF parameters

    Returns
    -------
    path : Poses3DType
        The computed Cartesian path values (n, m). The path includes 3D position and quaternion orientation at each point `x`.

    Raises
    ------
    ValueError
        If the input parameters are invalid or mismatched in dimensions (e.g., RBF weights not encoding a Cartesian path).

    Notes
    -----
    - The function expects the RBF weights `w` to encode both the 3D positions and quaternion orientations, so `w` should have 7 columns.
    - The quaternion is normalized to ensure it has unit magnitude (i.e., it lies on the unit sphere in 4D space).
    """
    if not isvector(x):
        raise ValueError("Parameter x is not a vector")
    _, _, w = _validate_rbf(RBF)
    if w.shape[1] != 7:
        raise ValueError("RBF is not encoding Cartesian path")

    x = np.asarray(x, dtype="float")
    y = decodeRBF(x, RBF, calc_derivative=0)

    # Normalize the quaternions
    y[:, 3:] = _normalize_quaternion_path(y[:, 3:])

    return y


def jacobiRBF(x: ArrayLike, RBF: RBFType, deps: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the Jacobian and its derivative for RBF encoded path at points `x` using numeric differentiation.

    The Jacobian is calculated as the numerical derivative of the path with respect to the path parameter `x`,
    and the derivative of the Jacobian is also computed using finite differences.

    A dictionary containing the RBF parameters is defined as follows:

        - RBF["N"] : Number of Gaussian kernel functions (N)
        - RBF["w"] : Weights of the GKF (N, m)
        - RBF["c"] : Centers of the GKF (N,)
        - RBF["sigma2"] : Standard deviation of the GKF (N,)

    Parameters
    ----------
    x : ArrayLike
        Path parameter (n,). A 1D array representing the points at which the Jacobian is computed.
    RBF : RBFType
        A dictionary containing the RBF parameters.
    deps : float, optional
        The step size used for numerical differentiation. Default is `1e-5`.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        J (n, m) and Jd (n, m) for the path and its Jacobian derivative.

    Raises
    ------
    ValueError
        If the input parameters are invalid or mismatched in dimensions.

    Notes
    -----
    - The function computes the Jacobian `J` and its derivative `Jd` by evaluating the RBF-encoded path at three points:
      - At `x`, at `x + deps`, and at `x - deps`.
    - The result is a numerical differentiation approach using the finite difference method.
    """
    x = np.asarray(x, dtype=float)
    if not isvector(x):
        raise ValueError("Parameter x is not a vector")
    if not np.isscalar(deps) or not np.isfinite(deps) or deps <= 0:
        raise ValueError("deps must be a finite positive scalar")
    deps = float(deps)

    y0 = decodeRBF(x, RBF)
    y1 = decodeRBF(x + deps, RBF)
    J = (y1 - y0) / deps

    y2 = decodeRBF(x - deps, RBF)
    J1 = (y0 - y2) / deps
    Jdot = (J - J1) / deps

    return J, Jdot


def updateRBF(x: float, yn: ArrayLike, RBF: RBFType) -> Tuple[np.ndarray, RBFType]:
    """
    Update RBF weights using recursive regression.

    This function updates the weights of the Radial Basis Function (RBF) network using a recursive regression
    method. The update is performed by adjusting the weights based on the difference between the measured signal ``yn``
    and the signal predicted by the RBF model at the given path parameter ``x``. The update is done using the recursive
    least squares approach.

    A dictionary containing the RBF parameters is defined as follows:

        - RBF["N"] : Number of Gaussian kernel functions (N)
        - RBF["w"] : Weights of the GKF (N, m)
        - RBF["c"] : Centers of the GKF (N,)
        - RBF["sigma2"] : Standard deviation of the GKF (N,)
        - RBF["p"] : Recursive regression matrix (N, N)
        - RBF["lambda"] : Regularization parameter for recursive regression.

    Parameters
    ----------
    x : float
        The path parameter at which the RBF model is evaluated. It is a scalar value.
    yn : ArrayLike
        Measured signals (m,). A 1D array representing the observed data for which the RBF model is being updated.
    RBF : RBFType
        A dictionary containing the RBF parameters

    Returns
    -------
    y : np.ndarray
        The calculated signal at ``x`` with shape ``(m,)``. This is the
        predicted signal after updating the weights.
    RBF : RBFType
        Updated RBF parameters, including the updated weights and the regression matrix.

    Raises
    ------
    ValueError
        If the input parameters are invalid or mismatched in dimensions. For example, if `x` is not a scalar or if `yn` is not a vector.

    Notes
    -----
    - The recursive regression method adjusts the weights based on the error
      between the predicted and measured values.
    - The ``lambda`` parameter serves as a regularization term to prevent
      overfitting during the weight update process.
    - This method is often used in online learning scenarios where the model is updated iteratively with new data points.
    """
    if not isscalar(x):
        raise ValueError("Parameter x must be scalar")
    if not isvector(yn):
        raise ValueError("Parameter yn must be vector")

    if not np.isfinite(x):
        raise ValueError("Parameter x must be finite")

    x = np.asarray(x, dtype=float).reshape(-1, 1)
    yn = np.asarray(yn, dtype=float).reshape(1, -1)
    if not np.all(np.isfinite(yn)):
        raise ValueError("Parameter yn must contain only finite values")

    c, sigma2, w = _validate_rbf(RBF)

    if yn.shape[1] != w.shape[1]:
        raise ValueError(f"Measured values size must be {w.shape[1]}")

    _, _, f, h = _kernel_values(x, c, sigma2)
    A = f / h[:, None]

    y = A @ w

    # Recursive regression
    if "p" not in RBF or "lambda" not in RBF:
        raise ValueError("RBF must contain 'p' and 'lambda' for recursive updates")
    p = np.asarray(RBF["p"], dtype=float)
    if p.shape != (c.size, c.size) or not np.all(np.isfinite(p)):
        raise ValueError(f"RBF p must be a finite matrix with shape {(c.size, c.size)}")
    forgetting_factor = RBF["lambda"]
    if not np.isscalar(forgetting_factor) or not np.isfinite(forgetting_factor) or forgetting_factor <= 0:
        raise ValueError("RBF lambda must be a finite positive scalar")
    forgetting_factor = float(forgetting_factor)

    ATA = A.T @ A
    den = (forgetting_factor + A @ p @ A.T).item()
    if den <= _eps:
        raise ValueError("Recursive regression denominator must be positive")
    p = (1.0 / forgetting_factor) * (p - (p @ ATA @ p) / den)

    er = yn - y
    RBF["w"] = w + (p @ A.T) @ er
    RBF["p"] = p

    y = A @ RBF["w"]
    return y.ravel(), RBF
