"""Optimal Trajectory Generation Module.

This module provides utilities for the generation of time-optimal trajectories with bounded position,
velocity, and acceleration. It includes functions for calculating and optimizing trajectories
using constraints for both Cartesian and joint space. The module leverages numerical optimization
and interpolation to create smooth paths that satisfy given constraints, ensuring that the motion
is as fast as possible without violating the constraints.

Copyright (c) 2024- Jozef Stefan Institute

Authors: Leon Zlajpah.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import fminbound, fmin
import matplotlib.pyplot as plt
from typing import Callable, Optional, Sequence, Tuple, Union

from robotblockset.rbs_typing import ArrayLike
from robotblockset.trajectories import pathlen, interpPath, interpCartesianPath
from robotblockset.transformations import parse_norm_scale, qmtimes, qtranspose, xerrnorm
from robotblockset.tools import vector, gradientPath, gradientCartesianPath, execution_environment

import itertools

try:
    import toppra as ta
    import toppra.constraint as ta_constraint
    import toppra.algorithm as ta_algorithm
except ImportError:
    ta = None
    ta_constraint = None
    ta_algorithm = None


class path_constraints:
    """
    A class to define constraints on the path motion, including:
    - Maximum velocity and acceleration in Cartesian and joint spaces.

    """

    def __init__(self) -> None:
        """
        Initialize an empty set of path velocity and acceleration constraints.

        Attributes
        ----------
        xdnmax : float, optional
            Maximum path velocity in Cartesian space.
        xddnmax : float, optional
            Maximum path acceleration in Cartesian space.
        xdmax : np.ndarray, optional
            Maximum velocity in Cartesian space.
        xddmax : np.ndarray, optional
            Maximum acceleration in Cartesian space.
        qdmax : np.ndarray, optional
            Maximum joint velocity.
        qddmax : np.ndarray, optional
            Maximum joint acceleration.
            
        Returns
        -------
        None
            This constructor initializes the constraint container in place.
        """
        self.xdnmax: Optional[float] = None
        self.xddnmax: Optional[float] = None
        self.xdmax: Optional[np.ndarray] = None
        self.xddmax: Optional[np.ndarray] = None
        self.qdmax: Optional[np.ndarray] = None
        self.qddmax: Optional[np.ndarray] = None


def splinedif(s: float, path_s: ArrayLike, path: ArrayLike, ds: float = 0.001, Cartesian: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Numerically calculates path Jacobian and its derivative.

    Parameters
    ----------
    s : float
        Path parameter.
    path_s : ArrayLike
        Path parameters for path (n, ).
    path : ArrayLike
        Path task positions (n, m).
    ds : float, optional
        Path step, by default 0.001.
    Cartesian : bool, optional
        Whether the path is Cartesian task poses, by default False.

    Returns
    -------
    tuple
        - x (m, ): Task position.
        - sJ (m, ): Jacobian dx/ds.
        - sJd (m, ): Second derivative d2(x)/ds2.
    """

    _s = np.asarray(path_s, dtype="float")
    _x = np.asarray(path, dtype="float")
    m = _x.shape[1]

    si = np.array([s, s + ds / 2, s + ds])
    cs = CubicSpline(_s, _x, axis=0)
    xi = cs(si)
    x = xi[0]

    sJ = np.diff(xi, axis=0) / ds * 2
    if m == 7 and Cartesian:
        omega_q = 2 * qmtimes(sJ[:, 3:], qtranspose(xi[:2, 3:]))
        sJ = np.hstack((sJ[:, :3], omega_q[:, 1:]))

    sJd = np.diff(sJ, axis=0) / ds * 2
    sJ = sJ[0]
    sJd = sJd[0]

    return x, sJ, sJd


class path_kinematics:
    """
    A class that handles the kinematics of a path, including calculating task positions,
    velocities, and accelerations, along with their corresponding Jacobians.
    """

    def __init__(self, path: ArrayLike, path_s: Optional[ArrayLike] = None, path_q: Optional[ArrayLike] = None, Cartesian: bool = False, dkin: Optional[Callable[..., Tuple[np.ndarray, np.ndarray]]] = None, ds: float = 0.001, norm_scale: Union[float, ArrayLike] = 1.0) -> None:
        """
        Initialize the path kinematics model used for trajectory optimization.

        Parameters
        ----------
        path : ArrayLike
            Path samples in task space or joint space.
        path_s : ArrayLike, optional
            Path parameter values associated with the samples. If omitted, they are computed from the path.
        path_q : ArrayLike, optional
            Joint-space samples associated with a Cartesian path.
        Cartesian : bool, optional
            If True, interpret the path as Cartesian poses.
        dkin : callable, optional
            Direct kinematics function used to map joint states to task space and Jacobians.
        ds : float, optional
            Step size used for numerical differentiation along the path.
        norm_scale : float or list of float or numpy.ndarray, optional
            Finite, nonnegative factors ``[position, orientation]``. A scalar
            means ``[1.0, norm_scale]``. Default is 1.0; zero excludes a part.
            The combined norm is ``sqrt((sp * ||ep||)**2 + (sr * ||er||)**2)``.

        Returns
        -------
        None
            This constructor initializes the path kinematics object in place.
        """ """Kinematic quantities along a parameterized path."""

        norm_scale_array = parse_norm_scale(norm_scale)
        path = np.asarray(path, dtype=float)

        if path.ndim != 2:
            raise ValueError(f"path must have shape (n, m), got {path.shape}")

        if path.shape[0] < 2:
            raise ValueError("path must contain at least two samples")

        if ds <= 0:
            raise ValueError("ds must be positive")

        if Cartesian and path.shape[1] != 7:
            raise ValueError("A Cartesian path must have shape (n, 7)")

        if path_s is None:
            path_s_array = pathlen(path, Cartesian=Cartesian, norm_scale=norm_scale_array)
        else:
            path_s_array = np.asarray(path_s, dtype=float)
            if path_s_array.ndim != 1:
                raise ValueError(f"path_s must have shape (n,), got {path_s_array.shape}")
            if path_s_array.shape[0] != path.shape[0]:
                raise ValueError(f"path_s and path are inconsistent: " f"path_s={path_s_array.shape}, path={path.shape}")
            if path_s_array[0] != 0:
                raise ValueError(f"path_s must have start from 0, got {path_s_array[0]}")

        if not np.all(np.isfinite(path_s_array)):
            raise ValueError("path_s must contain only finite values")

        if np.any(np.diff(path_s_array) <= 0):
            raise ValueError("path_s must be strictly increasing")

        if path_q is not None:
            path_q = np.asarray(path_q, dtype=float)
            if path_q.ndim != 2:
                raise ValueError(f"path_q must have shape (n, nj), got {path_q.shape}")
            if path_q.shape[0] != path.shape[0]:
                raise ValueError(f"path and path_q are inconsistent: " f"path={path.shape}, path_q={path_q.shape}")

        self.path_s = path_s_array
        self.path = path
        self.path_q = path_q
        self.Cartesian = Cartesian
        self.dkin = dkin
        self.ds = float(ds)
        self.norm_scale = norm_scale_array

        self.x: Optional[np.ndarray] = None
        self.sJ: Optional[np.ndarray] = None
        self.sJd: Optional[np.ndarray] = None
        self.J: Optional[np.ndarray] = None
        self.dJ_ds: Optional[np.ndarray] = None

    def _jacobian_at_s(self, s: float) -> np.ndarray:
        """Evaluate the robot Jacobian at path parameter s."""
        if self.dkin is None:
            raise ValueError("dkin must be provided")

        if self.Cartesian:
            if self.path_q is None:
                raise ValueError("path_q is required for a Cartesian path")
            q = splinedif(s, self.path_s, self.path_q, ds=self.ds, Cartesian=False)[0]
        else:
            q = splinedif(s, self.path_s, self.path, ds=self.ds, Cartesian=False)[0]

        _, J = self.dkin(q)
        return np.asarray(J, dtype=float)

    def calc(self, s: float) -> None:
        """Calculate path quantities at path parameter ``s``."""
        s = float(s)

        if not self.path_s[0] <= s <= self.path_s[-1]:
            raise ValueError(f"s={s} is outside path range " f"[{self.path_s[0]}, {self.path_s[-1]}]")

        self.x, self.sJ, self.sJd = splinedif(s, self.path_s, self.path, Cartesian=self.Cartesian, ds=self.ds)

        self.J = None
        self.dJ_ds = None

        if self.dkin is None:
            return

        s_min = self.path_s[0]
        s_max = self.path_s[-1]

        self.J = self._jacobian_at_s(s)

        if s - self.ds >= s_min and s + self.ds <= s_max:
            J_minus = self._jacobian_at_s(s - self.ds)
            J_plus = self._jacobian_at_s(s + self.ds)
            self.dJ_ds = (J_plus - J_minus) / (2.0 * self.ds)
        elif s + self.ds <= s_max:
            J_plus = self._jacobian_at_s(s + self.ds)
            self.dJ_ds = (J_plus - self.J) / self.ds
        elif s - self.ds >= s_min:
            J_minus = self._jacobian_at_s(s - self.ds)
            self.dJ_ds = (self.J - J_minus) / self.ds
        else:
            self.dJ_ds = np.zeros_like(self.J)

    @staticmethod
    def _prepare_trajectory_inputs(sp: ArrayLike, sv: Optional[ArrayLike], sa: Optional[ArrayLike]) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Validate path-position, velocity, and acceleration samples."""
        sp = np.atleast_1d(np.asarray(sp, dtype=float))

        if sp.ndim != 1:
            raise ValueError("sp must have shape (n,)")

        if sv is not None:
            sv = np.atleast_1d(np.asarray(sv, dtype=float))
            if sv.shape != sp.shape:
                raise ValueError(f"sv must have shape {sp.shape}, got {sv.shape}")

        if sa is not None:
            if sv is None:
                raise ValueError("sa cannot be provided without sv")
            sa = np.atleast_1d(np.asarray(sa, dtype=float))
            if sa.shape != sp.shape:
                raise ValueError(f"sa must have shape {sp.shape}, got {sa.shape}")

        return sp, sv, sa

    def s2x(self, sp: ArrayLike, sv: Optional[ArrayLike] = None, sa: Optional[ArrayLike] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform a path trajectory into a task trajectory."""
        sp, sv, sa = self._prepare_trajectory_inputs(sp, sv, sa)

        nsamp = sp.size
        m = self.path.shape[1]
        derivative_dim = 6 if self.Cartesian and m == 7 else m

        x = np.zeros((nsamp, m))
        xd = np.zeros((nsamp, derivative_dim))
        xdd = np.zeros((nsamp, derivative_dim))

        for i, s in enumerate(sp):
            self.calc(s)
            x[i] = self.x
            if sv is not None:
                xd[i] = self.sJ * sv[i]
                if sa is not None:
                    xdd[i] = self.sJ * sa[i] + self.sJd * sv[i] ** 2

        return x, xd, xdd

    def s2q_x(self, sp: ArrayLike, sv: Optional[ArrayLike] = None, sa: Optional[ArrayLike] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform a Cartesian path trajectory into joint space."""
        sp, sv, sa = self._prepare_trajectory_inputs(sp, sv, sa)

        if not self.Cartesian or self.path.shape[1] != 7:
            raise ValueError("path must be a Cartesian pose path")

        if self.path_q is None:
            raise ValueError("path_q must be provided")

        if self.dkin is None:
            raise ValueError("dkin must be provided")

        nsamp = sp.size
        nj = self.path_q.shape[1]

        q = np.zeros((nsamp, nj))
        qd = np.zeros((nsamp, nj))
        qdd = np.zeros((nsamp, nj))

        for i, s in enumerate(sp):
            q[i] = splinedif(s, self.path_s, self.path_q, ds=self.ds, Cartesian=False)[0]
            if sv is None:
                continue
            self.calc(s)
            if self.J is None or self.dJ_ds is None:
                raise RuntimeError("Jacobian calculation failed")
            J_pinv = np.linalg.pinv(self.J)
            xd = self.sJ * sv[i]
            qd_i = J_pinv @ xd
            qd[i] = qd_i
            if sa is not None:
                xdd = self.sJ * sa[i] + self.sJd * sv[i] ** 2
                Jdot = self.dJ_ds * sv[i]
                qdd[i] = J_pinv @ (xdd - Jdot @ qd_i)

        return q, qd, qdd


def accbounds(sd: float, path_kin: path_kinematics, path_con: path_constraints, calc_option: int = 0b111) -> np.ndarray:
    """
    Calculates the path acceleration bounds in (s, sd) space.

    Parameters
    ----------
    sd : float
        Path velocity.
    path_kin : path_kinematics
        Path kinematics parameters.
    path_con : path_constraints
        Velocity and acceleration constraints in Cartesian and joint space.
    calc_option : int, optional
        Bit selection for considered bounds (default is 0b111), where:
        - 0: maximal Cartesian acceleration norm
        - 1: maximal Cartesian acceleration
        - 2: maximal joint acceleration.

    Returns
    -------
    np.ndarray
        [sddmax, sddmin]: Maximum and minimum path acceleration bounds.
    """
    if path_kin.sJ is None or path_kin.sJd is None:
        return np.array([np.inf, -np.inf])
    else:
        sJ = path_kin.sJ
        sJd = path_kin.sJd
        J = path_kin.J
        Jd = path_kin.dJ_ds
    if J is None:
        calc_option &= ~0b11

    # Task acc norm
    sdd_xddnmax = np.inf
    sdd_xddnmin = -np.inf
    if path_con.xddnmax is not None and calc_option & (1 << 0):
        if path_kin.Cartesian:
            fxddn = lambda sdd: xerrnorm(sJ * sdd + sJd * sd**2, path_kin.norm_scale)
            fxddn1 = lambda sdd: np.abs(xerrnorm(sJ * sdd + sJd * sd**2, path_kin.norm_scale) - path_con.xddnmax)
        else:
            fxddn = lambda sdd: xerrnorm(J @ sJ * sdd + (J @ sJd + Jd @ sJ) * sd**2, path_kin.norm_scale)
            fxddn1 = lambda sdd: np.abs(xerrnorm(J @ sJ * sdd + (J @ sJd + Jd @ sJ) * sd**2, path_kin.norm_scale) - path_con.xddnmax)

        sdd_xddn0 = fmin(fxddn, 0, disp=0)[0]
        sdd_xddn1 = fminbound(fxddn1, sdd_xddn0 - 10, sdd_xddn0 + 20)
        sdd_xddn2 = fminbound(fxddn1, sdd_xddn0 - 20, sdd_xddn0 + 10)
        sdd_xddnmax = max(sdd_xddn1, sdd_xddn2)
        sdd_xddnmin = min(sdd_xddn1, sdd_xddn2)

    # Task acc
    sdd_xddmax = np.inf
    sdd_xddmin = -np.inf
    if path_con.xddmax is not None and (path_kin.Cartesian or calc_option & (1 << 1)):
        xddmax = path_con.xddmax
        xddmin = -xddmax
        if path_kin.Cartesian:
            a1 = sJ
            a0 = sJd * sd**2
        else:
            a1 = J @ sJ
            a0 = (J @ sJd + Jd @ sJ) * sd**2

        m = len(xddmax)
        sdd1 = np.zeros(m)  # max
        sdd2 = np.zeros(m)  # min

        for i in range(m):
            if a1[i] > 0.001:
                sdd1[i] = (xddmax[i] - a0[i]) / a1[i]
                sdd2[i] = (xddmin[i] - a0[i]) / a1[i]
            elif a1[i] < -0.001:
                sdd1[i] = (xddmin[i] - a0[i]) / a1[i]
                sdd2[i] = (xddmax[i] - a0[i]) / a1[i]
            else:
                sdd1[i] = np.inf
                sdd2[i] = -np.inf

        sdd_xddmax = np.min(sdd1)
        sdd_xddmin = np.max(sdd2)

    # Joint acc
    sdd_qddmax = np.inf
    sdd_qddmin = -np.inf
    if not (path_con.qddmax is None or (path_kin.Cartesian and (J is None or Jd is None))) and calc_option & (1 << 2):
        qddmax = path_con.qddmax
        qddmin = -qddmax
        if path_kin.Cartesian:
            Ji = np.linalg.pinv(J)
            b1 = Ji @ sJ
            b0 = Ji @ (sJd - Jd @ Ji @ sJ) * sd**2
        else:
            b1 = sJ
            b0 = sJd * sd**2

        m = len(qddmax)
        sdd1 = np.zeros(m)  # max
        sdd2 = np.zeros(m)  # min

        for i in range(m):
            if b1[i] > 0.001:
                sdd1[i] = (qddmax[i] - b0[i]) / b1[i]
                sdd2[i] = (qddmin[i] - b0[i]) / b1[i]
            elif b1[i] < -0.001:
                sdd1[i] = (qddmin[i] - b0[i]) / b1[i]
                sdd2[i] = (qddmax[i] - b0[i]) / b1[i]
            else:
                sdd1[i] = np.inf
                sdd2[i] = -np.inf

        sdd_qddmax = np.min(sdd1)
        sdd_qddmin = np.max(sdd2)

    sdd_max = min(sdd_xddmax, sdd_qddmax, sdd_xddnmax)
    sdd_min = max(sdd_xddmin, sdd_qddmin, sdd_xddnmin)

    return np.array([sdd_max, sdd_min])


def velbounds(path_kin: path_kinematics, path_con: path_constraints) -> np.ndarray:
    """
    Calculates path velocity bounds as path position `s` due to Cartesian and joint constraints.

    Parameters
    ----------
    path_kin : path_kinematics
        Path kinematics parameters.
    path_con : path_constraints
        Velocity and acceleration constraints in Cartesian and joint space.

    Returns
    -------
    np.ndarray
        [sd_xdn, sd_xd, sd_xdd, sd_qd, sd_qdd]: Path velocity bounds due to:
        - maximal Cartesian velocity norm
        - maximal Cartesian velocity
        - maximal Cartesian acceleration
        - maximal joint velocity
        - maximal joint acceleration
    """

    if path_kin.sJ is None:
        return np.array([np.inf, np.inf, np.inf, np.inf, np.inf])
    else:
        sJ = path_kin.sJ
        sJd = path_kin.sJd
        J = path_kin.J
        Jd = path_kin.dJ_ds
        if path_kin.Cartesian:
            Ji = np.linalg.pinv(J)
            JisJ = Ji @ sJ
        elif J is not None:
            JsJ = J @ sJ

    # sJn = np.linalg.norm(sJ)

    # Bounds on sd due to nominal path velocity
    if path_con.xdnmax is None or np.isinf(path_con.xdnmax) or J is None:
        sd_xdn = np.inf
    else:
        if path_kin.Cartesian:
            fxdn = lambda sd: np.abs(xerrnorm(sJ * sd, path_kin.norm_scale) - path_con.xdnmax)
        else:
            fxdn = lambda sd: np.abs(xerrnorm(JsJ * sd, path_kin.norm_scale) - path_con.xdnmax)
        sd_xdn = fmin(fxdn, 0, disp=0)[0]

    # Bounds on sd due to xdmax
    if path_con.xdmax is None or J is None:
        sd_xd = np.inf
    else:
        derivative = sJ if path_kin.Cartesian else JsJ
        # A stationary component imposes no path-speed bound, even for a zero limit.
        bounds = np.divide(path_con.xdmax, derivative,
                           out=np.full_like(derivative, np.inf, dtype=float),
                           where=derivative != 0)
        sd_xd = np.min(np.abs(bounds))

    # Bounds on sd due to xddmax
    if path_con.xddmax is None or sJd is None or J is None:
        sd_xdd = np.inf
    else:
        if np.any(np.abs(sJd) > 1e-8):
            fxdd = lambda sd: abs(np.diff(accbounds(sd, path_kin, path_con, calc_option=0b010))) - 0.00001 * sd
            sd_xdd = fmin(fxdd, 0, disp=0)[0]
            if path_kin.Cartesian:
                if np.any(np.abs(sJ) < 0.0001):
                    tmp = np.full(len(sJ), np.inf)
                    for i in range(len(sJ)):
                        if abs(sJ[i]) < 0.0001 and abs(sJd[i]) > 0.0001:
                            tmp[i] = np.sqrt(abs(path_con.xddmax[i] / sJd[i]))
                    tmp_min = np.min(tmp)
                    sd_xdd = min(sd_xdd, tmp_min)
            else:
                if np.any(np.abs(JsJ) < 0.0001):
                    tmp = np.full(len(JsJ), np.inf)
                    bx = J @ sJd + Jd @ sJ
                    for i in range(len(JsJ)):
                        if abs(JsJ[i]) < 0.0001 and abs(bx[i]) > 0.0001:
                            tmp[i] = np.sqrt(abs(path_con.xddmax[i] / bx[i]))
                    tmp_min = np.min(tmp)
                    sd_xdd = min(sd_xdd, tmp_min)
        else:
            sd_xdd = np.inf

        if sd_xdd < 0:
            raise ValueError(f"Not feasible velocity bound due to task acc: {sd_xdd} ")

    # Bounds on sd due to qdmax
    if path_con.qdmax is None or (path_kin.Cartesian and J is None):
        sd_qd = np.inf
    else:
        derivative = JisJ if path_kin.Cartesian else sJ
        bounds = np.divide(path_con.qdmax, derivative,
                           out=np.full_like(derivative, np.inf, dtype=float),
                           where=derivative != 0)
        sd_qd = np.min(np.abs(bounds))

    # Bounds on sd due to qddmax
    if path_con.qddmax is None or sJd is None or (path_kin.Cartesian and (J is None or Jd is None)):
        sd_qdd = np.inf
    else:
        if np.any(np.abs(sJd) > 1e-8):
            fqdd = lambda sd: abs(np.diff(accbounds(sd, path_kin, path_con, calc_option=0b100))) - 0.00001 * sd
            sd_qdd = fmin(fqdd, 0, disp=0)[0]
            if path_kin.Cartesian:
                if np.any(np.abs(JisJ) < 0.0001):
                    tmp = np.full(len(JisJ), np.inf)
                    bx = Ji @ (sJd - Jd @ Ji @ sJ)
                    for i in range(len(JisJ)):
                        if abs(JisJ[i]) < 0.0001 and abs(bx[i]) > 0.0001:
                            tmp[i] = np.sqrt(abs(path_con.qddmax[i] / bx[i]))
                    tmp_min = np.min(tmp)
                    sd_qdd = min(sd_qdd, tmp_min)
            else:
                if np.any(np.abs(sJ) < 0.0001):
                    tmp = np.full(len(sJ), np.inf)
                    for i in range(len(sJ)):
                        if abs(sJ[i]) < 0.0001 and abs(sJd[i]) > 0.0001:
                            tmp[i] = np.sqrt(abs(path_con.qddmax[i] / sJd[i]))
                    tmp_min = np.min(tmp)
                    sd_qdd = min(sd_qdd, tmp_min)
        else:
            sd_qdd = np.inf

        if sd_qdd < 0:
            raise ValueError(f"Not feasible task velocity bound - Bounds due to acc: {sd_xdd} ")

    # Bounds on sd
    sd_b = np.array([sd_xdn, sd_xd, sd_xdd, sd_qd, sd_qdd])
    return sd_b


def lineIntersection(L1x1: float, L1y1: float, L1x2: float, L1y2: float, L2x1: float, L2y1: float, L2x2: float, L2y2: float) -> Tuple[float, float]:
    """
    Calculates the intersection point of two 2D lines defined by their endpoints.

    Parameters
    ----------
    L1x1, L1y1 : float
        Coordinates of the first endpoint of the first line.
    L1x2, L1y2 : float
        Coordinates of the second endpoint of the first line.
    L2x1, L2y1 : float
        Coordinates of the first endpoint of the second line.
    L2x2, L2y2 : float
        Coordinates of the second endpoint of the second line.

    Returns
    -------
    tuple
        - x (float): x-coordinate of the intersection point.
        - y (float): y-coordinate of the intersection point.

    If the lines are parallel (i.e., no intersection), the function returns NaN for both coordinates.
    """
    denom = (L1x1 - L1x2) * (L2y1 - L2y2) - (L1y1 - L1y2) * (L2x1 - L2x2)
    if denom == 0:
        return np.nan, np.nan

    x = ((L1x1 * L1y2 - L1y1 * L1x2) * (L2x1 - L2x2) - (L1x1 - L1x2) * (L2x1 * L2y2 - L2y1 * L2x2)) / denom
    y = ((L1x1 * L1y2 - L1y1 * L1x2) * (L2y1 - L2y2) - (L1y1 - L1y2) * (L2x1 * L2y2 - L2y1 * L2x2)) / denom
    return x, y


def timeopttraj(path_kin: path_kinematics, path_con: path_constraints, s0: float = 0, send: Optional[float] = None, sd0: float = 0, sdend: float = 0, tsamp: float = 0.01, plot: bool = False, sd_bounds: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates a time-optimal trajectory for bounded position, acceleration, and velocity.

    Parameters
    ----------
    path_kin : path_kinematics
        Path kinematics parameters.
    path_con : path_constraints
        Velocity and acceleration constraints in Cartesian and joint space.
    s0 : float, optional
        Path start position, by default 0.
    send : float, optional
        Path end position, by default None.
    sd0 : float, optional
        Path start velocity, by default 0.
    sdend : float, optional
        Path end velocity, by default 0.
    tsamp : float, optional
        Sample time, by default 0.01.
    plot : bool, optional
        Flag for plotting, by default False.
    sd_bounds : np.ndarray, optional
        Path velocity bounds for plot, by default None.

    Returns
    -------
    tuple
        - t (time): Time array.
        - sp (path parameter): Path parameter array.
        - sv (path velocity): Path velocity array.
        - sa (path acceleration): Path acceleration array.

    Raises
    ------
    RuntimeError
        If no feasible time-optimal trajectory can be found.
    """

    in_notebook = execution_environment() == "jupyter"
    path_s = vector(path_kin.path_s)
    if s0 is None:
        s0 = path_s[0]
    if send is None:
        send = path_s[-1]

    # Plot (s,sd) plane
    if plot and not in_notebook:
        if sd_bounds is None:
            n = len(path_kin.path_s)
            sd_bounds = np.zeros((n, 5))
            for i in range(n):
                if path_kin.path_s[i] >= s0 and path_kin.path_s[i] <= send:
                    path_kin.calc(path_kin.path_s[i])
                    sdb2 = velbounds(path_kin, path_con)
                    sd_bounds[i, :] = sdb2

        sdx = np.max(np.min(sd_bounds, axis=1))

        fig_gt = plt.figure("Generate path trajectory")
        ax1 = fig_gt.add_subplot(1, 1, 1)
        ax1.plot(path_kin.path_s, sd_bounds, "-")
        ln_f = ax1.plot(0, 0, "-", color="#00FF00")
        ln_b = ax1.plot(0, 0, "b-")
        mr_f = ax1.plot(0, 0, "kx")
        mr_f0 = ax1.plot(0, 0, "k.")
        plt.grid(True)
        plt.xlabel("$s$", fontsize=14, fontweight="bold", style="italic")
        plt.ylabel("$\\dot s$", fontsize=14, fontweight="bold", style="italic")
        plt.xlim([s0, send])
        plt.ylim([0, 1.2 * sdx])
        plt.show(block=False)

    sp = np.array([])
    sv = np.array([])
    sa = np.array([])
    ts = np.array([])

    s = s0
    sd = sd0
    tsamp_back = tsamp / 4
    tsamp_search = tsamp / 10

    while s < send:
        # Forward integration
        path_kin.calc(s0)
        sdd_b = accbounds(sd0, path_kin, path_con)
        sdd = sdd_b[0]
        s = s0 + sd0 * tsamp
        if s >= send:
            break
        sd = sd0 + sdd * tsamp
        # Check if sd in bounds and slow down if necessary
        path_kin.calc(s)
        sd_b = velbounds(path_kin, path_con)
        idx = np.argmin(sd_b)
        sd_m = sd_b[idx]
        if sd_m <= sd:  # slow down if necessary (sd decreased to be on boundary)
            sd = sd_m
            s = s0 + sd * tsamp
            sdd = (sd - sd0) / tsamp
        if sd < 0:  # if stopped then no solution exists
            raise RuntimeError("Trajectory time optimization: no solution found")

        # Check if state is feasible
        if (sdd <= sdd_b[0]) and (sdd >= sdd_b[1]):
            # save forward path
            sp = np.append(sp, s0)
            sv = np.append(sv, sd0)
            sa = np.append(sa, sdd)
            ts = np.append(ts, tsamp)
            # make current state last valid point on forward point (s0, sd0)
            s0 = s
            sd0 = sd
            if plot and not in_notebook:
                ln_f[0].remove()
                ln_f = ax1.plot(sp, sv, "-", color="#00FF00")
                mr_f[0].remove()
                mr_f = ax1.plot(s, sd, "kx")
                mr_f0[0].remove()
                mr_f0 = ax1.plot(s0, sd0, "k.")
                plt.pause(0.01)

        else:
            cross_forward = False
            spb = np.array([send])
            loop_count = 0
            # Find next breakpoint for backward integration
            while not cross_forward:
                s1 = s
                sd1 = sd
                sp_s = np.array([sp[-1], s0, s])
                sv_s = np.array([sv[-1], sd0, sd])
                path_kin.calc(s)
                sdd_b = accbounds(sd, path_kin, path_con)
                while (sdd > sdd_b[1]) or (sdd < sdd_b[0]):  # Not admisable path
                    s1 = s
                    if spb[-1] == s1:  # same initial state as in previous loop execution
                        loop_count += 1
                    else:
                        loop_count = 0
                    sd1 = sd
                    s = s1 + sd1 * tsamp_search
                    if s >= send:
                        break

                    path_kin.calc(s)
                    sd_b = velbounds(path_kin, path_con)
                    idx = np.argmin(sd_b)
                    sd = sd_b[idx]
                    if sd1 < sd / 100:
                        raise RuntimeError("Trajectory time optimization: no solution found because path velocity is almost zero")

                    if plot and not in_notebook:
                        mr_f[0].remove()
                        mr_f = ax1.plot(s, sd, "kx")
                        plt.pause(0.01)

                    sdd = (sd - sd1) / tsamp_search
                    sdd_b = accbounds(sd, path_kin, path_con)
                    sp_s = np.append(sp_s, s)
                    sv_s = np.append(sv_s, sd)
                    if idx in [2, 4]:
                        s_f = min(s + sd1 * tsamp_search, path_kin.path_s[-1])
                        path_kin.calc(s_f)
                        sd_b_f = velbounds(path_kin, path_con)
                        idx = np.argmin(sd_b_f)
                        sd_f = sd_b_f[idx]
                        if sd_f > sd:
                            sdd_f = (sd_f - sd) / tsamp_search
                            if sdd > sdd_b[1] or sdd_f < sdd_b[0]:
                                while sdd > sdd_b[1] or sdd_f < sdd_b[0]:
                                    sfac = 1 - (loop_count + 1) / 100
                                    sd = sd * sfac
                                    sp_s = np.append(sp_s, s)
                                    sv_s = np.append(sv_s, sd)
                                    sdd = (sd - sd1) / tsamp_search
                                    sdd_b = accbounds(sd, path_kin, path_con)
                                    sdd_f = (sd_f - sd) / tsamp_search
                            elif loop_count > 0:
                                sfac = 1 - (loop_count) / 100
                                sd = sd * sfac
                                sp_s = np.append(sp_s, s)
                                sv_s = np.append(sv_s, sd)
                            s = s1
                            break
                    elif idx in [1, 3] and (sdd > sdd_b[1]) and (sdd < sdd_b[0]):  # reached feasible sd boundary
                        sfac = 1 - (loop_count + 1) / 100
                        sd = sd * sfac
                        sp_s = np.append(sp_s, s)
                        sv_s = np.append(sv_s, sd)
                        s = s1
                        break
                if s1 >= send:  # end of path reached
                    break

                if sp[-2] == sp[-1]:
                    sp = sp[:-2]
                    sv = sv[:-2]
                    sa = sa[:-2]
                    ts = ts[:-2]

                # (s1,sd1) is breakpoint
                if s > path_kin.path_s[-1]:
                    s = path_kin.path_s[-1].copy()
                s1 = s
                sd1 = sd
                spb = np.array([])
                svb = np.array([])
                sab = np.array([])
                tsb = np.array([])

                go_back = True
                # Backward integration
                while go_back:
                    # save backward path
                    spb = np.insert(spb, 0, s)
                    svb = np.insert(svb, 0, sd)
                    sab = np.insert(sab, 0, sdd)
                    tsb = np.insert(tsb, 0, tsamp_back)

                    if plot and not in_notebook:
                        ln_b[0].remove()
                        ln_b = ax1.plot(spb, svb, "b")
                        plt.pause(0.01)

                    path_kin.calc(s)
                    sdd_b = accbounds(sd, path_kin, path_con)
                    sdd = sdd_b[1]
                    sd = sd - sdd * tsamp_back
                    s = s - sd * tsamp_back
                    if sd < 0:  # if stopped then no solution exists
                        raise RuntimeError("Trajectory time optimization: no solution found")

                    # check if above forward  or search path
                    k_s = np.where(np.array(sp_s) < s)[0]
                    if k_s.size > 0 and k_s[0] >= 0:
                        # check if above search path
                        path_kin.calc(s)
                        sd_b = velbounds(path_kin, path_con)
                        if sd >= np.min(sd_b):
                            go_back = False
                            s = spb[-1]
                            sd = svb[-1]
                            sdd = np.inf  # this point is invalid
                    else:
                        # check if beyond forward
                        s_i = np.where(np.array(sp) >= s)[0]
                        if s_i.size > 0:  # left of last point on forward path
                            s_i = s_i[0]
                            # Find intersection between forward and backward path
                            s3, sd3 = lineIntersection(sp[s_i - 1], sv[s_i - 1], sp[s_i], sv[s_i], spb[0], svb[0], s, sd)
                            if s3 <= sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:  # forward path is intersecting backward segment
                                s_j = np.where(np.array(sp) < s3)[0][-1]
                                cross_forward = True
                            elif s3 > sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                                s_j = s_i
                                cross_forward = True
                            elif s_i < sp.shape[0] - 1:
                                s_i += 1
                                s3, sd3 = lineIntersection(sp[s_i - 1], sv[s_i - 1], sp[s_i], sv[s_i], spb[0], svb[0], s, sd)
                                if s3 <= sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                                    s_j = np.where(np.array(sp) < s3)[0][-1]
                                    cross_forward = True
                                elif s3 > sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                                    s_j = s_i
                                    cross_forward = True
                            if not cross_forward:
                                s_i -= 1
                                s3, sd3 = lineIntersection(sp[s_i - 1], sv[s_i - 1], sp[s_i], sv[s_i], spb[0], svb[0], s, sd)
                                if s3 <= sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                                    s_j = np.where(np.array(sp) < s3)[0][-1]
                                    cross_forward = True
                                elif s3 > sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                                    s_j = s_i
                                    cross_forward = True

                        # Check is backward path is above last point on forward path
                        s_k = np.where(np.array(spb) <= sp[-1])[0]
                        if s_k.size > 1 and np.all(svb[s_k] > sv[-1]):
                            go_back = 0
                            s = spb[-1]
                            sd = svb[-1] * 0.99
                        else:
                            go_back = not cross_forward
                        s1 = s
                        sd1 = sd

                if cross_forward:
                    # cut the forward path and append backward path
                    if s_j + 1 < sp.shape[0]:
                        sp = sp[: s_j + 1]
                        sv = sv[: s_j + 1]
                        sa = sa[: s_j + 1]
                        ts = ts[: s_j + 1]

                    path_kin.calc(s3)
                    sd_b = velbounds(path_kin, path_con)
                    sdb = min(sd_b)
                    sp[-1] = s3
                    sv[-1] = min(sd3, sdb)

                    # smooth break
                    ts[-2] = (sp[-1] - sp[-2]) / sv[-2]
                    sa[-2] = (sv[-1] - sv[-2]) / ts[-2]
                    ts[-1] = (spb[0] - sp[-1]) / sv[-1]
                    sa[-1] = (svb[0] - sv[-1]) / ts[-1]

                    # new initial point
                    s0 = spb[-1]
                    sd0 = svb[-1]

                    # add backward path
                    sp = np.concatenate((sp, spb[:-1]))
                    sv = np.concatenate((sv, svb[:-1]))
                    sa = np.concatenate((sa, sab[:-1]))
                    ts = np.concatenate((ts, tsb[:-1]))

                    s = s0
                    sd = sd0

                    if plot and not in_notebook:
                        ln_f[0].remove()
                        ln_f = ax1.plot(sp, sv, "-", color="#00FF00")
                        ln_b[0].remove()
                        ln_b = ax1.plot(spb, svb, "b")
                        mr_f[0].remove()
                        mr_f = ax1.plot(s, sd, "kx")
                        mr_f0[0].remove()
                        mr_f0 = ax1.plot(s0, sd0, "k.")
                        plt.pause(0.01)

    # (s0,sd0) last valid end point on forward path
    # (s1,sd1) is end breakpoint
    if sp[-2] == sp[-1]:
        sp = sp[:-2]
        sv = sv[:-2]
        sa = sa[:-2]
        ts = ts[:-2]

    if sd < sdend:
        raise ValueError("Desired end-point velocity too high")

    spb = np.array([])
    svb = np.array([])
    sab = np.array([])
    tsb = np.array([])
    s1 = send
    sd1 = sdend
    s = s1
    sd = sd1

    # (s0,sd0) last valid end point on forward path
    # (s1,sd1) is end breakpoint

    # backward segment from end point
    cross_forward = False
    while not cross_forward:
        s1 = s
        sd1 = sd

        # Backward integration
        path_kin.calc(s)
        sdd_b = accbounds(sd, path_kin, path_con)
        sdd = sdd_b[1]
        if np.isinf(sdd):
            break
        # save backward path
        spb = np.insert(spb, 0, s)
        svb = np.insert(svb, 0, sd)
        sab = np.insert(sab, 0, sdd)
        tsb = np.insert(tsb, 0, tsamp)

        sd = sd1 - sdd * tsamp
        s = s1 - sd * tsamp
        if sd < 0:  # if stopped then no solution exists
            raise RuntimeError("Trajectory time optimization: no solution found")

        # check if beyond forward
        s_i = np.where(np.array(sp) >= s)[0]
        if s_i.size > 0:
            s_i = s_i[0]
            # Find intersection between forward and backward path
            s3, sd3 = lineIntersection(sp[s_i - 1], sv[s_i - 1], sp[s_i], sv[s_i], spb[0], svb[0], s, sd)
            if s3 <= sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                s_j = np.where(np.array(sp) < s3)[0][-1]
                cross_forward = True
            elif s3 > sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                s_j = s_i
                cross_forward = True
            elif s_i < sp.shape[0] - 2:
                s_i += 1
                s3, sd3 = lineIntersection(sp[s_i - 1], sv[s_i - 1], sp[s_i], sv[s_i], spb[0], svb[0], s, sd)
                if s3 <= sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                    s_j = np.where(np.array(sp) < s3)[0][-1]
                    cross_forward = True
                elif s3 > sp[min(s_i + 1, sp.shape[0] - 1)] and s3 >= s and s3 <= spb[0]:
                    s_j = s_i
                    cross_forward = True

    if not np.isinf(sdd):
        # cut wrong forward path
        if s_j + 1 < sp.shape[0]:
            sp = sp[: s_j + 1]
            sv = sv[: s_j + 1]
            sa = sa[: s_j + 1]
            ts = ts[: s_j + 1]

        path_kin.calc(s3)
        sd_b = velbounds(path_kin, path_con)
        sdb = min(sd_b)
        sp[-1] = s3
        sv[-1] = min(sd3, sdb)

        # smooth break
        ts[-2] = (sp[-1] - sp[-2]) / sv[-2]
        sa[-2] = (sv[-1] - sv[-2]) / ts[-2]
        ts[-1] = (spb[0] - sp[-1]) / sv[-1]
        sa[-1] = (svb[0] - sv[-1]) / ts[-1]

        # add backward path
        sp = np.concatenate((sp, spb))
        sv = np.concatenate((sv, svb))
        sa = np.concatenate((sa, sab))
        ts = np.concatenate((ts, tsb))

    # time
    # t = np.array([0] + list(np.cumsum(ts[:-1])))

    # time equidistant points
    tt = np.array([0] + list(np.cumsum(ts[:-1])))
    t = np.arange(0, tt[-1], tsamp)
    sp = interpPath(tt, sp, t)
    sv = interpPath(tt, sv, t)
    sa = interpPath(tt, sa, t)

    # if plot:
    #     ln_f[0].remove()
    #     ln_f = ax1.plot(sp, sv, "-", color="#00FF00")
    #     ln_b[0].remove()
    #     mr_f[0].remove()
    #     mr_f0[0].remove()
    #     plt.pause(0.01)

    if plot:
        if in_notebook:
            if sd_bounds is None:
                n = len(path_kin.path_s)
                sd_bounds = np.zeros((n, 5))
                for i in range(n):
                    path_kin.calc(path_kin.path_s[i])
                    sdb2 = velbounds(path_kin, path_con)
                    sd_bounds[i, :] = sdb2

            sdx = np.max(np.min(sd_bounds, axis=1))

            fig_gt = plt.figure("Generate path trajectory")
            ax1 = fig_gt.add_subplot(1, 1, 1)
            ax1.plot(path_kin.path_s, sd_bounds, "-")
            ax1.plot(sp, sv, "-", color="#00FF00")
            plt.grid(True)
            plt.xlabel("$s$", fontsize=14, fontweight="bold", style="italic")
            plt.ylabel("$\\dot s$", fontsize=14, fontweight="bold", style="italic")
            plt.xlim([path_kin.path_s[0], path_kin.path_s[-1]])
            plt.ylim([0, 1.2 * sdx])
            plt.show(block=False)
        else:
            ln_f[0].remove()
            ln_f = ax1.plot(sp, sv, "-", color="#00FF00")
            ln_b[0].remove()
            mr_f[0].remove()
            mr_f0[0].remove()
            plt.pause(0.01)

    return t, sp, sv, sa


def plot_acc_bounds(s: float, sd: float, path_kin: path_kinematics, path_con: path_constraints, tsamp: float = 0.001, fig: Optional[int] = None) -> None:
    """
    Plots max and min acceleration directions to the current s-sd plot.

    Parameters
    ----------
    s : float
        Path position.
    sd : float
        Path velocity.
    path_kin : path_kinematics
        Path kinematics parameters.
    path_con : path_constraints
        Path constraints due to velocity and acceleration.
    tsamp : float, optional
        Sample time, by default 0.001.
    fig : int, optional
        Figure number, by default None.
    """

    if fig is None:
        fig = plt.gcf()

    plt.figure(fig.number)

    path_kin.calc(s)
    sdd_b = accbounds(sd, path_kin, path_con)
    ds = sd * tsamp
    dsd1 = sdd_b[0] * tsamp
    dsd2 = sdd_b[1] * tsamp
    plt.plot([s, s + ds], [sd, sd + dsd1], "b", linewidth=1)
    plt.plot([s, s + ds], [sd, sd + dsd2], "r")
    plt.show(block=False)


def plot_path_bounds(path_kin: path_kinematics, path_con: path_constraints, s0: Optional[float] = None, send: Optional[float] = None) -> np.ndarray:
    """
    Plots path velocity bounds in the s-sd plane.

    Parameters
    ----------
    path_kin : path_kinematics
        Path kinematics parameters.
    path_con : path_constraints
        Path constraints due to velocity and acceleration.
    s0 : float, optional
        Path start position, by default None.
    send : float, optional
        Path end position, by default None.

    Returns
    -------
    np.ndarray
        Path velocity bounds.
    """
    if s0 is None:
        s0 = 0

    if send is None:
        send = path_kin.path_s[-1]

    plt.figure("Path bounds")
    plt.clf()

    n = len(path_kin.path_s)
    sd_bounds = np.zeros((n, 5))

    for i in range(n):
        if path_kin.path_s[i] >= s0 and path_kin.path_s[i] <= send:
            path_kin.calc(path_kin.path_s[i])
            sdb2 = velbounds(path_kin, path_con)
            sd_bounds[i, :] = sdb2

    sdx = np.max(np.min(sd_bounds, axis=1))
    ln_tmp = plt.plot(path_kin.path_s, sd_bounds, ".-", linewidth=1)
    plt.grid(True)
    plt.xlim([s0, send])
    plt.ylim([0, 2 * sdx])
    plt.xlabel("$s$", fontsize=14, fontweight="bold", style="italic")
    plt.ylabel("$\\dot s$", fontsize=14, fontweight="bold", style="italic")
    plt.legend(ln_tmp, ["$\\dot s_{max}^{n}$", "$\\dot s_{max}^{\\dot x}$", "$\\dot s_{max}^{\\ddot x}$", "$\\dot s_{max}^{\\dot q}$", "$\\dot s_{max}^{\\ddot q}$"], loc="best")
    plt.show(block=False)
    return sd_bounds


def timeopt_joint_traj(
    path_q: ArrayLike,
    path_con: path_constraints,
    dkin: Optional[Callable[..., Tuple[np.ndarray, np.ndarray]]] = None,
    norm_scale: Union[float, ArrayLike] = 1.0,
    s0: float = 0,
    send: Optional[float] = None,
    sd0: float = 0,
    sdend: float = 0,
    tsamp: float = 0.01,
    plot: bool = False,
    sd_bounds: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Time optimal joint trajectory generation for bounded position, acceleration, and velocity.

    Parameters
    ----------
    path_q : ArrayLike
        Path positions in joint space (n, nj).
    path_con : path_constraints
        Velocity and acceleration constraints in Cartesian and joint space.
    dkin : Callable[..., Tuple[np.ndarray, np.ndarray]], optional
        Direct kinematic function, by default None.
    norm_scale : float or list of float or numpy.ndarray, optional
        Finite, nonnegative factors ``[position, orientation]``. A scalar
        means ``[1.0, norm_scale]``. Default is 1.0; zero excludes a part.
        The combined norm is ``sqrt((sp * ||ep||)**2 + (sr * ||er||)**2)``.
    s0 : float, optional
        Path start position, by default 0.
    send : float, optional
        Path end position, by default None.
    sd0 : float, optional
        Path start velocity, by default 0.
    sdend : float, optional
        Path end velocity, by default 0.
    tsamp : float, optional
        Sample time, by default 0.01.

    Returns
    -------
    tuple
        - t (time): Time array.
        - q (joint positions): Joint position array.
        - qd (joint velocities): Joint velocity array.
        - qdd (joint accelerations): Joint acceleration array.

    Raises
    ------
    RuntimeError
        If no feasible time-optimal trajectory can be found.
    """
    path_kin = path_kinematics(path_q, dkin=dkin, Cartesian=False, norm_scale=norm_scale)
    try:
        T, sp, sv, sa = timeopttraj(path_kin, path_con, s0=s0, send=send, sd0=sd0, sdend=sdend, tsamp=tsamp, plot=plot, sd_bounds=sd_bounds)
    except RuntimeError as exc:
        raise RuntimeError("Failed to generate a time-optimal joint trajectory") from exc
    path_rq, path_rqd, path_rqdd = path_kin.s2x(sp, sv, sa)
    return T, path_rq, path_rqd, path_rqdd


def smooth_traj_start_end(xi: ArrayLike, tend: float, path_con: path_constraints, tsamp: Optional[float] = None, Cartesian: bool = True, norm_scale: Union[float, ArrayLike] = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Add acceleration-limited transitions to the start and end of a trajectory.

    The input path is initially parameterized to run for ``tend`` seconds at its
    nominal path velocity. Forward and backward integrations of the acceleration
    bounds are then used to replace the beginning and end with smooth transitions
    from and to zero path velocity. The middle portion retains the nominal timing.

    Parameters
    ----------
    xi : ArrayLike
        Sampled input path with shape ``(n, 7)`` for a Cartesian pose path or
        ``(n, m)`` for a non-Cartesian path.
    tend : float
        Nominal duration of the input path in seconds.
    path_con : path_constraints
        Velocity and acceleration constraints used to calculate the admissible
        path-acceleration bounds.
    tsamp : float, optional
        Integration step for the start and end transitions. If omitted, the
        spacing of the nominal trajectory time samples is used.
    Cartesian : bool, optional
        Interpret ``xi`` as Cartesian poses when ``True``, by default ``True``.
    norm_scale : float or list of float or numpy.ndarray, optional
        Finite, nonnegative factors ``[position, orientation]``. A scalar
        means ``[1.0, norm_scale]``. Default is 1.0; zero excludes a part.
        The combined norm is ``sqrt((sp * ||ep||)**2 + (sr * ||er||)**2)``.

    Returns
    -------
    tti : np.ndarray
        Time samples of the smoothed trajectory in seconds.
    xti : np.ndarray
        Smoothed trajectory samples evaluated at ``tti``.

    Raises
    ------
    ValueError
        If the input path, norm_scale, or a path coordinate generated during
        integration is invalid.
    RuntimeError
        If the requested nominal trajectory velocity cannot be reached within
        the configured acceleration limits, or if the acceleration and
        deceleration transitions overlap so that no feasible middle segment
        remains.
    """
    path_kin = path_kinematics(xi, Cartesian=Cartesian, norm_scale=norm_scale)
    ti = path_kin.path_s / path_kin.path_s[-1] * tend
    if Cartesian:
        vi = gradientCartesianPath(xi, ti)
    else:
        vi = gradientPath(xi, ti)

    sdi = []
    for s, v in zip(path_kin.path_s, vi):
        path_kin.calc(s)
        sd = v @ np.linalg.pinv(np.atleast_2d(path_kin.sJ))
        sdi.append(sd)
    sdi = np.array(sdi)

    if tsamp is None:
        tsamp = ti[1] - ti[0]

    sp1 = np.array([])
    sv1 = np.array([])
    xs1 = np.empty((0, xi.shape[1]))
    ts1 = np.array([])

    s0 = 0
    sd0 = 0
    sd_ref = np.inf
    sd = sd0
    t = 0
    while sd < sd_ref:
        # Forward integration
        path_kin.calc(s0)
        sdd_b = accbounds(sd0, path_kin, path_con)
        sdd = sdd_b[0]
        s = s0 + sd0 * tsamp
        sd = sd0 + sdd * tsamp
        sp1 = np.append(sp1, s0)
        sv1 = np.append(sv1, sd0)
        xs1 = np.vstack((xs1, path_kin.x))
        ts1 = np.append(ts1, t)
        s0 = s
        sd0 = sd
        t = t + tsamp
        idx1 = np.argmin(np.abs(path_kin.path_s - s))
        sdi = vi @ np.linalg.pinv(np.atleast_2d(path_kin.sJ))
        sd_ref = sdi[idx1]

    if idx1 > ti.shape[0] // 2:
        raise RuntimeError("Trajectory time optimization: no solution found because desired trajectory velocity is out of limits")
    sp1 = np.array(sp1)
    ts1 = np.array(ts1)
    xs1 = np.array(xs1)
    dt1 = (path_kin.path_s[idx1] - sp1[-1]) / sv1[-1]

    sp2 = np.array([])
    sv2 = np.array([])
    xs2 = np.empty((0, 7))
    ts2 = np.array([])

    s0 = path_kin.path_s[-1]
    sd0 = 0
    sd_ref = np.inf
    sd = sd0
    t = 0
    while sd < sd_ref:
        # Backward integration
        path_kin.calc(s0)
        sdd_b = accbounds(sd0, path_kin, path_con)
        sdd = sdd_b[1]
        s = s0 - sd0 * tsamp
        sd = sd0 - sdd * tsamp
        sp2 = np.append(sp2, s0)
        sv2 = np.append(sv2, sd0)
        xs2 = np.vstack((xs2, path_kin.x))
        ts2 = np.append(ts2, t)
        s0 = s
        sd0 = sd
        t = t + tsamp
        idx2 = np.argmin(np.abs(path_kin.path_s - s))
        sdi = vi @ np.linalg.pinv(np.atleast_2d(path_kin.sJ))
        sd_ref = sdi[idx2]
    if idx2 <= idx1:
        raise RuntimeError("Trajectory time optimization: no solution found because desired trajectory velocity is out of limits")
    sp2 = np.array(sp2)
    ts2 = np.array(ts2)
    xs2 = np.array(xs2)
    dt2 = (sp2[-1] - path_kin.path_s[idx2]) / sv2[-1]

    tt = np.concatenate((ts1, ti[idx1 : idx2 + 1] + ts1[-1] + dt1 - ti[idx1]))
    tt = np.concatenate((tt[:], ts2 + tt[-1] + dt2))
    xt = np.vstack((xs1, xi[idx1 : idx2 + 1], xs2[::-1]))

    tti = np.arange(0, tt[-1], 0.01)
    xti = interpCartesianPath(tt, xt, tti)

    return tti, xti


class _ToppraTaskSpaceConstraint(ta_constraint.LinearConstraint):
    """
    TOPPRA task-space velocity and acceleration constraints for a
    joint-space geometric path q(s).

    For a joint path q(s):

        qd  = q_s * sd
        qdd = q_s * sdd + q_ss * sd**2

    and task-space motion:

        xd  = J(q) @ q_s * sd

        xdd = A(s) * sdd + B(s) * sd**2

    where

        A(s) = J(q) @ q_s

        B(s) = J(q) @ q_ss + dJ/ds @ q_s

    TOPPRA variables are

        u = sdd
        x = sd**2

    therefore:

        xdd = A(s) * u + B(s) * x

    is a linear second-order constraint.

    Parameters
    ----------
    dkin : callable
        Robot forward/differential kinematics function:

            x, J = dkin(q)

        Only J is used.

    path_con : path_constraints
        RBS path constraints.

    norm_scale : float or array-like, optional
        RBS SE(3) norm scaling. Scalar means [1, norm_scale].
        Default is (1, 1).

    jacobian_ds : float, optional
        Increment used for numerical calculation of dJ/ds.
        Default is 1e-3.

    discretization_scheme : toppra.constraint.DiscretizationType
        Constraint discretization scheme.
    """

    def __init__(self, dkin, path_con, norm_scale=(1.0, 1.0), jacobian_ds=1e-3, discretization_scheme=None):

        super().__init__()

        if dkin is None:
            raise ValueError("dkin must be provided when task-space constraints are used")

        if jacobian_ds <= 0:
            raise ValueError("jacobian_ds must be positive")

        self.dkin = dkin
        self.path_con = path_con
        self.jacobian_ds = float(jacobian_ds)

        # ------------------------------------------------------
        # SE(3) norm_scale
        #
        # RBS xerrnorm:
        #
        # sqrt(
        #     norm_scale[0]**2 * ||v_linear||^2 +
        #     norm_scale[1]**2 * ||v_angular||^2
        # )
        # ------------------------------------------------------
        if np.isscalar(norm_scale):
            self.norm_scale = np.array([1.0, float(norm_scale)])
        else:
            self.norm_scale = np.asarray(norm_scale, dtype=float)
        if self.norm_scale.shape != (2,):
            raise ValueError(f"norm_scale must be scalar or have shape (2,), " f"got {self.norm_scale.shape}")
        if np.any(self.norm_scale < 0):
            raise ValueError("norm_scale factors must be non-negative")
        if discretization_scheme is None:
            discretization_scheme = ta_constraint.DiscretizationType.Interpolation
        self.set_discretization_type(discretization_scheme)
        # F and g do not depend on path position.
        self.identical = True

    def _jacobian(self, q):
        """
        Evaluate robot Jacobian.
        """
        _, J = self.dkin(q)
        J = np.asarray(J, dtype=float)
        if J.ndim != 2:
            raise ValueError(f"dkin must return a 2D Jacobian, got {J.shape}")
        return J

    def _jacobian_derivative(self, path, s):
        """
        Numerically calculate dJ/ds.

        Central differences are used whenever possible,
        otherwise forward/backward differences.
        """
        s_start = float(path.path_interval[0])
        s_end = float(path.path_interval[1])
        h = self.jacobian_ds
        if s - h >= s_start and s + h <= s_end:
            qm = path(s - h)
            qp = path(s + h)
            Jm = self._jacobian(qm)
            Jp = self._jacobian(qp)
            return (Jp - Jm) / (2.0 * h)
        elif s + h <= s_end:
            q = path(s)
            qp = path(s + h)
            J = self._jacobian(q)
            Jp = self._jacobian(qp)
            return (Jp - J) / h
        elif s - h >= s_start:
            qm = path(s - h)
            q = path(s)
            Jm = self._jacobian(qm)
            J = self._jacobian(q)
            return (J - Jm) / h
        else:
            q = path(s)
            J = self._jacobian(q)
            return np.zeros_like(J)

    def _validate_task_dimension(self, nx):
        """
        Validate dimensions of task-space constraints.
        """
        if self.path_con.xdmax is not None:
            xdmax = np.asarray(self.path_con.xdmax, dtype=float)
            if xdmax.shape != (nx,):
                raise ValueError(f"xdmax must have shape ({nx},), " f"got {xdmax.shape}")
            if np.any(xdmax <= 0):
                raise ValueError("All xdmax values must be positive")
        if self.path_con.xddmax is not None:
            xddmax = np.asarray(self.path_con.xddmax, dtype=float)
            if xddmax.shape != (nx,):
                raise ValueError(f"xddmax must have shape ({nx},), " f"got {xddmax.shape}")
            if np.any(xddmax <= 0):
                raise ValueError("All xddmax values must be positive")
        if self.path_con.xdnmax is not None:
            if self.path_con.xdnmax <= 0:
                raise ValueError("xdnmax must be positive")
            if nx != 6:
                raise ValueError("xdnmax currently requires a 6D task-space " "Jacobian")
        if self.path_con.xddnmax is not None:
            if self.path_con.xddnmax <= 0:
                raise ValueError("xddnmax must be positive")
            if nx != 6:
                raise ValueError("xddnmax currently requires a 6D task-space " "Jacobian")

    def _task_norm(self, x):
        """
        RBS-compatible weighted task-space norm.

        Equivalent to xerrnorm(x, self.scale), but implemented
        locally to avoid dependency from the TOPPRA constraint.
        """
        x = np.asarray(x, dtype=float)
        if x.shape != (6,):
            raise ValueError(f"Task-space vector must have shape (6,), " f"got {x.shape}")
        return np.sqrt(self.norm_scale[0] ** 2 * np.dot(x[:3], x[:3]) + self.norm_scale[1] ** 2 * np.dot(x[3:], x[3:]))

    def _acceleration_polytope(self, nx):
        """
        Construct

            F @ xdd <= g

        for component-wise and norm task acceleration constraints.

        Component constraint:

            |xdd_i| <= xddmax_i

        is represented exactly.

        Norm constraint:

            xerrnorm(xdd, scale) <= xddnmax

        is represented conservatively by

            ||D @ xdd||_1 <= xddnmax

        where

            D = diag(
                scale[0],
                scale[0],
                scale[0],
                scale[1],
                scale[1],
                scale[1]
            ).

        Since

            ||z||_2 <= ||z||_1,

        this guarantees that the original weighted L2 limit is
        satisfied.
        """
        F_list = []
        g_list = []

        # ------------------------------------------------------
        # Component-wise acceleration
        # ------------------------------------------------------
        if self.path_con.xddmax is not None:

            xddmax = np.asarray(self.path_con.xddmax, dtype=float)
            F_list.append(np.eye(nx))
            g_list.append(xddmax)
            F_list.append(-np.eye(nx))
            g_list.append(xddmax)

        # ------------------------------------------------------
        # Acceleration norm
        # ------------------------------------------------------
        if self.path_con.xddnmax is not None:
            if nx != 6:
                raise ValueError("xddnmax requires a 6D task-space Jacobian")

            # Weighted Euclidean norm:
            #
            # ||D xdd||_2
            D = np.diag(np.array([self.norm_scale[0], self.norm_scale[0], self.norm_scale[0], self.norm_scale[1], self.norm_scale[1], self.norm_scale[1]]))

            # ||z||_1 <= r can be written as
            #
            # sign.T @ z <= r
            #
            # for every combination of signs.
            #
            # For 6 dimensions -> 2^6 = 64 constraints.
            signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=6)), dtype=float)
            F_norm = signs @ D
            g_norm = np.full(F_norm.shape[0], float(self.path_con.xddnmax))
            F_list.append(F_norm)
            g_list.append(g_norm)

        if len(F_list) == 0:
            return None, None

        F = np.vstack(F_list)
        g = np.concatenate(g_list)
        return F, g

    def compute_constraint_params(self, path, gridpoints, *args, **kwargs):
        """
        Calculate TOPPRA linear constraint parameters.
        """
        gridpoints = np.asarray(gridpoints, dtype=float)
        n = len(gridpoints)

        # ------------------------------------------------------
        # Joint path derivatives
        # ------------------------------------------------------
        q = np.asarray(path(gridpoints), dtype=float).reshape((n, path.dof))
        qs = np.asarray(path(gridpoints, order=1), dtype=float).reshape((n, path.dof))
        qss = np.asarray(path(gridpoints, order=2), dtype=float).reshape((n, path.dof))

        # ------------------------------------------------------
        # Determine task dimension
        # ------------------------------------------------------
        J0 = self._jacobian(q[0])
        if J0.shape[1] != path.dof:
            raise ValueError("Jacobian dimension is incompatible with path: " f"J={J0.shape}, path dof={path.dof}")
        nx = J0.shape[0]
        self._validate_task_dimension(nx)

        # ------------------------------------------------------
        # a, b in:
        #
        # xdd = a * sdd + b * sd^2
        # ------------------------------------------------------
        a = np.zeros((n, nx))
        b = np.zeros((n, nx))

        # Velocity bound on
        #
        # x = sd^2
        xbound = np.zeros((n, 2))
        xbound[:, 0] = 0.0
        xbound[:, 1] = np.inf
        eps = 1e-12

        # ------------------------------------------------------
        # Evaluate along path
        # ------------------------------------------------------
        for i, s in enumerate(gridpoints):
            J = self._jacobian(q[i])
            if J.shape != J0.shape:
                raise ValueError("Jacobian shape changes along path: " f"{J.shape} != {J0.shape}")
            dJds = self._jacobian_derivative(path, float(s))

            # Task velocity:
            #
            # xd = As * sd
            As = J @ qs[i]

            # Task acceleration:
            #
            # xdd =
            #
            #   As * sdd
            #   +
            #   (J qss + J_s qs) sd^2
            Bs = J @ qss[i] + dJds @ qs[i]
            a[i] = As
            b[i] = Bs

            # ==================================================
            # Component task velocity
            # ==================================================
            if self.path_con.xdmax is not None:
                xdmax = np.asarray(self.path_con.xdmax, dtype=float)
                mask = np.abs(As) > eps

                if np.any(mask):
                    sdmax = np.min(xdmax[mask] / np.abs(As[mask]))
                    xbound[i, 1] = min(xbound[i, 1], sdmax**2)

            # ==================================================
            # Task velocity norm
            # ==================================================
            if self.path_con.xdnmax is not None:
                An = self._task_norm(As)
                if An > eps:
                    sdmax = float(self.path_con.xdnmax) / An
                    xbound[i, 1] = min(xbound[i, 1], sdmax**2)

        # ------------------------------------------------------
        # Task acceleration polytope
        # ------------------------------------------------------
        F, g = self._acceleration_polytope(nx)
        if F is None:
            # Only task velocity constraints are present.
            a_out = None
            b_out = None
            c_out = None
        else:
            a_out = a
            b_out = b
            c_out = np.zeros_like(a)

        # ------------------------------------------------------
        # Collocation / interpolation
        # ------------------------------------------------------
        if self.discretization_type == ta_constraint.DiscretizationType.Collocation:
            return (a_out, b_out, c_out, F, g, None, xbound)  # ubound

        elif self.discretization_type == ta_constraint.DiscretizationType.Interpolation:
            a_intp, b_intp, c_intp, F_intp, g_intp, xbound_intp, ubound_intp = ta_constraint.canlinear_colloc_to_interpolate(a_out, b_out, c_out, F, g, xbound, None, gridpoints, identical=True)
            return a_intp, b_intp, c_intp, F_intp, g_intp, ubound_intp, xbound_intp
        else:
            raise NotImplementedError("Unsupported TOPPRA discretization scheme")


def timeopt_joint_traj_toppra(
    path_q: ArrayLike,
    path_con: path_constraints,
    dkin: Optional[Callable[..., Tuple[np.ndarray, np.ndarray]]] = None,
    norm_scale: Union[float, Sequence[float]] = (1.0, 1.0),
    s0: float = 0,
    send: Optional[float] = None,
    sd0: float = 0,
    sdend: float = 0,
    tsamp: float = 0.01,
    gridpoints: Optional[ArrayLike] = None,
    solver_wrapper: Optional[str] = None,
    jacobian_ds: float = 0.001,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a time-optimal joint-space trajectory using TOPP-RA.

    Both joint-space and task-space velocity and acceleration
    constraints can be imposed.

    Supported constraints
    ---------------------
    path_con.qdmax
        Maximum joint velocity.

    path_con.qddmax
        Maximum joint acceleration.

    path_con.xdmax
        Maximum component-wise task-space velocity.

    path_con.xddmax
        Maximum component-wise task-space acceleration.

    path_con.xdnmax
        Maximum weighted task-space velocity norm.

    path_con.xddnmax
        Maximum weighted task-space acceleration norm.

        This constraint is implemented using a conservative
        polyhedral L1 approximation of the weighted Euclidean norm.

    Parameters
    ----------
    path_q : ArrayLike
        Joint-space geometric path with shape (n, nj).

    path_con : path_constraints
        RBS path constraints.

    dkin : callable, optional
        Robot direct/differential kinematics function:

            x, J = dkin(q)

        Required if any task-space constraint is used.

    norm_scale : float or sequence of float, optional
        Position/orientation scale factors used for xdnmax and
        xddnmax.

        Scalar value means:

            norm_scale = [1, norm_scale]

        Default is (1, 1).

    s0 : float, optional
        Initial path coordinate. Default is 0.

    send : float, optional
        Final path coordinate. Default is the end of the path.

    sd0 : float, optional
        Initial path velocity ds/dt. Default is 0.

    sdend : float, optional
        Final path velocity ds/dt. Default is 0.

    tsamp : float, optional
        Sampling period of returned trajectory. Default is 0.01 s.

    gridpoints : ArrayLike, optional
        TOPPRA discretization grid.  If None, TOPPRA automatically creates the grid.
        Values are relative to the selected path segment, i.e. range from 0 to send-s0.

    solver_wrapper : str, optional
        TOPPRA solver wrapper. None lets TOPPRA select the default solver.

    jacobian_ds : float, optional
        Path-coordinate step used for numerical calculation of dJ/ds. Default is 0.001.

    Returns
    -------
    T : np.ndarray
        Time samples with shape (nt,).

    q : np.ndarray
        Joint positions with shape (nt, nj).

    qd : np.ndarray
        Joint velocities with shape (nt, nj).

    qdd : np.ndarray
        Joint accelerations with shape (nt, nj).

    Raises
    ------
    ValueError
        Invalid path or constraints.

    RuntimeError
        TOPPRA cannot find a feasible trajectory.

    ImportError
        TOPPRA is not installed.
    """

    # ==========================================================
    # TOPPRA availability
    # ==========================================================
    if ta is None:
        raise ImportError("TOPPRA is required for " "timeopt_joint_traj_toppra(). " "Install it with:\n\n" "    pip install toppra")

    # ==========================================================
    # Check path
    # ==========================================================
    path_q = np.asarray(path_q, dtype=float)
    if path_q.ndim != 2:
        raise ValueError(f"path_q must have shape (n, nj), " f"got {path_q.shape}")
    if path_q.shape[0] < 2:
        raise ValueError("path_q must contain at least two samples")
    if not np.all(np.isfinite(path_q)):
        raise ValueError("path_q must contain only finite values")
    nj = path_q.shape[1]
    if tsamp <= 0:
        raise ValueError("tsamp must be positive")
    if jacobian_ds <= 0:
        raise ValueError("jacobian_ds must be positive")

    # ==========================================================
    # Path parametrization
    #
    # Keep the same parametrization convention as RBS:
    # joint-space cumulative path length.
    # ==========================================================
    path_s = pathlen(path_q, Cartesian=False)
    path_s = np.asarray(path_s, dtype=float)
    if np.any(np.diff(path_s) <= 0):
        raise ValueError("Consecutive path points must be different")

    # ==========================================================
    # Requested path interval
    # ==========================================================
    if s0 is None:
        s0 = path_s[0]
    if send is None:
        send = path_s[-1]
    s0 = float(s0)
    send = float(send)
    if s0 < path_s[0]:
        raise ValueError(f"s0={s0} is below path start " f"{path_s[0]}")
    if send > path_s[-1]:
        raise ValueError(f"send={send} is above path end " f"{path_s[-1]}")
    if send <= s0:
        raise ValueError("send must be greater than s0")
    if sd0 < 0:
        raise ValueError("sd0 must be non-negative")
    if sdend < 0:
        raise ValueError("sdend must be non-negative")

    # ==========================================================
    # Extract selected path segment
    # ==========================================================
    q_spline = CubicSpline(path_s, path_q, axis=0)
    mask = (path_s > s0) & (path_s < send)
    segment_s = np.concatenate((np.array([s0]), path_s[mask], np.array([send])))
    segment_q = q_spline(segment_s)

    # Shift TOPPRA parameter so that it starts at zero.
    #
    # Derivatives are unchanged because this is only translation
    # of the path coordinate.
    segment_s = segment_s - s0
    path_length = segment_s[-1]
    if path_length <= 0:
        raise ValueError("Selected path segment has zero length")

    # ==========================================================
    # TOPPRA geometric path
    # ==========================================================
    toppra_path = ta.SplineInterpolator(segment_s, segment_q)
    constraints = []

    # ==========================================================
    # Joint velocity limits
    # ==========================================================
    if path_con.qdmax is not None:
        qdmax = np.asarray(path_con.qdmax, dtype=float)
        if qdmax.shape != (nj,):
            raise ValueError(f"qdmax must have shape ({nj},), " f"got {qdmax.shape}")
        if np.any(qdmax <= 0):
            raise ValueError("All qdmax values must be positive")
        if not np.all(np.isfinite(qdmax)):
            raise ValueError("qdmax must contain finite values")
        qd_lim = np.column_stack((-qdmax, qdmax))
        constraints.append(ta_constraint.JointVelocityConstraint(qd_lim))

    # ==========================================================
    # Joint acceleration limits
    # ==========================================================
    if path_con.qddmax is not None:
        qddmax = np.asarray(path_con.qddmax, dtype=float)
        if qddmax.shape != (nj,):
            raise ValueError(f"qddmax must have shape ({nj},), " f"got {qddmax.shape}")
        if np.any(qddmax <= 0):
            raise ValueError("All qddmax values must be positive")
        if not np.all(np.isfinite(qddmax)):
            raise ValueError("qddmax must contain finite values")
        qdd_lim = np.column_stack((-qddmax, qddmax))
        constraints.append(ta_constraint.JointAccelerationConstraint(qdd_lim, discretization_scheme=(ta_constraint.DiscretizationType.Interpolation)))

    # ==========================================================
    # Task-space constraints
    # ==========================================================
    use_task_constraints = any(value is not None for value in (path_con.xdmax, path_con.xddmax, path_con.xdnmax, path_con.xddnmax))

    if use_task_constraints:
        if dkin is None:
            raise ValueError("dkin must be provided when using " "task-space constraints")
        task_constraint = _ToppraTaskSpaceConstraint(dkin=dkin, path_con=path_con, norm_scale=norm_scale, jacobian_ds=jacobian_ds, discretization_scheme=(ta_constraint.DiscretizationType.Interpolation))
        constraints.append(task_constraint)

    # ==========================================================
    # At least one constraint is required
    # ==========================================================
    if len(constraints) == 0:
        raise ValueError("No trajectory constraints are defined")

    # ==========================================================
    # TOPPRA grid
    # ==========================================================
    if gridpoints is not None:
        gridpoints = np.asarray(gridpoints, dtype=float)
        if gridpoints.ndim != 1:
            raise ValueError("gridpoints must be a 1D array")
        if len(gridpoints) < 2:
            raise ValueError("gridpoints must contain at least two points")
        if not np.all(np.isfinite(gridpoints)):
            raise ValueError("gridpoints must contain finite values")
        if np.any(np.diff(gridpoints) <= 0):
            raise ValueError("gridpoints must be strictly increasing")
        if not np.isclose(gridpoints[0], 0.0):
            raise ValueError("gridpoints must start at 0")
        if not np.isclose(gridpoints[-1], path_length):
            raise ValueError("gridpoints must end at " f"{path_length}")

    # ==========================================================
    # Create TOPPRA problem
    # ==========================================================

    toppra_instance = ta_algorithm.TOPPRA(constraints, toppra_path, gridpoints=gridpoints, solver_wrapper=solver_wrapper)

    # ==========================================================
    # Calculate trajectory
    # ==========================================================

    traj = toppra_instance.compute_trajectory(sd_start=float(sd0), sd_end=float(sdend))
    if traj is None:
        try:
            code = toppra_instance.problem_data.return_code
        except Exception:
            code = None
        if code is None:
            raise RuntimeError("TOPPRA failed to generate a feasible " "trajectory")
        raise RuntimeError("TOPPRA failed to generate a feasible " f"trajectory: {code}")

    # ==========================================================
    # Sample result
    # ==========================================================
    duration = float(traj.duration)
    if not np.isfinite(duration):
        raise RuntimeError("TOPPRA returned an invalid trajectory duration")
    if duration <= 0:
        raise RuntimeError(f"Invalid TOPPRA trajectory duration: {duration}")
    T = np.arange(0.0, duration, tsamp)
    # Always include exact final sample.
    if T.size == 0 or not np.isclose(T[-1], duration):
        T = np.append(T, duration)

    # ==========================================================
    # TOPPRA trajectory directly evaluates
    #
    # q(t), qd(t), qdd(t)
    # ==========================================================

    q = np.asarray(traj(T), dtype=float)
    qd = np.asarray(traj(T, order=1), dtype=float)
    qdd = np.asarray(traj(T, order=2), dtype=float)
    return T, q, qd, qdd
