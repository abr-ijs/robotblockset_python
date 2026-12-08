"""Transformation representation utilities.

Utilities for converting spatial and related variables between different
representations. RPY vectors are ordered [roll, pitch, yaw] and describe
extrinsic rotations about the fixed x-y-z axes using
R = Rz(yaw) @ Ry(pitch) @ Rx(roll).

Copyright (c) 2024- Jozef Stefan Institute

Authors: Leon Zlajpah.
"""

import numpy as np
from typing import Optional, Tuple, Union
from scipy.linalg import eigh
import quaternionic as Quaternion

from robotblockset.tools import _eps, rbs_type, check_shape, isscalar, isvector, vector, ismatrix, ismatrixarray, isskewsymmetric, matrix, isquaternion, normalize, vecnormalize, getunit
from robotblockset.rbs_typing import (
    ArrayLike,
    EulerAnglesType,
    HomogeneousMatricesType,
    HomogeneousMatrixType,
    Pose3DType,
    Poses3DType,
    QuaternionObjectArrayType,
    QuaternionType,
    QuaternionsType,
    RotationMatricesType,
    RotationMatrixType,
    TwistType,
    Vector3DType,
    Vectors3DType,
)


def map_pose(
    x: Optional[ArrayLike] = None,
    T: Optional[ArrayLike] = None,
    pa: Optional[ArrayLike] = None,
    pRPY: Optional[ArrayLike] = None,
    Q: Optional[ArrayLike] = None,
    R: Optional[ArrayLike] = None,
    A: Optional[ArrayLike] = None,
    p: Optional[ArrayLike] = None,
    RPY: Optional[ArrayLike] = None,
    p2d: Optional[ArrayLike] = None,
    out: str = "x",
    unit: str = "rad",
    ZXZ: Optional[ArrayLike] = None,
) -> Union[np.ndarray, np.number, Tuple[Vectors3DType, RotationMatricesType]]:
    """Convert spatial representations using position and scalar-first quaternions.

    Parameters
    ----------
    x : ArrayLike, optional
        Pose ``[px, py, pz, qw, qx, qy, qz]``, shape ``(7,)`` or ``(n, 7)``.
    T : ArrayLike, optional
        Homogeneous pose, shape ``(4, 4)`` or ``(n, 4, 4)``.
    pa : ArrayLike, optional
        Position followed by a rotation vector, shape ``(6,)`` or ``(n, 6)``.
        The rotation vector is a unit axis multiplied by an angle in radians.
    pRPY : ArrayLike, optional
        Position followed by ``[roll, pitch, yaw]``, shape ``(6,)`` or ``(n, 6)``.
    Q : ArrayLike, optional
        Quaternion ``[qw, qx, qy, qz]``, shape ``(4,)`` or ``(n, 4)``.
    R : ArrayLike, optional
        Rotation matrix, shape ``(3, 3)`` or ``(n, 3, 3)``.
    A : ArrayLike, optional
        Rotation vector, shape ``(3,)`` or ``(n, 3)``, in radians.
        Alternatively, a single ``[ax, ay, az, angle]`` vector with shape
        ``(4,)``; its axis is normalized and its angle is in radians.
        The four-component form does not support batches.
    p : ArrayLike, optional
        Position, shape ``(3,)`` or ``(n, 3)``.
    RPY : ArrayLike, optional
        Euler angles ``[roll, pitch, yaw]``, shape ``(..., 3)``.
    p2d : ArrayLike, optional
        Planar pose ``[x, y, theta]``, shape ``(3,)`` or ``(n, 3)``.
        The z position is zero and theta is a rotation about z in radians.
    out : str, optional
        Case-sensitive output selector, default ``"x"``:

        - ``"x"`` or ``"Pose"``: position followed by quaternion.
        - ``"T"`` or ``"TransformationMatrix"``: homogeneous matrix.
        - ``"pa"``: position followed by a three-component rotation vector.
        - ``"pR"``: tuple ``(p, R)``.
        - ``"pRPY"``: position followed by ``[roll, pitch, yaw]``.
        - ``"Q"`` or ``"Quaternion"``: scalar-first quaternion.
        - ``"R"`` or ``"RotationMatrix"``: rotation matrix.
        - ``"RPY"``: Euler angles ``[roll, pitch, yaw]``.
        - ``"ZXZ"``: ZXZ Euler angles ``[a, b, c]``.
        - ``"A"`` or ``"Axis/Angle"``: three-component rotation vector.
        - ``"p"`` or ``"Position"``: position.
        - ``"2d"``: x and y position plus z component of orientation error.
        - ``"XY"``: x and y position.
        - ``"Angle"`` or ``"theta"``: z component of orientation error.
    unit : {"rad", "deg"}, optional
        Unit of the RPY, ZXZ, and pRPY inputs only; default ``"rad"``.
        A, pa, and p2d inputs and all angular outputs use radians.
    ZXZ : ArrayLike, optional
        ZXZ Euler angles ``[a, b, c]``, shape ``(..., 3)``.

    Returns
    -------
    numpy.ndarray or numpy.number or tuple
        Requested representation. ``out="pR"`` returns ``(p, R)``;
        ``out="Angle"`` returns a scalar for a single orientation.

    Raises
    ------
    TypeError
        If an input shape is unsupported.
    ValueError
        If an output selector or applicable angular unit is unsupported,
        or position and orientation shapes cannot be combined.

    Notes
    -----
    RPY and ZXZ angles describe extrinsic rotations about fixed axes. RPY
    uses fixed x-y-z axes and ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``;
    ZXZ uses fixed z-x-z axes and ``Rz(zxz[2]) @ Rx(zxz[1]) @ Rz(zxz[0])``.

    Complete inputs take precedence in the order x, T, pa, pRPY, p2d.
    Otherwise p can be combined with one orientation; orientation precedence
    is Q, R, A, RPY, ZXZ. Missing position is zero and missing orientation
    is the identity. With no inputs, return the identity pose in the requested form.
    Input quaternions are not explicitly normalized by this function.

    For combined position and orientation inputs, provide matching leading
    shapes; general broadcasting is not supported. ZXZ inputs support
    arbitrary leading batch dimensions. Single-row batches can be squeezed
    by some Euler conversion helpers and may need to be supplied as vectors.

    The z component of orientation error represents a planar heading only
    for rotations about z; it is not a general 3D yaw extraction.
    """
    if x is not None:
        x = rbs_type(x)
        if check_shape(x, shape=7):
            p = x[..., :3]
            Q = x[..., 3:]
        else:
            raise TypeError(f"Input form x: {x.shape} not supported")
    elif T is not None:
        T = rbs_type(T)
        if check_shape(T, shape=(4, 4)):
            p = T[..., :3, 3]
            Q = Quaternion.array.from_rotation_matrix(T[..., :3, :3]).ndarray
        else:
            raise TypeError(f"Input form T: {T.shape} not supported")
    elif pa is not None:
        pa = rbs_type(pa)
        if check_shape(pa, shape=6):
            p = pa[..., :3]
            Q = Quaternion.array.from_axis_angle(pa[..., 3:]).ndarray
        else:
            raise TypeError(f"Input form pa: {pa.shape} not supported")
    elif pRPY is not None:
        pRPY = rbs_type(pRPY)
        if check_shape(pRPY, shape=6):
            p = pRPY[..., :3]
            Q = rpy2q(pRPY[..., 3:], unit=unit)
        else:
            raise TypeError(f"Input form pRPY: {pRPY.shape} not supported")
    elif p2d is not None:
        p2d = rbs_type(p2d)
        if check_shape(p2d, shape=3):
            if isvector(p2d, dim=3):
                p = np.append(p2d[:2], 0)
                _axisangle = np.array([0, 0, p2d[2]])
            else:
                p = np.column_stack((p2d[..., :2], np.zeros(p2d.shape[0])))
                _axisangle = np.column_stack((np.zeros((p2d.shape[0], 2)), p2d[..., 2]))
            Q = Quaternion.array.from_axis_angle(_axisangle).ndarray
        else:
            raise TypeError(f"Input form p2d: {p2d.shape} not supported")
    else:
        if p is not None:
            p = rbs_type(p)
            if not check_shape(p, shape=3):
                raise TypeError(f"Input form p: {p.shape} not supported")

        if Q is not None:
            Q = rbs_type(Q)
            if not check_shape(Q, shape=4):
                raise TypeError(f"Input form Q: {Q.shape} not supported")
        elif R is not None:
            R = rbs_type(R)
            if not check_shape(R, shape=(3, 3)):
                raise TypeError(f"Input form R: {R.shape} not supported")
            Q = Quaternion.array.from_rotation_matrix(R).ndarray
        elif A is not None:
            A = rbs_type(A)
            if check_shape(A, shape=3):
                Q = Quaternion.array.from_axis_angle(A).ndarray
            elif check_shape(A, shape=4):
                _tmp = normalize(A[:3]) * A[3]
                Q = Quaternion.array.from_axis_angle(_tmp).ndarray
            else:
                raise TypeError(f"Input form A: {A.shape} not supported")
        elif RPY is not None:
            RPY = rbs_type(RPY)
            if not check_shape(RPY, shape=3):
                raise TypeError(f"Input form RPY: {RPY.shape} not supported")
            Q = rpy2q(RPY, unit=unit)
        elif ZXZ is not None:
            ZXZ = rbs_type(ZXZ)
            if not check_shape(ZXZ, shape=3):
                raise TypeError(f"Input form ZXZ: {ZXZ.shape} not supported")
            Q = Quaternion.array.from_rotation_matrix(zxz2r(ZXZ, unit=unit)).ndarray
        else:
            if p is None or p.ndim == 1:
                Q = np.array([1, 0, 0, 0])
            else:
                Q = np.zeros(p.shape[:-1] + (4,))
                Q[..., 0] = 1
        if p is None:
            p = np.zeros(Q.shape[:-1] + (3,))

    if (out == "x") or (out == "Pose"):
        return np.concatenate((p, Q), axis=-1)
    elif (out == "T") or (out == "TransformationMatrix"):
        _R = Quaternion.array(np.array(Q)).to_rotation_matrix
        T = np.zeros(_R.shape[:-2] + (4, 4), dtype=np.result_type(_R, p))
        T[..., :3, :3] = _R
        T[..., :3, 3] = p
        T[..., 3, 3] = 1
        return T
    elif out == "pa":
        return np.concatenate((p, Quaternion.array(np.array(Q)).to_axis_angle), axis=-1)
    elif out == "pR":
        return p, Quaternion.array(np.array(Q)).to_rotation_matrix
    elif out == "pRPY":
        return np.concatenate((p, q2rpy(Q)), axis=-1)
    elif (out == "Q") or (out == "Quaternion"):
        return Q
    elif (out == "R") or (out == "RotationMatrix"):
        return Quaternion.array(np.array(Q)).to_rotation_matrix
    elif out == "RPY":
        return q2rpy(Q)
    elif out == "ZXZ":
        return r2zxz(Quaternion.array(np.array(Q)).to_rotation_matrix)
    elif (out == "A") or (out == "Axis/Angle"):
        return Quaternion.array(np.array(Q)).to_axis_angle
    elif (out == "p") or (out == "Position"):
        return p
    elif out == "2d":
        return xerr(np.hstack((p, Q)))[..., [0, 1, 5]]
    elif out == "XY":
        return p[..., :2]
    elif (out == "Angle") or (out == "theta"):
        return qerr(Q)[..., 2]
    else:
        raise ValueError(f"Output form {out} not supported")


def checkx(x: ArrayLike) -> Poses3DType:
    """Make quaternion signs consistent in a single input or a path.

    Parameters
    ----------
    x : ArrayLike
        Pose with shape ``(7,)`` or path with shape ``(n, 7)``.
        Quaternion components are ordered ``[qw, qx, qy, qz]``.

    Returns
    -------
    numpy.ndarray
        Input representation with adjusted quaternion signs. For a single
        sample, the scalar component is nonnegative. For a path, adjacent
        quaternion dot products are nonnegative; the first sign is retained.

    Raises
    ------
    ValueError
        If the input shape is unsupported.

    Notes
    -----
    This function changes signs only; it does not normalize quaternion
    lengths, validate rotations, or remove path samples.
    """
    x = rbs_type(x)
    if isvector(x, dim=7):
        if x[3] < 0:
            x[3:] = -x[3:]
    elif ismatrix(x, shape=7):
        Q = x[..., 3:]
        for j in range(1, Q.shape[0]):
            C = np.dot(Q[j - 1, :], Q[j, :])
            if C < 0:
                Q[j, :] = -Q[j, :]
        x[..., 3:] = Q
    else:
        raise ValueError(f"Input shape {x.shape} not supported")
    return x


def checkQ(Q: ArrayLike) -> QuaternionsType:
    """Make quaternion signs consistent in a single input or a path.

    Parameters
    ----------
    Q : ArrayLike
        Quaternion with shape ``(4,)`` or path with shape ``(n, 4)``.
        Quaternion components are ordered ``[qw, qx, qy, qz]``.

    Returns
    -------
    numpy.ndarray
        Input representation with adjusted quaternion signs. For a single
        sample, the scalar component is nonnegative. For a path, adjacent
        quaternion dot products are nonnegative; the first sign is retained.

    Raises
    ------
    ValueError
        If the input shape is unsupported.

    Notes
    -----
    This function changes signs only; it does not normalize quaternion
    lengths, validate rotations, or remove path samples.
    """
    Q = rbs_type(Q)
    if isvector(Q, dim=4):
        if Q[0] < 0:
            Q = -Q
    elif ismatrix(Q, shape=4):
        for j in range(1, Q.shape[0]):
            C = np.dot(Q[j - 1, :], Q[j, :])
            if C < 0:
                Q[j, :] = -Q[j, :]
    else:
        raise ValueError(f"Input shape {Q.shape} not supported")
    return Q


def q2q(Q: ArrayLike) -> QuaternionsType:
    """
    Converts an input array of shape (..., 3) to (..., 4) by prepending a zero,
    or returns the array unchanged if already of shape (..., 4).

    Parameters
    ----------
    Q : ArrayLike
        Input array representing quaternions or vectors, expected to have shape (..., 3) or (..., 4).

    Returns
    -------
    np.ndarray
        An array of shape (..., 4), where a leading zero has been added if the input had shape (..., 3).

    Raises
    ------
    ValueError
        If the input does not have a last dimension of size 3 or 4.
    """
    Q = rbs_type(Q)
    if check_shape(Q, shape=4):
        return Q
    elif check_shape(Q, shape=3):
        zeros = np.zeros(Q.shape[:-1] + (1,))
        return np.concatenate((zeros, Q), axis=-1)
    else:
        raise ValueError(f"Wrong input size {Q.shape} - expected (..., 4) or (..., 3)")


def q_xyzw2wxyz(q: ArrayLike) -> Union[QuaternionsType, Poses3DType]:
    """
    Convert quaternion or pose from (x, y, z, w) to (w, x, y, z) format.

    Parameters
    ----------
    q : ArrayLike
        Input array with last dimension of size 4 (quaternion) or 7 (pose).
        If shape is (..., 4), interpreted as quaternion (x, y, z, w).
        If shape is (..., 7), interpreted as pose (x, y, z, qx, qy, qz, qw).

    Returns
    -------
    QuaternionsType or Poses3DType
        Converted array with same shape, where the quaternion or pose has
        the quaternion part in (w, x, y, z) order.

    Raises
    ------
    ValueError
        If the last dimension of the input is not 4 or 7.
    """
    q = rbs_type(q)
    if check_shape(q, 4):  # quaternion array
        return np.take(q, [3, 0, 1, 2], axis=-1)
    elif check_shape(q, 7):  # pose array
        return np.take(q, [0, 1, 2, 6, 3, 4, 5], axis=-1)
    else:
        raise ValueError("Last dimension of input array must be 4 or 7.")


def q_wxyz2xyzw(q: ArrayLike) -> Union[QuaternionsType, Poses3DType]:
    """
    Convert quaternion or pose from (w, x, y, z) to (x, y, z, w) format.

    Parameters
    ----------
    q : ArrayLike
        Input array with last dimension of size 4 (quaternion) or 7 (pose).
        If shape is (..., 4), interpreted as quaternion (w, x, y, z).
        If shape is (..., 7), interpreted as pose (x, y, z, qw, qx, qy, qz).

    Returns
    -------
    QuaternionsType or Poses3DType
        Converted array with same shape, where the quaternion or pose has
        the quaternion part in (x, y, z, w) order.

    Raises
    ------
    ValueError
        If the last dimension of the input is not 4 or 7.
    """
    q = rbs_type(q)
    if check_shape(q, 4):  # quaternion array
        return np.take(q, [1, 2, 3, 0], axis=-1)
    elif check_shape(q, 7):  # pose array
        return np.take(q, [0, 1, 2, 4, 5, 6, 3], axis=-1)
    else:
        raise ValueError("Last dimension of input array must be 4 or 7.")


def q2Q(Q: ArrayLike) -> QuaternionObjectArrayType:
    """Convert a quaternion array to a quaternion object.

    This function takes an array representing a quaternion (or an array of quaternions)
    and converts it into a quaternion object. The object simplifies manipulation and conversion
    to other representations (e.g., rotation matrix, axis-angle).

    Parameters
    ----------
    Q : ArrayLike
        Quaternion or quaternions to convert. This can be a single 4-element quaternion or an array
        of quaternions where the last dimension is of size 4.

    Returns
    -------
    Quaternion
        A ``quaternionic.array`` object containing a copy of the input
        components in scalar-first order ``[qw, qx, qy, qz]``.

    Raises
    ------
    TypeError
        If the input does not match the expected shape of a quaternion array (4 elements or a higher-dimensional array
        with the last dimension of size 4).

    Notes
    -----
    - The input quaternion `Q` must have 4 elements, or be an array where the last dimension is of size 4.
    - The returned result is a quaternion object, which may offer additional methods for quaternion manipulation.

    The conversion preserves component values; it does not normalize
    quaternions to unit length.
    """
    if check_shape(Q, shape=4):
        _Q = np.copy(Q)
        return Quaternion.array(_Q)
    else:
        raise TypeError("Input is not quaternion array")


def Q2q(Q: QuaternionObjectArrayType) -> QuaternionsType:
    """Convert a quaternion object to a quaternion array.

    Parameters
    ----------
    Q : QuaternionObjectArrayType
        Quaternion object.

    Returns
    -------
    array-like
        Quaternion with shape (4,) or (..., 4).
    Raises
    ------
    TypeError
        If the input is not a quaternion object.
    """
    if isquaternion(Q):
        return Q.ndarray
    else:
        raise TypeError("Input is not quternion object")


def q2r(Q: ArrayLike) -> RotationMatricesType:
    """Convert a quaternion to a rotation matrix.

    Parameters
    ----------
    Q : ArrayLike
        Quaternion with shape (4,) or (..., 4).

    Returns
    -------
    array-like
        Rotation matrix with shape (3, 3) or (..., 3, 3).

    Raises
    ------
    ValueError
        If a quaternion has an unsupported final dimension, non-finite
        values, or zero norm.

    Notes
    -----
    Input quaternions are normalized before conversion.
    """
    _Q = np.asarray(Q, dtype=float)
    if _Q.ndim == 0 or _Q.shape[-1] != 4:
        raise ValueError(f"Quaternion must have shape (..., 4), got {_Q.shape}")
    if not np.all(np.isfinite(_Q)):
        raise ValueError("Quaternion values must be finite")
    norms = np.linalg.norm(_Q, axis=-1, keepdims=True)
    if np.any(norms <= _eps):
        raise ValueError("Quaternion norm must be nonzero")
    _Q = _Q / norms
    return Quaternion.array(_Q).to_rotation_matrix


def q2t(Q: ArrayLike) -> HomogeneousMatricesType:
    """Convert a quaternion to a homogeneous transformation matrix.

    Parameters
    ----------
    Q : ArrayLike
        Quaternion with shape (4,) or (..., 4).

    Returns
    -------
    array-like
        Homogeneous transformation matrix with shape (4, 4) or (..., 4, 4).
    """
    return map_pose(Q=Q, out="T")


def q2x(Q: ArrayLike) -> Poses3DType:
    """Convert a quaternion to a Cartesian pose.

    Parameters
    ----------
    Q : ArrayLike
        quaternion (4,) or (...,4)

    Returns
    -------
    array-like
        pose (7, ) or (..., 7)
    """
    return map_pose(Q=Q, out="x")


def r2q(R: ArrayLike) -> QuaternionsType:
    """Convert a rotation matrix to a quaternion.

    Parameters
    ----------
    R : ArrayLike
        rotation matrix (3, 3) or (...,3, 3)

    Returns
    -------
    array-like
        quaternion (4, ) or (..., 4)

    Raises
    ------
    ValueError
        If the input is not a finite proper rotation matrix in SO(3).

    Notes
    -----
    The returned quaternion uses a nonnegative scalar component. This
    canonical sign choice is discontinuous at rotations of pi; use
    ``uniqueQuaternionPath`` to maintain sign continuity along a path.
    """
    R = np.asarray(R, dtype=float)
    if R.ndim < 2 or R.shape[-2:] != (3, 3):
        raise ValueError(f"Rotation matrix must have shape (..., 3, 3), got {R.shape}")
    if not np.all(np.isfinite(R)):
        raise ValueError("Rotation matrix values must be finite")
    orthogonality_error = np.swapaxes(R, -1, -2) @ R - np.eye(3)
    determinants = np.linalg.det(R)
    if not np.allclose(orthogonality_error, 0.0, atol=1e-6, rtol=0.0) or not np.allclose(determinants, 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("Input matrices must be proper rotations in SO(3)")

    Q = Quaternion.array.from_rotation_matrix(R).ndarray
    if isvector(Q, dim=4):
        if Q[0] < 0:
            Q = -Q
    else:
        Q[np.where(Q[..., 0] < 0)] = -Q[np.where(Q[..., 0] < 0)]
    return Q


def rp2t(R: ArrayLike, p: ArrayLike, out: str = "T") -> Union[HomogeneousMatrixType, Pose3DType, Tuple[Vector3DType, RotationMatrixType]]:
    """Convert a rotation and translation to a homogeneous transformation matrix.

    Parameters
    ----------
    R : ArrayLike
        A single rotation matrix ``(3, 3)``, scalar-first quaternion ``(4,)``,
        or Euler vector ``[roll, pitch, yaw]`` in radians with shape ``(3,)``.
    p : ArrayLike
        Translation vector (3,).
    out : str, optional
        Output format (``T``: homogeneous matrix, ``x``: pose array,
        or ``pR``: position and rotation matrix).


    Returns
    -------
    HomogeneousMatrixType or Pose3DType or tuple[Vector3DType, RotationMatrixType]
        Homogeneous matrix, pose array, or translation and rotation pair,
        depending on `out`.

    Notes
    -----
    A three-component Euler input describes extrinsic RPY rotations about
    the fixed x-y-z axes.

    The output selector is passed to map_pose; all of its selectors are
    available, with ``"T"`` as the default here. ``out="pR"`` returns ``(p, R)``.
    """
    if ismatrix(R, shape=(3, 3)):
        return map_pose(R=R, p=p, out=out)
    elif isvector(R, dim=4):
        return map_pose(Q=R, p=p, out=out)
    elif isvector(R, dim=3):
        return map_pose(RPY=R, p=p, out=out)
    else:
        raise ValueError(f"Wrong input size {R.shape} - expected (3, 3) or (4,)")


def p2t(p: ArrayLike, out: str = "T") -> Union[HomogeneousMatricesType, Poses3DType, Tuple[Vectors3DType, RotationMatricesType]]:
    """Convert a translation to a homogeneous transformation matrix.

    Parameters
    ----------
    p : ArrayLike
        Translation vector ``(3,)`` or batch ``(n, 3)``; orientation is identity.
    out : str, optional
        Output format (``T``: homogeneous matrix, ``x``: pose array,
        or ``pR``: position and rotation matrix).


    Returns
    -------
    HomogeneousMatricesType or Poses3DType or tuple[Vectors3DType, RotationMatricesType]
        Homogeneous matrix, pose array, or translation and rotation pair,
        depending on `out`.

    Notes
    -----
    The output selector is passed to map_pose; all of its selectors are
    available, with ``"T"`` as the default here. ``out="pR"`` returns ``(p, R)``.
    """
    return map_pose(p=p, out=out)


def x2x(x: ArrayLike) -> Pose3DType:
    """Convert a supported pose representation to a Cartesian pose.

    Parameters
    ----------
    x : ArrayLike
        Pose with shape ``(7,)``, ``(4, 4)``, or ``(3, 4)``; alternatively,
        position followed by a rotation vector in radians with shape ``(6,)``.

    Returns
    -------
    array-like
        Cartesian pose (7,).
    """
    x = rbs_type(x)
    if x.shape == (4, 4):
        return map_pose(T=x)
    elif x.shape == (3, 4):
        return map_pose(T=np.vstack((x, np.array([0, 0, 0, 1]))))
    elif isvector(x, dim=6):
        return map_pose(pa=x)
    elif isvector(x, dim=7):
        return x
    else:
        raise TypeError(f"Pose shape {x.shape} not supported")


def x2t(x: ArrayLike) -> HomogeneousMatricesType:
    """Convert a Cartesian pose to a homogeneous transformation matrix.

    Parameters
    ----------
    x : ArrayLike
        Cartesian pose with shape (7,) or (n, 7).

    Returns
    -------
    array-like
        Homogeneous transformation matrix with shape (4, 4) or (n, 4, 4).
    """
    x = rbs_type(x)
    if isvector(x, dim=7):
        return map_pose(x=x, out="T")
    elif ismatrix(x, shape=7):
        return map_pose(x=x, out="T")
    else:
        raise TypeError(f"Expected parameter shape (...,7) but is {x.shape}")


def x2pa(x: ArrayLike) -> np.ndarray:
    """Convert a Cartesian pose to position and axis-angle form.

    Parameters
    ----------
    x : ArrayLike
        Cartesian pose with shape (7,) or (n, 7).

    Returns
    -------
    array-like
        Position and axis-angle vector with shape (6,) or (n, 6).

    Notes
    -----
    The rotation vector is the unit rotation axis multiplied by the
    rotation angle in radians; it has three components.
    """
    x = rbs_type(x)
    if isvector(x, dim=7):
        return map_pose(x=x, out="pa")
    elif ismatrix(x, shape=7):
        return map_pose(x=x, out="pa")
    else:
        raise TypeError(f"Expected parameter shape (...,7) but is {x.shape}")


def x2prpy(x: ArrayLike) -> np.ndarray:
    """Convert a Cartesian pose to position and RPY angles.

    Parameters
    ----------
    x : ArrayLike
        Cartesian pose (7,) or (n, 7)

    Returns
    -------
    array-like
        Position followed by ``[roll, pitch, yaw]`` in radians,
        shape ``(6,)`` or ``(n, 6)``.

    Notes
    -----
    RPY angles describe extrinsic rotations about the fixed x-y-z axes and
    use ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``.
    """
    x = rbs_type(x)
    if isvector(x, dim=7):
        return map_pose(x=x, out="pRPY")
    elif ismatrix(x, shape=7):
        return map_pose(x=x, out="pRPY")
    else:
        raise TypeError(f"Expected parameter shape (...,7) but is {x.shape}")


def pa2x(pa: ArrayLike) -> Poses3DType:
    """Convert position and axis-angle form to a Cartesian pose.

    Parameters
    ----------
    pa : ArrayLike
        Position and axis-angle vector with shape (6,) or (n, 6).

    Returns
    -------
    array-like
        Cartesian pose (7,) or (n, 7)

    Notes
    -----
    The rotation vector is the unit rotation axis multiplied by the
    rotation angle in radians; it has three components.
    """
    pa = rbs_type(pa)
    if isvector(pa, dim=6):
        return map_pose(pa=pa, out="x")
    elif ismatrix(pa, shape=6):
        return map_pose(pa=pa, out="x")
    else:
        raise TypeError(f"Expected parameter shape (...,6) but is {pa.shape}")


def t2x(T: ArrayLike) -> Poses3DType:
    """Convert a homogeneous transformation matrix to a Cartesian pose.

    Parameters
    ----------
    T : ArrayLike
        Cartesian pose represented by a homogeneous matrix with shape (..., 4, 4).

    Returns
    -------
    array-like
        Cartesian pose (7,) or (...,7)
    """
    T = rbs_type(T)
    if check_shape(T, shape=(4, 4)):
        p = T[..., :3, 3]
        R = T[..., :3, :3]
        return np.hstack((p, r2q(R)))
    else:
        raise TypeError(f"Expected parameter shape (...,4,4) but is {T.shape}")


def t2q(T: ArrayLike) -> QuaternionsType:
    """Extract quaternions from homogeneous transformation matrices.

    Parameters
    ----------
    T : ArrayLike
        Cartesian pose represented by a homogeneous matrix with shape (..., 4, 4).

    Returns
    -------
    array-like
        Quaternions with shape (..., 4).
    """
    T = rbs_type(T)
    if check_shape(T, shape=(4, 4)):
        R = T[..., :3, :3]
        return r2q(R)
    else:
        raise TypeError(f"Expected parameter shape (...,4,4) but is {T.shape}")


def t2p(T: ArrayLike) -> Vectors3DType:
    """Extract position from a homogeneous transformation matrix.

    Parameters
    ----------
    T : ArrayLike
        Cartesian pose represented by a homogeneous matrix with shape (..., 4, 4).

    Returns
    -------
    Vectors3DType
        Position vector `(3,)` or array of position vectors `(..., 3)`.
    """
    T = rbs_type(T)
    if check_shape(T, shape=(4, 4)):
        return T[..., :3, 3]
    else:
        raise TypeError(f"Expected parameter shape (...,4,4) but is {T.shape}")


def t2r(T: ArrayLike) -> RotationMatricesType:
    """Extract a rotation matrix from a homogeneous transformation matrix.

    Parameters
    ----------
    T : ArrayLike
        Cartesian pose represented by a homogeneous matrix with shape (..., 4, 4).

    Returns
    -------
    array-like
        rotation matrix (...,3, 3)
    """
    T = rbs_type(T)
    if check_shape(T, shape=(4, 4)):
        return T[..., :3, :3]
    else:
        raise TypeError(f"Expected parameter shape (...,4,4) but is {T.shape}")


def t2rp(T: ArrayLike) -> Tuple[RotationMatricesType, Vectors3DType]:
    """Extract rotation and position from a homogeneous transformation matrix.

    Parameters
    ----------
    T : ArrayLike
        Cartesian pose represented by a homogeneous matrix with shape (..., 4, 4).

    Returns
    -------
    tuple[RotationMatricesType, Vectors3DType]
        Tuple ``(R, p)`` extracted from `T`. This order differs from
        ``map_pose(T=T, out="pR")``, which returns ``(p, R)``.
    """
    T = rbs_type(T)
    if check_shape(T, shape=(4, 4)):
        return T[..., :3, :3], T[..., :3, 3]
    else:
        raise TypeError(f"Expected parameter shape (...,4,4) but is {T.shape}")


def t2prpy(T: ArrayLike, unit: str = "rad") -> np.ndarray:
    """Convert a homogeneous transformation matrix to position and RPY angles.

    Parameters
    ----------
    T : ArrayLike
        Cartesian pose represented by a homogeneous matrix with shape (..., 4, 4).

    unit : {"rad", "deg"}, optional
        Angular output unit; default ``"rad"``.

    Returns
    -------
    array-like
        Position and Euler angles ``[roll, pitch, yaw]`` (6,) or (...,6)

    Notes
    -----
    RPY angles describe extrinsic rotations about the fixed x-y-z axes and
    use ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``.

    Euler coordinates are singular at pitch = +/- pi/2. A single-row
    quaternion batch is squeezed by q2rpy; use single inputs or batches
    with more than one sample when combining the result with positions.
    """
    T = rbs_type(T)
    if check_shape(T, shape=(4, 4)):
        p = T[..., :3, 3]
        RPY = r2rpy(T[..., :3, :3], unit=unit)
        return np.hstack((p, RPY))
    else:
        raise TypeError(f"Expected parameter shape (...,4,4) but is {T.shape}")


def q2rpy(Q: ArrayLike, unit: str = "rad", eps: float = 1e-6) -> np.ndarray:
    """Convert a quaternion to RPY angles.

    Parameters
    ----------
    Q : ArrayLike
        Unit quaternion ``[qw, qx, qy, qz]``, shape ``(4,)`` or ``(n, 4)``.

    unit : {"rad", "deg"}, optional
        Angular output unit; default ``"rad"``.
    eps : float, optional
        Threshold for selecting the gimbal-lock solution; default is ``1e-6``.

    Returns
    -------
    array-like
        Euler angles ``[roll, pitch, yaw]`` (3,) or (..., 3)

    Notes
    -----
    RPY angles describe extrinsic rotations about the fixed x-y-z axes and
    use ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``.

    Euler coordinates are singular at pitch = +/- pi/2. A single-row
    quaternion batch is squeezed by q2rpy; use single inputs or batches
    with more than one sample when combining the result with positions.
    """
    _fac = getunit(unit=unit)
    try:
        eps = float(eps)
    except (TypeError, ValueError):
        raise ValueError("eps must be a positive finite scalar") from None
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite scalar")

    R = q2r(Q)
    cos_pitch = np.hypot(R[..., 0, 0], R[..., 1, 0])
    pitch = np.arctan2(-R[..., 2, 0], cos_pitch)
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])

    singular = cos_pitch <= eps
    roll = np.where(singular, np.arctan2(-R[..., 1, 2], R[..., 1, 1]), roll)
    yaw = np.where(singular, 0.0, yaw)
    return np.squeeze(np.stack((roll, pitch, yaw), axis=-1)) / _fac


def r2rpy(R: ArrayLike, unit: str = "rad", eps: float = 1e-6) -> np.ndarray:
    """Convert a rotation matrix to RPY angles.

    Parameters
    ----------
    R : ArrayLike
        Rotation matrix, shape ``(3, 3)`` or ``(n, 3, 3)``.

    unit : {"rad", "deg"}, optional
        Angular output unit; default ``"rad"``.
    eps : float, optional
        Threshold for selecting the gimbal-lock solution; default is ``1e-6``.

    Returns
    -------
    array-like
        Euler angles ``[roll, pitch, yaw]`` (3,) or (..., 3)

    Notes
    -----
    RPY angles describe extrinsic rotations about the fixed x-y-z axes and
    use ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``.

    Euler coordinates are singular at pitch = +/- pi/2. A single-row
    quaternion batch is squeezed by q2rpy; use single inputs or batches
    with more than one sample when combining the result with positions.
    """
    _Q = r2q(R)
    return q2rpy(_Q, unit=unit, eps=eps)


def rpy2q(rpy: ArrayLike, out: str = "Q", unit: str = "rad") -> Union[QuaternionsType, RotationMatricesType]:
    """Convert RPY angles to a quaternion or rotation matrix.

    Parameters
    ----------
    rpy : ArrayLike
        Euler angles ``[roll, pitch, yaw]``, shape ``(3,)`` or ``(n, 3)``.
    out : str, optional
        Output format (``R``: rotation matrix or ``Q``: quaternion).
    unit : str, optional
        angular unit (``rad`` or ``deg``)

    Returns
    -------
    q : array-like
        Quaternion with shape (..., 4) or rotation matrix with shape (..., 3, 3).

    Raises
    ------
    TypeError
        If the input shape is unsupported.
    ValueError
        If the output format or angular unit is unsupported.

    Notes
    -----
    RPY angles describe extrinsic rotations about the fixed x-y-z axes and
    use ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``.

    A single-row batch is squeezed to a single result. Euler coordinates
    are singular at pitch = +/- pi/2.
    """
    rpy = rbs_type(rpy)
    _fac = getunit(unit=unit)
    if isvector(rpy, dim=3):
        Q = np.zeros((1, 4))
    elif ismatrix(rpy, shape=3):
        Q = np.zeros((rpy.shape[0], 4))
    else:
        raise TypeError("Parameters has to be array (..., 3)")

    r = rpy[..., 0] * _fac
    p = rpy[..., 1] * _fac
    y = rpy[..., 2] * _fac

    Q[..., 0] = np.cos(r / 2) * np.cos(p / 2) * np.cos(y / 2) + np.sin(r / 2) * np.sin(p / 2) * np.sin(y / 2)
    Q[..., 1] = np.sin(r / 2) * np.cos(p / 2) * np.cos(y / 2) - np.cos(r / 2) * np.sin(p / 2) * np.sin(y / 2)
    Q[..., 2] = np.cos(r / 2) * np.sin(p / 2) * np.cos(y / 2) + np.sin(r / 2) * np.cos(p / 2) * np.sin(y / 2)
    Q[..., 3] = np.cos(r / 2) * np.cos(p / 2) * np.sin(y / 2) - np.sin(r / 2) * np.sin(p / 2) * np.cos(y / 2)

    Q = np.squeeze(Q)

    if out == "Q":
        return Q
    elif out == "R":
        return Quaternion.array(Q).to_rotation_matrix
    else:
        raise ValueError(f"Output form {out} not supported")


def rpy2r(rpy: ArrayLike, unit: str = "rad") -> RotationMatricesType:
    """Convert RPY angles to a rotation matrix.

    Parameters
    ----------
    rpy : ArrayLike
        Euler angles ``[roll, pitch, yaw]``, shape ``(3,)`` or ``(n, 3)``.
    unit : str, optional
        angular unit (``rad`` or ``deg``)

    Returns
    -------
    array-like
        Rotation matrix.

    Raises
    ------
    TypeError
        If the input shape is unsupported.
    ValueError
        If the angular unit is unsupported.

    Notes
    -----
    RPY angles describe extrinsic rotations about the fixed x-y-z axes and
    use ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``.

    A single-row batch is squeezed to a single result. Euler coordinates
    are singular at pitch = +/- pi/2.
    """
    return rpy2q(rpy, out="R", unit=unit)


def zxz2r(zxz: ArrayLike, unit: str = "rad") -> RotationMatricesType:
    """Convert ZXZ Euler angles to a rotation matrix.

    Parameters
    ----------
    zxz : ArrayLike
        ZXZ Euler angles ``[a, b, c]``, shape ``(..., 3)``.
    unit : {"rad", "deg"}, optional
        Angular unit, default ``"rad"``.

    Returns
    -------
    RotationMatricesType
        Rotation matrix or array of rotation matrices with shape
        ``(..., 3, 3)``.

    Raises
    ------
    TypeError
        If the input does not have shape ``(..., 3)``.
    ValueError
        If the angular unit is unsupported.

    Notes
    -----
    The angles describe extrinsic rotations about the fixed z-x-z axes. The
    convention is ``Rz(c) @ Rx(b) @ Rz(a)``.
    """
    zxz = rbs_type(zxz)
    if not check_shape(zxz, shape=3):
        raise TypeError("Parameter has to have shape (..., 3)")

    zxz = zxz * getunit(unit=unit)
    a = zxz[..., 0]
    b = zxz[..., 1]
    c = zxz[..., 2]

    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cc, sc = np.cos(c), np.sin(c)

    R = np.empty(zxz.shape[:-1] + (3, 3))
    R[..., 0, 0] = ca * cc - cb * sa * sc
    R[..., 0, 1] = -cc * sa - ca * cb * sc
    R[..., 0, 2] = sb * sc
    R[..., 1, 0] = ca * sc + cb * cc * sa
    R[..., 1, 1] = ca * cb * cc - sa * sc
    R[..., 1, 2] = -cc * sb
    R[..., 2, 0] = sa * sb
    R[..., 2, 1] = ca * sb
    R[..., 2, 2] = cb
    return R


def r2zxz(R: ArrayLike, zxz_last: ArrayLike = None, eps: float = 1e-6, unit: str = "rad") -> np.ndarray:
    """Convert rotation matrices to ZXZ Euler angles.

    The angles describe extrinsic rotations about the fixed z-x-z axes. The
    rotation convention is ``R = Rz(c) @ Rx(b) @ Rz(a)`` and the returned
    angle order is ``[a, b, c]``.

    Parameters
    ----------
    R : ArrayLike
        Rotation matrix with shape ``(..., 3, 3)``.
    zxz_last : ArrayLike, optional
        Previous angles used to select ``a`` at gimbal lock. Accepts
        ``(3,)`` for shared previous angles or ``R.shape[:-2] + (3,)`` for
        per-matrix previous angles. Values use the selected ``unit``.
    eps : float, optional
        Threshold for selecting a gimbal-lock solution, default ``1e-6``.
    unit : {"rad", "deg"}, optional
        Angular units for input ``zxz_last`` and output angles, default
        ``"rad"``.

    Returns
    -------
    np.ndarray
        ZXZ angles with shape ``(..., 3)``.

    Raises
    ------
    TypeError
        If `R` or `zxz_last` has an unsupported shape.
    ValueError
        If `eps` is not a positive finite scalar or `unit` is unsupported.

    Notes
    -----
    ZXZ angles describe extrinsic rotations about the fixed z-x-z axes.

    At ``b = 0`` or ``b = pi``, the first angle is taken from
    ``zxz_last[..., 0]`` and the third is chosen to preserve the rotation.
    """
    R = np.asarray(R, dtype=float)
    if R.ndim < 2 or R.shape[-2:] != (3, 3):
        raise TypeError(f"R must have shape (..., 3, 3), got {R.shape}")
    batch_shape = R.shape[:-2]
    matrices = R.reshape(-1, 3, 3)

    if zxz_last is None:
        a_last = np.zeros(matrices.shape[0])
    else:
        zxz_last = np.asarray(zxz_last, dtype=float)
        if zxz_last.shape == (3,):
            a_last = np.full(matrices.shape[0], zxz_last[0])
        elif zxz_last.shape == batch_shape + (3,):
            a_last = zxz_last.reshape(-1, 3)[:, 0]
        else:
            raise TypeError(
                f"zxz_last must have shape (3,) or {batch_shape + (3,)}, "
                f"got {zxz_last.shape}"
            )

    try:
        eps = float(eps)
    except (TypeError, ValueError):
        raise ValueError("eps must be a positive finite scalar") from None
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite scalar")
    unit_factor = getunit(unit=unit)
    a_last = a_last * unit_factor

    zxz = np.empty((matrices.shape[0], 3), dtype=float)
    rzz = np.clip(matrices[:, 2, 2], -1.0, 1.0)
    zxz[:, 1] = np.arccos(rzz)
    zxz[:, 0] = np.arctan2(matrices[:, 2, 0], matrices[:, 2, 1])
    zxz[:, 2] = np.arctan2(matrices[:, 0, 2], -matrices[:, 1, 2])

    singular_zero = np.abs(1.0 - matrices[:, 2, 2]) < eps
    singular_pi = np.abs(1.0 + matrices[:, 2, 2]) < eps
    zxz[singular_zero, 0] = a_last[singular_zero]
    zxz[singular_zero, 1] = 0.0
    zxz[singular_zero, 2] = np.arctan2(-matrices[singular_zero, 0, 1], matrices[singular_zero, 0, 0]) - a_last[singular_zero]
    zxz[singular_pi, 0] = a_last[singular_pi]
    zxz[singular_pi, 1] = np.pi
    zxz[singular_pi, 2] = -np.arctan2(-matrices[singular_pi, 1, 0], matrices[singular_pi, 0, 0]) + a_last[singular_pi]

    zxz = np.where(zxz > np.pi, zxz - 2.0 * np.pi, zxz)
    zxz = np.where(zxz < -np.pi, zxz + 2.0 * np.pi, zxz)
    zxz = zxz / unit_factor
    return zxz.reshape(batch_shape + (3,))


def prpy2t(prpy: ArrayLike, unit: str = "rad") -> HomogeneousMatricesType:
    """Convert position and RPY angles to a homogeneous transformation matrix.

    Parameters
    ----------
    prpy : ArrayLike
        Position followed by ``[roll, pitch, yaw]``, shape ``(6,)`` or ``(n, 6)``.
    unit : str, optional
        Angular unit, either ``"rad"`` or ``"deg"``. Default is ``"rad"``.

    Returns
    -------
    HomogeneousMatricesType
        Homogeneous transformation matrix with shape ``(..., 4, 4)``.

    Notes
    -----
    RPY angles describe extrinsic rotations about the fixed x-y-z axes and
    use ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``.
    """
    prpy = rbs_type(prpy)
    return map_pose(p=prpy[..., :3], RPY=prpy[..., 3:], out="T", unit=unit)


def prpy2x(prpy: ArrayLike, unit: str = "rad") -> Poses3DType:
    """Convert position and RPY angles to a Cartesian pose.

    Parameters
    ----------
    prpy : ArrayLike
        Position followed by ``[roll, pitch, yaw]``, shape ``(6,)`` or ``(n, 6)``.
    unit : str, optional
        Angular unit (``rad`` or ``deg``).

    Returns
    -------
    array-like
        Cartesian poses with shape (..., 7).

    Notes
    -----
    RPY angles describe extrinsic rotations about the fixed x-y-z axes and
    use ``Rz(rpy[2]) @ Ry(rpy[1]) @ Rx(rpy[0])``.
    """
    prpy = rbs_type(prpy)
    return map_pose(p=prpy[..., :3], RPY=prpy[..., 3:], out="x", unit=unit)


def spatial2x(x: ArrayLike, strict: bool = False) -> Pose3DType:
    """Convert a spatial representation to a 3D pose vector.

    The returned pose uses the convention
    ``[x, y, z, qw, qx, qy, qz]``.

    Parameters
    ----------
    x : ArrayLike
        Input spatial representation. Supported formats are:

        - ``(4, 4)``: homogeneous transformation matrix
        - ``(7,)``: pose vector
          ``[x, y, z, qw, qx, qy, qz]``
        - ``(6,)``: position and rotation vector
          ``[x, y, z, rx, ry, rz]``

        When ``strict=False``, the following partial representations
        are also accepted:

        - ``(3, 3)``: rotation matrix
        - ``(3,)``: position vector
        - ``(4,)``: quaternion ``[qw, qx, qy, qz]``

    strict : bool, optional
        If ``True``, accept only complete SE(3) representations:
        ``(4, 4)``, ``(7,)``, or ``(6,)``.

        If ``False``, also accept position-only and orientation-only
        representations. Missing position components are set to zero,
        and missing orientation components are set to the identity
        rotation.

    Returns
    -------
    Pose3DType
        Pose vector with shape ``(7,)``.

    Raises
    ------
    ValueError
        If the input shape is unsupported.

    Notes
    -----
    Only single spatial inputs are supported. ``strict`` restricts input
    representations; it does not validate unit quaternions or membership
    in SO(3). Rotation-vector components are in radians.
    """
    x = rbs_type(x)

    if x.shape == (4, 4):
        return map_pose(T=x)

    if isvector(x, dim=7):
        return map_pose(x=np.asarray(x).reshape(7))

    if isvector(x, dim=6):
        return map_pose(pa=np.asarray(x).reshape(6))

    if not strict:
        if x.shape == (3, 3):
            return map_pose(R=x)

        if isvector(x, dim=3):
            return map_pose(p=np.asarray(x).reshape(3))

        if isvector(x, dim=4):
            return map_pose(Q=np.asarray(x).reshape(4))

    raise ValueError(f"Input argument shape {x.shape} is not supported")


def spatial2t(T: ArrayLike, strict: bool = False) -> HomogeneousMatrixType:
    """Convert a spatial representation to a homogeneous matrix.

    Parameters
    ----------
    T : ArrayLike
        Input spatial representation. Supported formats are:

        - ``(4, 4)``: homogeneous transformation matrix
        - ``(7,)``: pose vector
          ``[x, y, z, qw, qx, qy, qz]``
        - ``(6,)``: position and rotation vector
          ``[x, y, z, rx, ry, rz]``

        When ``strict=False``, the following partial representations
        are also accepted:

        - ``(3, 3)``: rotation matrix
        - ``(3,)``: position vector
        - ``(4,)``: quaternion ``[qw, qx, qy, qz]``

    strict : bool, optional
        If ``True``, accept only complete SE(3) representations:
        ``(4, 4)``, ``(7,)``, and ``(6,)``.

        If ``False``, also accept position-only and orientation-only
        representations. Missing position is set to zero and missing
        orientation is set to the identity rotation.

    Returns
    -------
    HomogeneousMatrixType
        Homogeneous transformation matrix with shape ``(4, 4)``.

    Raises
    ------
    ValueError
        If the input shape is unsupported.

    Notes
    -----
    Only single spatial inputs are supported. ``strict`` restricts input
    representations; it does not validate unit quaternions or membership
    in SO(3). Rotation-vector components are in radians.
    """
    x = rbs_type(T)

    if x.shape == (4, 4):
        return np.asarray(x).copy()

    if isvector(x, dim=7):
        return map_pose(x=np.asarray(x).reshape(7), out="T")

    if isvector(x, dim=6):
        return map_pose(pa=np.asarray(x).reshape(6), out="T")

    if not strict:
        if x.shape == (3, 3):
            return map_pose(R=x, out="T")

        if isvector(x, dim=3):
            return map_pose(p=np.asarray(x).reshape(3), out="T")

        if isvector(x, dim=4):
            return map_pose(Q=np.asarray(x).reshape(4), out="T")

    raise ValueError(f"Input argument shape {x.shape} is not supported")


def t4rpy(rpy: EulerAnglesType) -> RotationMatrixType:
    """Calculate the matrix that maps RPY rates to angular velocity
    for ``R = rot_z(rpy[2]) @ rot_y(rpy[1]) @ rot_x(rpy[0])``.

    The RPY angles describe extrinsic rotations about the fixed x-y-z axes.

    Parameters
    ----------
    rpy : EulerAnglesType
        Euler angles ``[roll, pitch, yaw]`` in radians, shape ``(3,)``.

    Returns
    -------
    RotationMatrixType
        Rate-transformation matrix ``(3, 3)``: ``omega = result @ rpy_dot``,
        with angular velocity expressed in the reference frame. This is
        not a rotation matrix. It is singular when ``pitch = +/- pi/2``.

    Raises
    ------
    ValueError
        If `rpy` does not have shape `(3,)` or contains non-finite values.

    Notes
    -----
    The determinant is ``cos(pitch)``; the matrix becomes ill-conditioned
    as pitch approaches either gimbal-lock angle.
    """
    rpy = rbs_type(rpy)
    if not isvector(rpy, dim=3):
        raise ValueError("rpy must have shape (3,)")
    if not np.all(np.isfinite(rpy)):
        raise ValueError("rpy values must be finite")

    c2 = np.cos(rpy[1])
    s2 = np.sin(rpy[1])
    c3 = np.cos(rpy[2])
    s3 = np.sin(rpy[2])
    return np.array([[c2 * c3, -s3, 0], [c2 * s3, c3, 0], [-s2, 0, 1]])


def t4zxz(zxz: EulerAnglesType) -> RotationMatrixType:
    """Map ZXZ Euler-angle rates to reference-frame angular velocity.

    The angles describe extrinsic rotations about the fixed z-x-z axes. The
    rotation convention is ``R = Rz(c) @ Rx(b) @ Rz(a)`` and ``omega =
    t4zxz(zxz) @ zxz_dot``.

    Parameters
    ----------
    zxz : EulerAnglesType
        ZXZ angles ``[a, b, c]`` in radians, shape ``(3,)``.

    Returns
    -------
    RotationMatrixType
        Rate-transformation matrix with shape ``(3, 3)``. This is not a
        rotation matrix.

    Raises
    ------
    ValueError
        If `zxz` does not have shape `(3,)` or contains non-finite values.

    Notes
    -----
    The determinant is ``sin(b)``; the mapping is singular when
    ``b`` is 0 or pi (modulo pi).
    """
    zxz = rbs_type(zxz)
    if not isvector(zxz, dim=3):
        raise ValueError("zxz must have shape (3,)")
    if not np.all(np.isfinite(zxz)):
        raise ValueError("zxz values must be finite")

    s2 = np.sin(zxz[1])
    c2 = np.cos(zxz[1])
    s3 = np.sin(zxz[2])
    c3 = np.cos(zxz[2])
    return np.array([[s3 * s2, c3, 0.0], [-c3 * s2, s3, 0.0], [c2, 0.0, 1.0]])


def t42point_sets(p1: ArrayLike, p2: ArrayLike) -> HomogeneousMatrixType:
    """Estimate the rigid transformation that aligns two corresponding point sets.

    Parameters
    ----------
    p1 : ArrayLike
        First set of 3D points `(n, 3)`.
    p2 : ArrayLike
        Second set of 3D points `(n, 3)`.

    Returns
    -------
    HomogeneousMatrixType
        Homogeneous transformation matrix `(4, 4)`.

    Notes
    -----
    Rows of p1 and p2 must correspond to the same physical points. The
    result maps p1 to p2: ``p2 ~= p1 @ T[:3, :3].T + T[:3, 3]``.
    The fit uses least squares with a proper rotation (no reflection).
    At least three non-collinear points are needed for a uniquely
    constrained 3D rigid transform; degeneracy is not explicitly checked.
    """
    p1 = rbs_type(p1)
    p2 = rbs_type(p2)
    if p1.shape[1] != 3:
        raise ValueError("p1 must have 3 columns")
    if p2.shape[1] != 3:
        raise ValueError("p2 must have 3 columns")
    n = p1.shape[0]
    if p2.shape[0] != n:
        raise ValueError("p1 and p2 must have the same number of rows")

    c1 = np.mean(p1, axis=0)
    p1c = p1 - np.tile(c1, (n, 1))

    c2 = np.mean(p2, axis=0)
    p2c = p2 - np.tile(c2, (n, 1))

    X = np.dot(p1c.T, p2c)

    U, S, VT = np.linalg.svd(X)
    V = VT.T
    R = np.dot(V, U.T)
    if np.linalg.det(R) < 0:
        V[:, 2] = -V[:, 2]
        R = np.dot(V, U.T)

    d = c2 - np.dot(R, c1)

    T = rp2t(R, d)
    return T


def rot_x(phi: float, out: str = "Q", unit: str = "rad") -> Union[RotationMatrixType, QuaternionType]:
    """Generate a rotation about the x-axis.

    Parameters
    ----------
    phi : float
        Rotation angle.
    out : str, optional
        Output format (``R``: rotation matrix or ``Q``: quaternion).
    unit : str, optional
        Angular unit (``rad`` or ``deg``).

    Returns
    -------
    array-like
        Rotation matrix (3, 3) or quaternion (4,).

    Raises
    ------
    ValueError
        If the output format is unsupported.
    TypeError
        If `phi` is not a scalar.
    """
    if isscalar(phi):
        phi = phi * getunit(unit=unit)
        cx = np.cos(phi)
        sx = np.sin(phi)
        R = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        if out == "R":
            return R
        elif out == "Q":
            return Quaternion.array.from_rotation_matrix(R).ndarray
        else:
            raise ValueError(f"Output form {out} not supported")
    else:
        raise TypeError("Parameter has to be scalar")


def rot_y(phi: float, out: str = "Q", unit: str = "rad") -> Union[RotationMatrixType, QuaternionType]:
    """Generate a rotation about the y-axis.

    Parameters
    ----------
    phi : float
        Rotation angle.
    out : str, optional
        Output format (``R``: rotation matrix or ``Q``: quaternion).
    unit : str, optional
        Angular unit (``rad`` or ``deg``).

    Returns
    -------
    array-like
        Rotation matrix (3, 3) or quaternion (4,).

    Raises
    ------
    ValueError
        If the output format is unsupported.
    TypeError
        If `phi` is not a scalar.
    """
    if isscalar(phi):
        phi = np.array(phi) * getunit(unit=unit)
        cx = np.cos(phi)
        sx = np.sin(phi)
        R = np.array([[cx, 0, sx], [0, 1, 0], [-sx, 0, cx]])
        if out == "R":
            return R
        elif out == "Q":
            return Quaternion.array.from_rotation_matrix(R).ndarray
        else:
            raise ValueError(f"Output form {out} not supported")
    else:
        raise TypeError("Parameter has to be scalar")


def rot_z(phi: float, out: str = "Q", unit: str = "rad") -> Union[RotationMatrixType, QuaternionType]:
    """Generate a rotation about the z-axis.

    Parameters
    ----------
    phi : float
        Rotation angle.
    out : str, optional
        Output format (``R``: rotation matrix or ``Q``: quaternion).
    unit : str, optional
        Angular unit (``rad`` or ``deg``).

    Returns
    -------
    array-like
        Rotation matrix (3, 3) or quaternion (4,).

    Raises
    ------
    ValueError
        If the output format is unsupported.
    TypeError
        If `phi` is not a scalar.
    """
    if isscalar(phi):
        phi = np.array(phi) * getunit(unit=unit)
        cx = np.cos(phi)
        sx = np.sin(phi)
        R = np.array([[cx, -sx, 0], [sx, cx, 0], [0, 0, 1]])
        if out == "R":
            return R
        elif out == "Q":
            return Quaternion.array.from_rotation_matrix(R).ndarray
        else:
            raise ValueError(f"Output form {out} not supported")
    else:
        raise TypeError("Parameter has to be scalar")


def rot_v(v: ArrayLike, *phi: float, out: str = "Q", unit: str = "rad") -> Union[RotationMatrixType, QuaternionType]:
    """Generate a rotation about an arbitrary axis.

    If ``phi`` is omitted, ``v`` is interpreted as a rotation vector:
    its direction is the rotation axis and its norm is the rotation
    angle in radians.

    Parameters
    ----------
    v : ArrayLike
        Rotation axis with shape ``(3,)``. If ``phi`` is omitted,
        ``v`` is interpreted as a rotation vector.
    *phi : float, optional
        Rotation angle. At most one value may be supplied.
    out : {"R", "Q"}, optional
        Output representation:

        - ``"R"``: rotation matrix
        - ``"Q"``: quaternion
    unit : {"rad", "deg"}, optional
        Unit of ``phi``. This parameter is ignored when ``phi`` is
        omitted because the rotation-vector norm is always in radians.

    Returns
    -------
    RotationMatrixType or QuaternionType
        Rotation matrix with shape ``(3, 3)`` or quaternion with
        shape ``(4,)``.

    Raises
    ------
    ValueError
        If the output format or angular unit is unsupported, or if a
        nonzero rotation is requested about a zero-length axis.
    TypeError
        If the rotation angle is not scalar or more than one angle is
        supplied.
    """
    v = vector(v, dim=3)
    out = out.upper()
    unit = unit.lower()

    if len(phi) > 1:
        raise TypeError("At most one rotation angle may be supplied")

    norm_v = np.linalg.norm(v)

    if len(phi) == 0:
        # v is a rotation vector; its norm is the angle in radians.
        angle = norm_v

        if norm_v == 0:
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis = v / norm_v
    else:
        angle = phi[0]

        if not isscalar(angle):
            raise TypeError("Rotation angle must be scalar")

        angle = float(angle) * getunit(unit=unit)

        if norm_v == 0:
            if np.isclose(angle, 0.0):
                axis = np.array([1.0, 0.0, 0.0])
            else:
                raise ValueError("Rotation axis must be nonzero for a nonzero angle")
        else:
            axis = v / norm_v

    if out == "R":
        K = v2s(axis)

        return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)

    if out == "Q":
        rotation_vector = axis * angle
        return Quaternion.array.from_rotation_vector(rotation_vector).ndarray

    raise ValueError(f"Output format {out!r} is not supported; use 'R' or 'Q'")


def vx2r(v: ArrayLike, out: str = "R") -> Union[RotationMatrixType, QuaternionType]:
    """Generate a rotation that aligns the x-axis with a vector.

    Parameters
    ----------
    v : ArrayLike
        Nonzero three-dimensional target vector; normalized internally.
    out : str, optional
        Output format (``R``: rotation matrix or ``Q``: quaternion).

    Returns
    -------
    array-like
        Rotation matrix (3, 3) or quaternion (4,).

    Raises
    ------
    ValueError
        If the output format is unsupported.
    """
    _v = vector(v, dim=3)
    _v = _v / np.linalg.norm(_v)
    _u = np.array([1, 0, 0])
    _k = np.cross(_u, _v)
    if np.all(np.abs(_k) < _eps):
        if _v[0] < 0:
            _R = np.diag([-1, -1, 1])
        else:
            _R = np.eye(3)
    else:
        _costheta = np.dot(_u, _v)
        _kk = _k.reshape(3, 1)
        _R = _costheta * np.eye(3) + v2s(_k) + (_kk @ _kk.T) * (1 - _costheta) / np.linalg.norm(_k) ** 2
    if out == "R":
        return _R
    elif out == "Q":
        return Quaternion.array.from_rotation_matrix(_R).ndarray
    else:
        raise ValueError(f"Output form {out} not supported")


def vy2r(v: ArrayLike, out: str = "R") -> Union[RotationMatrixType, QuaternionType]:
    """Generate a rotation that aligns the y-axis with a vector.

    Parameters
    ----------
    v : ArrayLike
        Nonzero three-dimensional target vector; normalized internally.
    out : str, optional
        Output format (``R``: rotation matrix or ``Q``: quaternion).

    Returns
    -------
    array-like
        Rotation matrix (3, 3) or quaternion (4,).

    Raises
    ------
    ValueError
        If the output format is unsupported.
    """
    _v = vector(v, dim=3)
    _v = _v / np.linalg.norm(_v)
    _u = np.array([0, 1, 0])
    _k = np.cross(_u, _v)
    if np.all(np.abs(_k) < _eps):
        if _v[1] < 0:
            _R = np.diag([1, -1, -1])
        else:
            _R = np.eye(3)
    else:
        _costheta = np.dot(_u, _v)
        _kk = _k.reshape(3, 1)
        _R = _costheta * np.eye(3) + v2s(_k) + (_kk @ _kk.T) * (1 - _costheta) / np.linalg.norm(_k) ** 2
    if out == "R":
        return _R
    elif out == "Q":
        return Quaternion.array.from_rotation_matrix(_R).ndarray
    else:
        raise ValueError(f"Output form {out} not supported")


def vz2r(v: ArrayLike, out: str = "R") -> Union[RotationMatrixType, QuaternionType]:
    """Generate a rotation that aligns the z-axis with a vector.

    Parameters
    ----------
    v : ArrayLike
        Nonzero three-dimensional target vector; normalized internally.
    out : str, optional
        Output format (``R``: rotation matrix or ``Q``: quaternion).

    Returns
    -------
    array-like
        Rotation matrix (3, 3) or quaternion (4,).

    Raises
    ------
    ValueError
        If the output format is unsupported.
    """
    _v = vector(v, dim=3)
    _v = _v / np.linalg.norm(_v)
    _u = np.array([0, 0, 1])
    _k = np.cross(_u, _v)
    if np.all(np.abs(_k) < _eps):
        if _v[2] < 0:
            _R = np.diag([-1, 1, -1])
        else:
            _R = np.eye(3)
    else:
        _costheta = np.dot(_u, _v)
        _kk = _k.reshape(3, 1)
        _R = _costheta * np.eye(3) + v2s(_k) + (_kk @ _kk.T) * (1 - _costheta) / np.linalg.norm(_k) ** 2
    if out == "R":
        return _R
    elif out == "Q":
        return Quaternion.array.from_rotation_matrix(_R).ndarray
    else:
        raise ValueError(f"Output form {out} not supported")


def vv2r(u: ArrayLike, v: ArrayLike, out: str = "R") -> Union[RotationMatrixType, QuaternionType]:
    """Generate a rotation that aligns vector `u` with vector `v`.

    Parameters
    ----------
    u, v : array-like
        Nonzero three-dimensional vectors; normalized internally.
    out : str, optional
        Output format (``R``: rotation matrix or ``Q``: quaternion).

    Returns
    -------
    array-like
        Rotation matrix (3, 3) or quaternion (4,).

    Raises
    ------
    ValueError
        If the output format is unsupported.
    """
    _v = vector(v, dim=3)
    _v = _v / np.linalg.norm(_v)
    _u = vector(u, dim=3)
    _u = _u / np.linalg.norm(_u)
    _k = np.cross(_u, _v)
    if np.linalg.norm(_k) < _eps:
        if np.allclose(_u, _v, atol=_eps):
            _R = np.eye(3)
        else:
            axis = np.array([1.0, 0.0, 0.0])
            if np.isclose(abs(_u[0]), 1.0):
                axis = np.array([0.0, 1.0, 0.0])
            axis = np.cross(_u, axis)
            axis = axis / np.linalg.norm(axis)
            _R = -np.eye(3) + 2 * np.outer(axis, axis)

    else:
        _costheta = np.dot(_u, _v)
        _kk = _k.reshape(3, 1)
        _R = _costheta * np.eye(3) + v2s(_k) + (_kk @ _kk.T) * (1 - _costheta) / np.linalg.norm(_k) ** 2
    if out == "R":
        return _R
    elif out == "Q":
        return Quaternion.array.from_rotation_matrix(_R).ndarray
    else:
        raise ValueError(f"Output form {out} not supported")


def q2v(Q: ArrayLike) -> np.ndarray:
    """Convert a quaternion to an axis-angle vector.

    Parameters
    ----------
    Q : ArrayLike
        quaternion (4,) or (..., 4)

    Returns
    -------
    numpy.ndarray
        Axis-angle representation `(3,)` or `(..., 3)`.

    Notes
    -----
    The rotation vector is the unit rotation axis multiplied by the
    rotation angle in radians; it has three components.
    """
    _Q = q2Q(Q)
    return _Q.to_axis_angle


def r2v(R: ArrayLike) -> np.ndarray:
    """Convert a rotation matrix to an axis-angle vector.

    Parameters
    ----------
    R : ArrayLike
        rotation matrix (3, 3) or (..., 3, 3)

    Returns
    -------
    numpy.ndarray
        Axis-angle representation `(3,)` or `(..., 3)`.

    Notes
    -----
    The rotation vector is the unit rotation axis multiplied by the
    rotation angle in radians; it has three components.
    """
    _Q = q2Q(r2q(R))
    return _Q.to_axis_angle


def v2r(v: ArrayLike) -> RotationMatricesType:
    """Convert an axis-angle vector to a rotation matrix.

    Parameters
    ----------
    v : ArrayLike
        Rotation vector in radians, shape ``(3,)`` or ``(..., 3)``.
        Also accepts a single ``[ax, ay, az, angle]`` vector, shape ``(4,)``;
        its axis is normalized and its angle is in radians. The four-element
        form does not support batches.

    Returns
    -------
    array-like
        rotation matrix (3, 3) or (..., 3, 3)
    """
    _v = rbs_type(v)
    if check_shape(_v, shape=3):
        Q = Quaternion.array.from_axis_angle(_v).ndarray
    elif check_shape(_v, shape=4):
        _tmp = normalize(_v[:3]) * _v[3]
        Q = Quaternion.array.from_axis_angle(_tmp).ndarray
    else:
        raise TypeError(f"Input form A: {_v.shape} not supported")
    return Quaternion.array(np.array(Q)).to_rotation_matrix


def ang4v(v1: ArrayLike, v2: ArrayLike, vn: Optional[ArrayLike] = None, unit: str = "rad") -> float:
    """Calculate the absolute or signed angle between two 3D vectors.

    Without ``vn``, the result is in the range [0, pi]. If ``vn`` is provided,
    the sign is determined by the direction of ``cross(v1, v2)`` relative to
    ``vn``. The result is then in the range [-pi, pi]. Bounds are converted to
    degrees when ``unit="deg"``.

    Parameters
    ----------
    v1, v2 : ArrayLike
        Nonzero three-dimensional vectors.
    vn : ArrayLike, optional
        Nonzero three-dimensional vector defining the positive normal
        direction.
    unit : str, optional
        Angular unit (``rad`` or ``deg``). The default is ``rad``.

    Returns
    -------
    float
        Angle between the vectors in the requested unit.

    Raises
    ------
    ValueError
        If an input does not have three components, contains non-finite values,
        has zero norm, or ``unit`` is invalid.
    TypeError
        If an input is not array-like.
    """
    v1 = normalize(vector(v1, dim=3))
    v2 = normalize(vector(v2, dim=3))
    cross = np.cross(v1, v2)
    phi = np.arctan2(np.linalg.norm(cross), np.dot(v1, v2))

    if vn is not None:
        vn = normalize(vector(vn, dim=3))
        if np.dot(vn, cross) < 0:
            phi = -phi

    return float(phi / getunit(unit=unit))


def err4v(v1: ArrayLike, v2: ArrayLike) -> Vector3DType:
    """Calculate the rotation vector that aligns one 3D vector with another.

    The result represents the shortest rotation from ``v1`` to ``v2``. For
    opposite vectors the shortest rotation is not unique, so a deterministic
    perpendicular axis is selected.

    Parameters
    ----------
    v1 : ArrayLike
        Nonzero three-dimensional vector to rotate.
    v2 : ArrayLike
        Nonzero three-dimensional target vector.

    Returns
    -------
    Vector3DType
        Rotation error vector. Its direction is the rotation axis and
        its magnitude is the angle between the vectors in radians.

    Raises
    ------
    ValueError
        If an input does not have three components, contains non-finite values,
        or has zero norm.
    TypeError
        If an input is not array-like.
    """
    v1 = normalize(vector(v1, dim=3))
    v2 = normalize(vector(v2, dim=3))

    c = np.clip(np.dot(v1, v2), -1.0, 1.0)
    vn = np.cross(v1, v2)
    s = np.linalg.norm(vn)

    if s < np.finfo(float).eps:
        if c > 0:
            return np.zeros(3)

        # Vectors are opposite: choose a deterministic perpendicular axis.
        i = np.argmin(np.abs(v1))
        v = np.zeros(3)
        v[i] = 1.0
        vn = np.cross(v1, v)
        vn /= np.linalg.norm(vn)

        return np.pi * vn

    return np.arctan2(s, c) * vn / s


def side4v(v1: ArrayLike, v2: ArrayLike, vn: ArrayLike) -> int:
    """Determine which side of the plane defined by `v1` and `v2` contains `vn`.

    Parameters
    ----------
    v1, v2, vn : array-like
        3-dimensional vectors
    Returns
    -------
    int
        `1` on the normal side, `-1` on the opposite side, or `0` on the plane.
    """
    v1 = vector(v1, dim=3)
    v2 = vector(v2, dim=3)
    vn = vector(vn, dim=3)
    b = np.cross(v1, v2)
    return np.sign(np.dot(vn, b))


def v2s(v: Vector3DType) -> RotationMatrixType:
    """Map a vector to its skew-symmetric cross-product matrix.

    Parameters
    ----------
    v : Vector3DType
        Three-dimensional vector.

    Returns
    -------
    RotationMatrixType
        Skew-symmetric matrix `(3, 3)`.
    """
    v = vector(v, dim=3)
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return S


def skew(v: Vector3DType) -> RotationMatrixType:
    """Map a vector to its skew-symmetric cross-product matrix.

    Parameters
    ----------
    v : Vector3DType
        Three-dimensional vector.

    Returns
    -------
    RotationMatrixType
        Skew-symmetric matrix `(3, 3)`.
    """
    return v2s(v)


def s2v(S: RotationMatrixType) -> Vector3DType:
    """Recover a vector from a skew-symmetric matrix.

    Parameters
    ----------
    S : RotationMatrixType
        Skew-symmetric matrix `(3, 3)`.

    Returns
    -------
    Vector3DType
        Three-dimensional vector.

    Raises
    ------
    TypeError
        If `S` is not a 3x3 skew-symmetric matrix.
    """
    if ismatrix(S, shape=(3, 3)) and isskewsymmetric(S):
        v = np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]]) / 2
        return v
    else:
        raise TypeError("Parameter has to be (3, 3) array")


def invskew(S: RotationMatrixType) -> Vector3DType:
    """Recover a vector from a skew-symmetric matrix.

    Parameters
    ----------
    S : RotationMatrixType
        Skew-symmetric matrix `(3, 3)`.

    Returns
    -------
    Vector3DType
        Three-dimensional vector.
    """
    return s2v(S)


def qerr(Q2: ArrayLike, *Q1: ArrayLike) -> Vectors3DType:
    """Calculate the orientation error between two quaternions.

    Calculate the axis-angle error between `Q2` and `Q1`. If `Q1` is omitted,
    compare `Q2` with the identity quaternion.

    Parameters
    ----------
    Q2 : ArrayLike
        quaternion (4,) or (n, 4)
    Q1 : ArrayLike, optional
        quaternion (4,) or (n, 4)

    Returns
    -------
    Vectors3DType
        Quaternion error vector `(3,)` or array `(n, 3)`.

    Raises
    ------
    TypeError
        If a quaternion array has an unsupported final dimension.
    ValueError
        If an input shape is unsupported or batch sizes are incompatible.

    Notes
    -----
    Unit, scalar-first quaternions are expected. A single quaternion can
    be compared with a batch. Signs are first adjusted by checkQ. With
    two inputs, the code forms ``2 * log(Q2 * inverse(Q1))``, applies
    ``component % pi`` to components greater than pi, and returns the
    three vector components. With one input it returns ``2 * qlog(Q2)[..., 1:]``.
    The result is in radians and is not a scalar distance; the componentwise
    wrapping is not a general shortest-rotation-vector construction.
    """
    Q2 = np.array(Q2)
    Q2 = uniqueQuaternionPath(Q2)
    if len(Q1) == 0:
        return 2 * qlog(Q2)[..., 1:]
    else:
        Q1 = uniqueQuaternionPath(np.array(Q1[0]))
        if Q2.shape[-1] == 4:
            if Q2.shape == Q1.shape:
                pass
            elif isvector(Q1, dim=4):
                Q1 = np.tile(Q1, (Q2.shape[0], 1))
            elif isvector(Q2, dim=4):
                Q2 = np.tile(Q2, (Q1.shape[0], 1))
            else:
                raise ValueError("Parameters must have equal shape")

            eq = 2 * np.log(Quaternion.array(Q2) * Quaternion.array(Q1).inverse).ndarray
            eq = np.where(eq > np.pi, np.mod(eq, np.pi), eq)
            return eq[..., 1:]
        else:
            raise TypeError("Parameters have to be (..., 4) array")


def qexp(Q: ArrayLike) -> QuaternionsType:
    """Calculate the quaternion exponential.

    Parameters
    ----------
    Q : ArrayLike
        quaternion (4,) or (..., 4)

    Returns
    -------
    QuaternionsType
        Exponential of the quaternion `(4,)` or `(..., 4)`.

    Raises
    ------
    TypeError
        If the input does not have a final dimension of four.
    """
    Q = rbs_type(Q)
    if Q.shape[-1] == 4:
        return np.exp(Quaternion.array(Q)).ndarray
    else:
        raise TypeError("Parameter has to be (..., 4) array")


def qinv(Q: ArrayLike) -> QuaternionsType:
    """Calculate the inverse of a quaternion.

    Parameters
    ----------
    Q : ArrayLike
        quaternion (4,) or (..., 4)

    Returns
    -------
    QuaternionsType
        Inverse quaternion `(4,)` or `(..., 4)`.

    Raises
    ------
    TypeError
        If the input does not have a final dimension of four.
    """
    Q = rbs_type(Q)
    if Q.shape[-1] == 4:
        return (Quaternion.array(Q).inverse).ndarray
    else:
        raise TypeError("Parameter has to be (..., 4) array")


def qlog(Q: ArrayLike) -> QuaternionsType:
    """Calculate the quaternion logarithm.

    Parameters
    ----------
    Q : ArrayLike
        quaternion (4,) or (..., 4)

    Returns
    -------
    QuaternionsType
        Quaternion logarithm `(4,)` or `(..., 4)`.

    Raises
    ------
    TypeError
        If the input does not have a final dimension of four.
    """
    Q = np.array(Q)
    if Q.shape[-1] == 4:
        return np.log(Quaternion.array(Q)).ndarray
    else:
        raise TypeError("Parameter has to be (..., 4) array")


def qmean(Q: QuaternionsType) -> QuaternionType:
    """Calculate the mean quaternion.

    Parameters
    ----------
    Q : QuaternionsType
        Quaternion array with shape ``(4,)`` or ``(..., 4)``.
        Quaternions are assumed to use the ``[w, x, y, z]`` convention.

    Returns
    -------
    QuaternionType
        Unit mean quaternion with shape ``(4,)``.

    Raises
    ------
    TypeError
        If the input does not have a final dimension of four.
    ValueError
        If the input is empty or contains a zero-length quaternion.
    """
    q = np.asarray(Q, dtype=float)

    if q.ndim == 0 or q.shape[-1] != 4:
        raise TypeError(f"Parameter must have shape (4,) or (..., 4), got {q.shape}")

    # Convert a single quaternion or an arbitrary batch to shape (n, 4).
    q = q.reshape(-1, 4)

    if q.shape[0] == 0:
        raise ValueError("At least one quaternion is required")

    norms = np.linalg.norm(q, axis=1)

    if np.any(norms == 0):
        raise ValueError("Input contains a zero-length quaternion")

    q = q / norms[:, None]

    # Markley quaternion averaging matrix.
    A = q.T @ q / q.shape[0]

    eigenvalues, eigenvectors = np.linalg.eigh(A)
    qm = eigenvectors[:, np.argmax(eigenvalues)]

    # Resolve the arbitrary eigenvector sign.
    if qm[0] < 0:
        qm = -qm

    return qm


def qnormalize(q: ArrayLike) -> QuaternionsType:
    """Normalize an array of quaternions.

    Parameters
    ----------
    q : ArrayLike
        Quaternion ``(4,)`` or quaternion array ``(..., 4)``, in scalar-first order.

    Returns
    -------
    QuaternionsType
        Normalized quaternion array.

    Raises
    ------
    TypeError
        If the argument has an unsupported shape or type.
    """
    q = np.asarray(q, dtype=float)
    nq = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(nq < 1e-12):
        raise ValueError("Zero quaternion encountered")
    return q / nq


def qmtimes(Q1: ArrayLike, Q2: ArrayLike) -> QuaternionsType:
    """Multiply two quaternions or quaternion arrays.

    Parameters
    ----------
    Q1 : ArrayLike
        quaternion (4,) or (..., 4)
    Q2 : ArrayLike
        quaternion (4,) or (..., 4)

    Returns
    -------
    QuaternionsType
        Quaternion product `(..., 4)`.

    Raises
    ------
    TypeError
        If the quaternion arrays have incompatible shapes.

    Notes
    -----
    Inputs must have identical shapes; this wrapper does not broadcast.
    For unit quaternions, the product composes rotations in the order
    ``q2r(Q1) @ q2r(Q2)``.
    """
    Q1 = rbs_type(Q1)
    Q2 = rbs_type(Q2)
    if Q1.shape[-1] == 4:
        if Q1.shape == Q2.shape:
            _qm = Quaternion.array(Q1) * Quaternion.array(Q2)
            return _qm.ndarray
        else:
            raise TypeError("Parameter has to be (..., 4) array")
    else:
        raise TypeError("Parameter has to be (..., 4) array")


def qrotv(Q: ArrayLike, v: ArrayLike) -> Vectors3DType:
    """Rotate vectors by quaternions.

    Parameters
    ----------
    Q : ArrayLike
        Quaternion with shape ``(4,)`` or ``(..., 4)``.
        Quaternion convention is ``[qw, qx, qy, qz]``.

    v : ArrayLike
        Vector with shape ``(3,)`` or ``(..., 3)``.

    Returns
    -------
    Vectors3DType
        Rotated vector with shape ``(3,)`` or array of vectors
        with shape ``(..., 3)``.

    Raises
    ------
    TypeError
        If an input has an unsupported shape.
    """
    Q = rbs_type(Q)
    v = rbs_type(v)

    if Q.ndim == 0 or Q.shape[-1] != 4:
        raise TypeError(f"Parameter Q must have shape (4,) or (..., 4), got {Q.shape}")

    if v.ndim == 0 or v.shape[-1] != 3:
        raise TypeError(f"Parameter v must have shape (3,) or (..., 3), got {v.shape}")

    return Quaternion.array(Q).rotate(v)


def qtranspose(Q: ArrayLike) -> QuaternionsType:
    """Calculate the quaternion conjugate.

    Parameters
    ----------
    Q : ArrayLike
        quaternions (4,) or (..., 4)

    Returns
    -------
    QuaternionsType
        Conjugated quaternion `(4,)` or `(..., 4)`.

    Raises
    ------
    TypeError
        If the input does not have a final dimension of four.

    Notes
    -----
    Conjugation maps ``[w, x, y, z]`` to ``[w, -x, -y, -z]`` and leaves
    the array shape unchanged. It equals inversion for unit quaternions.
    """
    Q = rbs_type(Q)
    if Q.shape[-1] == 4:
        return q2Q(Q).conj().ndarray
    else:
        raise TypeError("Parameter has to be (..., 4) array")


def rder(R: ArrayLike, w: ArrayLike) -> RotationMatrixType:
    """Calculate a rotation-matrix derivative.

    Parameters
    ----------
    R : ArrayLike
        rotation matrix (3, 3)
    w : ArrayLike
        Angular velocity ``(3,)`` in radians per time unit, expressed
        in the reference frame.

    Returns
    -------
    array-like
        Rotation matrix derivative ``skew(w) @ R``, shape ``(3, 3)``.
    Raises
    ------
    TypeError
        If a parameter has an unsupported shape.
    """
    R = rbs_type(R)
    if R.shape == (3, 3):
        if isvector(w, dim=3):
            return v2s(w) @ R
        else:
            raise TypeError("Parameter w has o be array (3, ) ")
    else:
        raise TypeError("Parameter R to be array (3, 3) ")


def rerr(R2: ArrayLike, R1: Optional[ArrayLike] = None) -> Vectors3DType:
    """Calculate the orientation error between two rotation matrices.

    Calculate the angular error between `R2` and `R1`. If `R1` is omitted,
    compare `R2` with the identity matrix.

    Parameters
    ----------
    R2 : ArrayLike
        rotation matrix (3, 3) or (..., 3, 3)
    R1 : ArrayLike, optional
        rotation matrix (3, 3) or (..., 3, 3)

    Returns
    -------
    array-like
        Rotation-error vector with shape (3,) or (..., 3).

    Raises
    ------
    TypeError
        If a parameter has an unsupported shape.

    Notes
    -----
    The result is computed as ``qerr(r2q(R2 @ R1.T))`` for single
    matrices, using the transpose of the last two axes for batches.
    It is a three-component vector in radians, not a scalar distance.
    When R1 is provided and nonempty, its shape must match R2 exactly.
    """
    R2 = rbs_type(R2)
    if R1 is not None:
        R1 = rbs_type(R1)
    if ismatrixarray(R2, shape=(3, 3)):
        if R1 is None or len(R1) == 0:
            _err = qerr(r2q(R2))
        else:
            if not R1.shape == R2.shape:
                raise TypeError(f"Input shapes R1: {R1.shape} and R2: {R2.shape} are not equal")
            _err = qerr(r2q(R2 @ np.swapaxes(R1, -1, -2)))
        return _err
    else:
        raise TypeError(f"Input R2: {R2.shape} not supported")


def rmean(R2: ArrayLike, R1: Optional[ArrayLike] = None) -> RotationMatrixType:
    """Combine two rotations using a half relative rotation.

    The implementation returns ``R1 @ v2r(r2v(R2 @ R1.T) / 2)``.
    If R1 is omitted, it uses the identity matrix. This multiplication
    order is not in general the geodesic midpoint for noncommuting rotations.

    Parameters
    ----------
    R2 : ArrayLike
        rotation matrix (3, 3)
    R1 : ArrayLike, optional
        rotation matrix (3, 3)

    Returns
    -------
    array-like
        Rotation matrix computed by the formula above, shape ``(3, 3)``.

    Raises
    ------
    TypeError
        If a parameter has an unsupported shape.
    """
    R2 = rbs_type(R2)
    if R1 is not None:
        R1 = rbs_type(R1)
    if ismatrixarray(R2, shape=(3, 3)):
        if R1 is None or len(R1) == 0:
            R1 = np.eye(3)
        else:
            R1 = rbs_type(R1)
        if not R1.shape == R2.shape:
            raise TypeError(f"Input shapes R1: {R1.shape} and R2: {R2.shape} are not equal")
        _v = r2v(R2 @ R1.T)
        return R1 @ v2r(_v / 2)
    else:
        raise TypeError(f"Input R2: {R2.shape} not supported")


def rexp(w: ArrayLike) -> RotationMatrixType:
    """Calculate the exponential map of a rotation vector.

    Parameters
    ----------
    w : ArrayLike
        Rotation vector ``(3,)``: unit axis multiplied by angle in radians.

    Returns
    -------
    array-like
        rotation matrix (3, 3)

    Raises
    ------
    TypeError
        If `w` is not a three-element vector.

    Notes
    -----
    For constant angular velocity omega over a duration dt, supply
    ``omega * dt``. A vector with norm below _eps returns the identity.
    """
    w = rbs_type(w)
    if isvector(w, dim=3):
        _fi = np.linalg.norm(w)
        if _fi < _eps:
            return np.eye(3)
        else:
            _K = v2s(w) / _fi
            return np.eye(3) + np.sin(_fi) * _K + (1 - np.cos(_fi)) * _K @ _K
    else:
        raise TypeError("Parameter w has o be array (3, )")


def rlog(R: ArrayLike) -> Vector3DType:
    """Calculate the logarithmic map of a rotation matrix.

    Parameters
    ----------
    R : ArrayLike
        Rotation matrix with shape (3, 3).

    Returns
    -------
    array-like
        Rotation vector with shape (3,).

    Raises
    ------
    ValueError
        If the input is not a valid rotation matrix.
    TypeError
        If the input does not have shape (3, 3).
    """
    R = rbs_type(R)
    if R.shape != (3, 3):
        raise TypeError("Parameter R must be an array of shape (3, 3)")

    if not (np.allclose(R.T @ R, np.eye(3), atol=1e-10) and np.isclose(np.linalg.det(R), 1.0, atol=1e-10)):
        raise ValueError("Input matrix is not a valid rotation matrix")

    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    # Rotation close to zero
    if np.isclose(theta, 0.0, atol=1e-10):
        return np.zeros(3, dtype=R.dtype)

    # Rotation close to pi
    if np.isclose(theta, np.pi, atol=1e-8):
        # R + I = 2 * u * u.T for a rotation by pi.
        A = (R + np.eye(3)) / 2.0

        k = np.argmax(np.diag(A))
        axis = np.zeros(3, dtype=R.dtype)

        axis[k] = np.sqrt(max(A[k, k], 0.0))

        if axis[k] > 1e-10:
            for j in range(3):
                if j != k:
                    axis[j] = A[j, k] / axis[k]
        else:
            # Numerical fallback
            eigenvalues, eigenvectors = np.linalg.eigh(R)
            axis = eigenvectors[:, np.argmin(np.abs(eigenvalues - 1.0))]

        axis = axis / np.linalg.norm(axis)
        return theta * axis

    return theta * s2v((R - R.T) / (2.0 * np.sin(theta)))


def wexp(w: ArrayLike) -> RotationMatrixType:
    """Calculate the exponential map of a rotation vector.

    Parameters
    ----------
    w : ArrayLike
        Rotation vector ``(3,)``: unit axis multiplied by angle in radians.

    Returns
    -------
    array-like
        rotation matrix (3, 3)

    Raises
    ------
    TypeError
        If `w` is not a three-element vector.

    Notes
    -----
    For constant angular velocity omega over a duration dt, supply
    ``omega * dt``. A vector with norm below _eps returns the identity.
    """
    w = rbs_type(w)
    if not isvector(w, dim=3):
        raise TypeError("Parameter w has to be an array of shape (3,)")

    fi = np.linalg.norm(w)

    if fi < _eps:
        return np.eye(3)

    K = v2s(w / fi)  # equivalent to v2s(w) / fi

    return np.eye(3) + np.sin(fi) * K + (1 - np.cos(fi)) * (K @ K)


def xerr(x2: ArrayLike, x1: Optional[ArrayLike] = None, use_rot: bool = True) -> np.ndarray:
    """Calculate the error between two Cartesian poses.

    Calculate the position and orientation error between `x2` and `x1`.

    Parameters
    ----------
    x2 : ArrayLike
        Cartesian pose (7,) or (n, 7)
    x1 : ArrayLike, optional
        Cartesian pose (7,) or (n, 7)
    use_rot : bool, optional
        Select the single-pose branch when True (default). Both branches
        currently use rotation matrices. For a single pair of poses, False
        enters the batch loop and is unsupported; use True for single poses.

    Returns
    -------
    numpy.ndarray
        Pose error vector `(6,)` or array `(n, 6)`.

    Raises
    ------
    TypeError
        If the pose arrays have unsupported shapes.

    Notes
    -----
    The first three components are ``x2[:3] - x1[:3]``; the last three
    are ``rerr(R2, R1)`` in radians. Omitted x1 is the identity pose.
    A single pose can be compared with a batch; otherwise shapes must
    match. Incompatible batch sizes raise ValueError.
    """
    x2 = rbs_type(x2)
    if x2.ndim not in (1, 2) or x2.shape[-1] != 7:
        raise TypeError("Parameters have to be (..., 7) array")
    if x1 is None:
        x1 = np.zeros(x2.shape) + np.array([0, 0, 0, 1, 0, 0, 0])
    else:
        x1 = rbs_type(x1)
    if x2.shape[-1] == 7:
        if x2.shape == x1.shape:
            pass
        elif isvector(x1, dim=7):
            x1 = np.tile(x1, (x2.shape[0], 1))
        elif isvector(x2, dim=7):
            x2 = np.tile(x2, (x1.shape[0], 1))
        else:
            raise ValueError("Parameters must have equal shape")

        ep = x2[..., :3] - x1[..., :3]
        Q2 = x2[..., 3:]
        Q1 = x1[..., 3:]
        if isvector(Q2) and use_rot:
            eq = rerr(q2r(Q2), q2r(Q1))
        else:
            # eq = qerr(Q2, Q1)
            # eq = np.vstack([qerr(QQ2, QQ1) for QQ2, QQ1 in zip(Q2, Q1)])
            eq = np.vstack([rerr(q2r(QQ2), q2r(QQ1)) for QQ2, QQ1 in zip(Q2, Q1)])
        return np.hstack((ep, eq))
    else:
        raise TypeError("Parameters have to be (..., 7) array")


def parse_norm_scale(norm_scale: Union[float, ArrayLike] = 1.0) -> np.ndarray:
    """Return finite, nonnegative position/orientation factors as shape (2,)."""
    factors = np.asarray(norm_scale, dtype=float)
    if factors.ndim == 0:
        factors = np.array([1.0, factors.item()])
    elif factors.shape != (2,):
        raise ValueError("norm_scale must be a scalar or a two-element list or array")
    if not np.all(np.isfinite(factors)) or np.any(factors < 0):
        raise ValueError("norm_scale factors must be finite and nonnegative")
    return factors.copy()


def xerrnorm(ex: ArrayLike, norm_scale: Union[float, ArrayLike] = 1.0) -> Union[np.floating, np.ndarray]:
    """Calculate the scaled Euclidean norm of a Cartesian error.

    Parameters
    ----------
    ex : ArrayLike
        Position and orientation error, shape ``(6,)`` or ``(n, 6)``.
    norm_scale : float or list of float or numpy.ndarray, optional
        Finite, nonnegative factors ``[position, orientation]``. A scalar
        means ``[1.0, norm_scale]``. Default is 1.0; zero excludes a part.
        The combined norm is ``sqrt((sp * ||ep||)**2 + (sr * ||er||)**2)``.

    Returns
    -------
    numpy.floating or numpy.ndarray
        ``sqrt((sp * ||ep||)**2 + (sr * ||er||)**2)`` for each error.
        Factors multiply components before squaring; they are not weights
        on squared norms. Choose factors consistent with the input units.

    Raises
    ------
    TypeError
        If the error has an unsupported shape.
    ValueError
        If norm_scale has an invalid shape or non-finite or negative values.
    """
    factors = parse_norm_scale(norm_scale)
    ex = rbs_type(ex)
    if not (isvector(ex, dim=6) or ismatrix(ex, shape=6)):
        raise TypeError("Parameter ex must have shape (6,) or (n, 6)")
    return np.linalg.norm(ex * np.repeat(factors, 3), axis=-1)


def xmean(x: ArrayLike) -> Pose3DType:
    """Calculate the mean of a set of SE(3) poses.

    Parameters
    ----------
    x : ArrayLike
        Nonempty pose array with shape ``(n, 7)``.

    Returns
    -------
    Pose3DType
        Mean pose `(7,)`.

    Raises
    ------
    TypeError
        If the pose array has an unsupported shape.

    Notes
    -----
    Position is the arithmetic mean over rows; orientation is computed
    by qmean, which normalizes the input quaternions before averaging.
    """
    x = np.array(x)
    if x.shape[-1] == 7:
        p = np.mean(x[..., :3], axis=0)
        Q = qmean(x[..., 3:])
        return np.hstack((p, Q))
    else:
        raise TypeError("Parameter has to be (..., 7) array")


def xnormalize(x: ArrayLike) -> Poses3DType:
    """Normalize the quaternion components of an array of poses.

    Parameters
    ----------
    x : ArrayLike
        Single pose ``(7,)`` or pose array ``(n, 7)``.

    Returns
    -------
    Poses3DType
        Pose array with normalized quaternions.

    Raises
    ------
    TypeError
        If the argument has an unsupported shape or type.
    """
    x = rbs_type(x)
    if check_shape(x, shape=7):
        return np.hstack((x[..., :3], vecnormalize(x[..., 3:])))
    else:
        raise TypeError("Input is not pose array")


def terr(T2: ArrayLike, T1: ArrayLike) -> TwistType:
    """Calculate the error between two homogeneous transformation matrices.

    Calculate the translation and rotation error between `T2` and `T1`.

    Parameters
    ----------
    T2 : ArrayLike
        Homogeneous transformation matrix (4, 4).
    T1 : ArrayLike
        Homogeneous transformation matrix (4, 4).

    Returns
    -------
    TwistType
        Error vector ``[p2 - p1, rerr(R2, R1)]``, shape ``(6,)``.
        Rotation components are in radians; this is not a time derivative.
    """
    T2 = matrix(T2, shape=(4, 4))
    T1 = matrix(T1, shape=(4, 4))
    Rerr = rerr(T2[:3, :3], T1[:3, :3])
    perr = T2[:3, 3] - T1[:3, 3]
    return np.concatenate((perr, Rerr))


def tmean(T2: ArrayLike, T1: ArrayLike) -> HomogeneousMatrixType:
    """Combine two poses using the position average and rmean rotation.

    Parameters
    ----------
    T2 : ArrayLike
        Homogeneous transformation matrix (4, 4).
    T1 : ArrayLike
        Homogeneous transformation matrix (4, 4).

    Returns
    -------
    HomogeneousMatrixType
        Mean homogeneous transform `(4, 4)`.

    Raises
    ------
    TypeError
        If a parameter is not a 4x4 matrix.

    Notes
    -----
    The translation is ``(p2 + p1) / 2``. Rotation is computed by rmean;
    its implemented multiplication order is not generally the geodesic
    midpoint for noncommuting rotations.
    """
    T2 = matrix(T2, shape=(4, 4))
    T1 = matrix(T1, shape=(4, 4))
    pmean = (T2[:3, 3] + T1[:3, 3]) / 2
    Rmean = rmean(T2[:3, :3], T1[:3, :3])
    return rp2t(Rmean, pmean)


def _frame6_matrix(R: RotationMatrixType, p: Vector3DType, typ: Optional[str]) -> np.ndarray:
    """Construct the transformation matrix for a 6D vector."""
    Z = np.zeros((3, 3))
    A = np.block([[R, Z], [Z, R]])

    if typ == "Twist":
        # Twist ordering: [linear velocity, angular velocity]
        A[:3, 3:6] = v2s(p) @ R

    elif typ == "Wrench":
        # Wrench ordering: [force, moment]
        A[3:6, :3] = v2s(p) @ R

    return A


def frame2world(x: ArrayLike, T: ArrayLike, typ: Optional[str] = None) -> np.ndarray:
    """Map a variable from a local frame to the world frame.

    Parameters
    ----------
    x : ArrayLike
        Variable to transform:

        - pose: ``(7,)``, ``(4, 4)``, ``(3, 4)``,
          ``(n, 7)``, ``(n, 4, 4)``, or ``(n, 3, 4)``
        - position: ``(3,)`` or ``(n, 3)``
        - orientation: ``(4,)``, ``(3, 3)``,
          ``(n, 4)``, or ``(n, 3, 3)``
        - twist: ``(6,)`` or ``(n, 6)``, ordered as
          ``[linear, angular]``
        - wrench: ``(6,)`` or ``(n, 6)``, ordered as
          ``[force, moment]``

    T : ArrayLike
        Source-frame pose:

        - pose: ``(7,)``, ``(4, 4)``, or ``(3, 4)``
        - translation: ``(3,)``
        - rotation: ``(4,)`` or ``(3, 3)``

    typ : {None, "Twist", "Wrench"}, optional
        Interpretation of six-dimensional input vectors.

    Returns
    -------
    np.ndarray
        Variable expressed in the world frame.

    Raises
    ------
    TypeError
        If an input has an unsupported shape.
    ValueError
        If `typ` has an unsupported value.

    Notes
    -----
    T describes the local frame in world coordinates. A three-component
    input is a point, so translation is applied; rotate a free direction
    with R alone. Matrix-shaped inputs take precedence over vector batches:
    ``(3, 3)`` is a rotation, ``(3, 4)`` a pose, and ``(4, 4)`` a homogeneous
    pose. Map rows individually when a point or quaternion batch has one
    of these ambiguous shapes. Single-row batches may be returned as vectors.

    For six-component inputs, typ=None rotates each three-component block.
    With typ="Twist", frame2world returns
    ``[R @ v + cross(p, R @ omega), R @ omega]``.
    With typ="Wrench", it returns
    ``[R @ force, R @ moment + cross(p, R @ force)]``.
    world2frame applies the inverse mapping. Selectors are case-sensitive.
    These are fixed-frame mappings and do not add velocity of a moving frame.
    """
    T = rbs_type(T)

    # Extract world position and orientation of the source frame.
    if T.shape in {(4, 4), (3, 4)}:
        p0 = T[:3, 3]
        R0 = T[:3, :3]
    elif isvector(T, dim=7):
        T = np.asarray(T).reshape(-1)
        p0 = T[:3]
        R0 = q2r(T[3:7])
    elif T.shape == (3, 3):
        p0 = np.zeros(3)
        R0 = T
    elif isvector(T, dim=4):
        T = np.asarray(T).reshape(-1)
        p0 = np.zeros(3)
        R0 = q2r(T)
    elif isvector(T, dim=3):
        p0 = np.asarray(T).reshape(3)
        R0 = np.eye(3)
    else:
        raise TypeError(f"Wrong frame shape {T.shape}")

    if typ not in {None, "Twist", "Wrench"}:
        raise ValueError("Parameter typ must be None, 'Twist', or 'Wrench'")

    T0 = rp2t(R0, p0)
    x = rbs_type(x)

    # Single homogeneous pose.
    if x.shape == (4, 4):
        return T0 @ x

    # Single 3x4 pose.
    if x.shape == (3, 4):
        x_h = np.eye(4, dtype=np.result_type(x, T0))
        x_h[:3, :] = x
        return (T0 @ x_h)[:3, :]

    # Single rotation matrix.
    if x.shape == (3, 3):
        return R0 @ x

    # Single vector.
    if isvector(x):
        x = np.asarray(x).reshape(-1)

        if x.size == 7:
            pB = x[:3]
            RB = q2r(x[3:7])
            return map_pose(p=R0 @ pB + p0, R=R0 @ RB)

        if x.size == 4:
            return r2q(R0 @ q2r(x))

        if x.size == 3:
            return R0 @ x + p0

        if x.size == 6:
            return _frame6_matrix(R0, p0, typ) @ x

        raise TypeError(f"Wrong input vector size {x.size}")

    # Batch of vectors.
    if x.ndim == 2:
        n, m = x.shape

        if m == 7:
            result = np.empty((n, 7), dtype=np.result_type(x, R0, p0))
            for i in range(n):
                result[i] = map_pose(p=R0 @ x[i, :3] + p0, R=R0 @ q2r(x[i, 3:7]))
            return result

        if m == 4:
            result = np.empty((n, 4), dtype=np.result_type(x, R0))
            for i in range(n):
                result[i] = r2q(R0 @ q2r(x[i]))
            return result

        if m == 3:
            return x @ R0.T + p0

        if m == 6:
            A = _frame6_matrix(R0, p0, typ)
            return x @ A.T

        raise TypeError(f"Wrong input array shape {x.shape}")

    # Batch of matrices.
    if x.ndim == 3:
        n = x.shape[0]

        if x.shape[1:] == (4, 4):
            return np.einsum("ij,njk->nik", T0, x)

        if x.shape[1:] == (3, 4):
            result = np.empty(
                (n, 3, 4),
                dtype=np.result_type(x, T0),
            )
            for i in range(n):
                x_h = np.eye(4, dtype=result.dtype)
                x_h[:3, :] = x[i]
                result[i] = (T0 @ x_h)[:3, :]
            return result

        if x.shape[1:] == (3, 3):
            return np.einsum("ij,njk->nik", R0, x)

        raise TypeError(f"Wrong input matrix-array shape {x.shape}")

    raise TypeError(f"Wrong input shape {x.shape}")


def world2frame(x: ArrayLike, T: ArrayLike, typ: Optional[str] = None) -> np.ndarray:
    """Map a variable from the world frame to a given frame.

    Parameters
    ----------
    x : ArrayLike
        Variable to transform:

        - pose: ``(7,)``, ``(4, 4)``, ``(3, 4)``,
          ``(n, 7)``, ``(n, 4, 4)``, or ``(n, 3, 4)``
        - position: ``(3,)`` or ``(n, 3)``
        - orientation: ``(4,)``, ``(3, 3)``,
          ``(n, 4)``, or ``(n, 3, 3)``
        - twist: ``(6,)`` or ``(n, 6)``, ordered as
          ``[linear, angular]``
        - wrench: ``(6,)`` or ``(n, 6)``, ordered as
          ``[force, moment]``

    T : ArrayLike
        Target-frame pose relative to the world frame:

        - pose: ``(7,)``, ``(4, 4)``, or ``(3, 4)``
        - translation: ``(3,)``
        - rotation: ``(4,)`` or ``(3, 3)``

    typ : {None, "Twist", "Wrench"}, optional
        Interpretation of six-dimensional vectors.

    Returns
    -------
    np.ndarray
        Variable expressed in the target frame.

    Raises
    ------
    TypeError
        If an input has an unsupported shape.
    ValueError
        If `typ` has an unsupported value.

    Notes
    -----
    T describes the local frame in world coordinates. A three-component
    input is a point, so translation is applied; rotate a free direction
    with R alone. Matrix-shaped inputs take precedence over vector batches:
    ``(3, 3)`` is a rotation, ``(3, 4)`` a pose, and ``(4, 4)`` a homogeneous
    pose. Map rows individually when a point or quaternion batch has one
    of these ambiguous shapes. Single-row batches may be returned as vectors.

    For six-component inputs, typ=None rotates each three-component block.
    With typ="Twist", frame2world returns
    ``[R @ v + cross(p, R @ omega), R @ omega]``.
    With typ="Wrench", it returns
    ``[R @ force, R @ moment + cross(p, R @ force)]``.
    world2frame applies the inverse mapping. Selectors are case-sensitive.
    These are fixed-frame mappings and do not add velocity of a moving frame.
    """
    T = rbs_type(T)

    # Extract the world pose of the target frame.
    if T.shape in {(4, 4), (3, 4)}:
        p = T[:3, 3]
        R = T[:3, :3]

    elif isvector(T, dim=7):
        T = np.asarray(T).reshape(-1)
        p = T[:3]
        R = q2r(T[3:7])

    elif T.shape == (3, 3):
        p = np.zeros(3)
        R = T

    elif isvector(T, dim=4):
        T = np.asarray(T).reshape(-1)
        p = np.zeros(3)
        R = q2r(T)

    elif isvector(T, dim=3):
        p = np.asarray(T).reshape(3)
        R = np.eye(3)

    else:
        raise TypeError(f"Wrong frame shape {T.shape}")

    # Invert world_T_frame to obtain frame_T_world.
    R_inv = R.T
    p_inv = -R_inv @ p

    T_inv = rp2t(R_inv, p_inv)

    return frame2world(x, T_inv, typ=typ)


def frame2world2d(x: ArrayLike, T: ArrayLike) -> np.ndarray:
    """Map a variable from a local 2D frame to the world frame.

    Parameters
    ----------
    x : ArrayLike
        Variable to transform:

        - pose ``(x, y, theta)`` with shape ``(3,)`` or ``(n, 3)``
        - position ``(x, y)`` with shape ``(2,)`` or ``(n, 2)``

    T : ArrayLike
        Local-frame pose ``(x, y, theta)`` expressed in the world
        frame, with shape ``(3,)``.

    Returns
    -------
    np.ndarray
        Variable expressed in the world frame.

    Raises
    ------
    TypeError
        If an input has an unsupported shape.

    Notes
    -----
    Angles are in radians. Heading angles are added or subtracted
    directly; the result is not wrapped to a principal interval.
    """
    T = rbs_type(T)

    if not isvector(T, dim=3):
        raise TypeError(f"Wrong frame shape {T.shape}; expected (3,)")

    T = np.asarray(T).reshape(3)

    p0 = T[:2]
    theta0 = T[2]
    R0 = rot_z(theta0, out="R")[:2, :2]

    x = rbs_type(x)

    if isvector(x):
        x = np.asarray(x).reshape(-1)

        if x.size == 2:
            return R0 @ x + p0

        if x.size == 3:
            return np.hstack((R0 @ x[:2] + p0, x[2] + theta0))

        raise TypeError(f"Wrong input vector size {x.size}; expected 2 or 3")

    if x.ndim == 2:
        if x.shape[1] == 2:
            return x @ R0.T + p0

        if x.shape[1] == 3:
            result = np.empty_like(
                x,
                dtype=np.result_type(x, R0, p0),
            )
            result[:, :2] = x[:, :2] @ R0.T + p0
            result[:, 2] = x[:, 2] + theta0
            return result

        raise TypeError(f"Wrong input array shape {x.shape}; expected (n, 2) or (n, 3)")

    raise TypeError(f"Wrong input shape {x.shape}; expected (2,), (3,), (n, 2), or (n, 3)")


def world2frame2d(x: ArrayLike, T: ArrayLike) -> np.ndarray:
    """Map a variable from the world frame to a local 2D frame.

    Parameters
    ----------
    x : ArrayLike
        Variable to transform:

        - pose ``(x, y, theta)`` with shape ``(3,)`` or ``(n, 3)``
        - position ``(x, y)`` with shape ``(2,)`` or ``(n, 2)``

    T : ArrayLike
        Local-frame pose ``(x, y, theta)`` expressed in the world
        frame, with shape ``(3,)``.

    Returns
    -------
    np.ndarray
        Variable expressed in the local frame.

    Raises
    ------
    TypeError
        If an input has an unsupported shape.

    Notes
    -----
    Angles are in radians. Heading angles are added or subtracted
    directly; the result is not wrapped to a principal interval.
    """
    T = rbs_type(T)

    if not isvector(T, dim=3):
        raise TypeError(f"Wrong frame shape {T.shape}; expected (3,)")

    T = np.asarray(T).reshape(3)

    p0 = T[:2]
    theta0 = T[2]
    R0 = rot_z(theta0, out="R")[:2, :2]

    x = rbs_type(x)

    if isvector(x):
        x = np.asarray(x).reshape(-1)

        if x.size == 2:
            return R0.T @ (x - p0)

        if x.size == 3:
            return np.hstack(
                (
                    R0.T @ (x[:2] - p0),
                    x[2] - theta0,
                )
            )

        raise TypeError(f"Wrong input vector size {x.size}; expected 2 or 3")

    if x.ndim == 2:
        if x.shape[1] == 2:
            return (x - p0) @ R0

        if x.shape[1] == 3:
            result = np.empty_like(x, dtype=np.result_type(x, R0, p0))
            result[:, :2] = (x[:, :2] - p0) @ R0
            result[:, 2] = x[:, 2] - theta0
            return result

        raise TypeError(f"Wrong input array shape {x.shape};expected (n, 2) or (n, 3)")

    raise TypeError(f"Wrong input shape {x.shape}; expected (2,), (3,), (n, 2), or (n, 3)")


def uniqueCartesianPath(x: ArrayLike) -> Poses3DType:
    """Make quaternion signs continuous along a Cartesian path.

    Parameters
    ----------
    x : ArrayLike
        Spatial pose or pose path to check.

    Returns
    -------
    array-like
        Pose path with continuous quaternion signs.

    Notes
    -----
    Alias for checkx. Only quaternion signs are adjusted; samples are
    not removed and quaternion lengths are not normalized. For a single
    sample the scalar component is made nonnegative.
    """
    return checkx(x)


def uniqueQuaternionPath(Q: ArrayLike) -> QuaternionsType:
    """Make quaternion signs continuous along a quaternion path.

    Parameters
    ----------
    Q : ArrayLike
        Quaternion or quaternion path to check.

    Returns
    -------
    quaternion array
        Quaternion path with continuous signs.

    Notes
    -----
    Alias for checkQ. Only quaternion signs are adjusted; samples are
    not removed and quaternion lengths are not normalized. For a single
    sample the scalar component is made nonnegative.
    """
    return checkQ(Q)


if __name__ == "__main__":  # pragma: no cover  
    np.set_printoptions(formatter={"float": "{: 0.4f}".format})

    print("rot_x(45, out='R', unit='deg'):\n", rot_x(45, out="R", unit="deg"))
    print("rot_x(45, out='Q', unit='deg'):\n", rot_x(45, out="Q", unit="deg"))
    print(
        "RPY->Q  rpy2r(45, 0, 0, out='Q', unit='deg':\n",
        rpy2q((45, 0, 0), unit="deg"),
    )
    print(
        "RPY->R  rpy2r(45, 0, 0, out='R', unit='deg'):\n",
        rpy2r((45, 0, 0), unit="deg"),
    )
    print("Rot_v rot_v((1, 2, 3), 1.2):\n", rot_v((1, 2, 3), 1.2))
    print("vz2r((1, 0, 0)):\n", vz2r((1, 0, 0)))
    print(
        "ang4v((1, -2, 3), (1, 1, 1), [2, 2, 3], unit='deg'):",
        ang4v((1, -2, 3), (1, 1, 1), [2, 2, 3], unit="deg"),
    )
    print(
        "side4v((1, -2, 3), (1, 1, 1), [2, 2, -3]):",
        side4v((1, -2, 3), (1, 1, 1), [2, 2, -3]),
    )
    a = (1, 2, 3)
    S = skew(a)
    print("v:\n", a, "\nv2s(v)\n", S, "\ns2v(S)\n", s2v(S))

    Rx = rot_x(45, unit="deg", out="R")
    print("Rx: ", Rx)
    px = np.array([0, 1, 3])
    print("px: ", px)
    X0 = rp2t(Rx, px)
    print("T:\n", rp2t(Rx, px))
    print("x:\n", rp2t(Rx, px, out="x"))

    print("\n")

    p0 = np.array([0, 1, 3])
    p1 = np.array([1.0, 4.0, -1.0])
    p2 = np.array([-1.0, 1.0, 1.0])
    p3 = np.array([0.0, 3.0, 2.0])
    p = np.vstack((p0, p1, p2, p3))
    print("Positions p:\n", p)

    R = vv2r(p0, p1)
    print("R=vv2r(p0,p1)\n", R)
    v = r2v(R)
    print("v=r2v(R)\n", v)

    R0 = rot_x(0, unit="deg", out="R")
    R1 = rot_x(60, unit="deg", out="R")
    R2 = rot_y(30, unit="deg", out="R")
    R3 = rot_z(45, unit="deg", out="R")
    R = np.stack((R0, R1, R2, R3), axis=0)
    print("Rotations R:\n", R)
    rerr(R2, R3)

    Q0 = rot_x(0, unit="deg")
    Q1 = rot_x(60, unit="deg")
    Q2 = rot_y(30, unit="deg")
    Q3 = rot_z(45, unit="deg")
    Q = np.vstack((Q0, Q1, Q2, Q3))
    print("Quaternions Q:\n", Q)
    print("Mean quaternion:", qmean(Q))

    print("Euler RPY angles:\n", q2rpy(Q))

    x0 = rp2t(R0, p0, out="x")
    x1 = rp2t(R1, p1, out="x")
    x2 = rp2t(R2, p2, out="x")
    x3 = rp2t(R3, p3, out="x")
    x = np.vstack((x0, x1, x2, x3))
    print("Poses x:\n", x)

    T = x2t(x)
    print("Homogenous matrices T:\n", T)

    v = np.array([2, -1, 1, 3, 0, 2])
    print("Velocity v: \n", v)

    FT = np.array([1, -2, 1, 0, 2, 1])
    print("Wrench FT: \n", FT)

    Tx = rp2t(rot_z(2, unit="rad", out="R"), [2, -1, 3])
    print("Frame Tx: \n", Tx)

    print("Position p0 from frame to world: \n", frame2world(p0, Tx))
    print("Rotation R0 from frame to world: \n", frame2world(R0, Tx))
    print("Quaternion Q0 from frame to world: \n", frame2world(Q0, Tx))
    print("Pose x0 from frame to world: \n", frame2world(x0, Tx))
    print("Homogenous matrix T0 from frame to world: \n", frame2world(x2t(x0), Tx))
    print("Velocity vfrom frame to world: \n", frame2world(v, Tx))
    print("Wrench from frame to world: \n", frame2world(FT, Tx, typ="Wrench"))

    print("Position p from frame to world: \n", frame2world(p, Tx))
    print("Rotation R from frame to world: \n", frame2world(R, Tx))
    print("Quaternion Q from frame to world: \n", frame2world(Q, Tx))
    print("Pose x from frame to world: \n", frame2world(x, Tx))
    print("Homogenous matrix T from frame to world: \n", frame2world(T, Tx))

    print("Position p0 from world to frame: \n", world2frame(p0, Tx))
    print("Rotation R0 from world to frame: \n", world2frame(R0, Tx))
    print("Quaternion Q0 from world to frame: \n", world2frame(Q0, Tx))
    print("Pose x0 from world to frame: \n", world2frame(x0, Tx))
    print("Homogenous matrix T0 from world to frame: \n", world2frame(x2t(x0), Tx))
    print("Velocity vfrom world to frame: \n", world2frame(v, Tx))
    print("Wrench from world to frame: \n", world2frame(FT, Tx, typ="Wrench"))

    print("Position p from world to frame: \n", world2frame(p, Tx))
    print("Rotation R from world to frame: \n", world2frame(R, Tx))
    print("Quaternion Q from world to frame: \n", world2frame(Q, Tx))
    print("Pose x from world to frame: \n", world2frame(x, Tx))
    print("Homogenous matrix T from world to frame: \n", world2frame(T, Tx))

    Q5 = rot_y(0.27, unit="rad")
    QQ = np.vstack((Q0, Q1, Q2, Q3))
    ppa = np.vstack((p1, p0, p2, p3))
    QQa = np.vstack((Q5, Q1, -Q5, Q3))
    xxa = np.hstack((ppa, QQa))
    TTa = x2t(xxa)
    print("Err Q: ", qerr(QQa, QQ))
    print("Err x: ", xerr(xxa, x))
    print("Err T: ", xerr(xxa, x))
    # p, Q = x2t(xx)
    # R = np.array([Quaternion.array(x).to_rotation_matrix for x in Q])
    # print(R)

    print("Quaternions: \n", QQa)
    RRa = q2r(QQa)
    print("q2r:\n", RRa)
    print("r2q:\n", r2q(RRa))
    print("Check QQ:\n", checkQ(QQa))

    print("Poses xxa:\n", xxa)
    print("Check xxa:\n", checkx(xxa))

    k = np.repeat(np.array([[1, 2, 3, 4]]).T, 4, axis=1)
    q = np.multiply(Q, k)
    print("q: \n", q)
    print("Row norms of q: \n", np.linalg.norm(q, axis=1))
    print("Normalized q: \n", vecnormalize(q))
    print("Normalized x: \n", xnormalize(np.hstack((p, q))))

    o1p = rbs_type(
        [
            [-1.5562, 0.2572, 1.4492],
            [-1.6330, 0.3083, 1.3808],
            [-1.5965, 0.3571, 1.4649],
            [-1.6991, 0.2063, 1.4663],
            [-1.7070, 0.2998, 1.4768],
        ]
    )
    o2p = np.asarray(
        [
            [-0.2731, -0.4744, 1.4389],
            [-0.2718, -0.5672, 1.3712],
            [-0.3304, -0.5649, 1.4582],
            [-0.1481, -0.5588, 1.4520],
            [-0.2185, -0.6201, 1.4654],
        ]
    )

    print("Transformation between two point sets:\n", t42point_sets(o1p, o2p))
