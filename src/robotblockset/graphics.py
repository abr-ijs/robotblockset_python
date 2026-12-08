"""Graphics Module.

This module provides various utilities for 3D plotting and visualization based on `matplotlib`.
It includes functions for visualizing Cartesian trajectories, path points, coordinate systems, and more.
These utilities are designed to aid in robot trajectory visualization and analysis.

Copyright (c) 2024- Jozef Stefan Institute

Authors: Leon Zlajpah.
"""

import math
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from io import BytesIO
from PIL import Image

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3D
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
except Exception as e:
    raise ModuleNotFoundError(f"{e}\nPython module matplotlib not installed. \nYou can install it through pip:\n   pip install matplotlib") from None

from robotblockset.transformations import parse_norm_scale, map_pose, vz2r
from robotblockset.tools import gradientCartesianPath, gradientPath, isscalar, rbs_type, vecnormalize, vector, matrix
from robotblockset.rbs_typing import Accelerations3DType, ArrayLike, HomogeneousMatricesType, JointPathType, NumpyFloatImageType, NumpyIntImageType, OpenCVIntImageType, Poses3DType, QuaternionsType, RotationMatricesType, RotationMatrixType, TimesType, Vector3DType, Velocities3DType, WrenchType


def _get_ax(ax: Axes | None = None, projection: str | None = None) -> Axes:
    """Return a supplied axes or obtain axes with the requested projection.

    Parameters
    ----------
    ax : Axes, optional
        Axes to return directly.
    projection : str, optional
        Requested projection. For ``"3d"``, reuse the current 3D axes or
        create one in the current figure.

    Returns
    -------
    Axes
        Supplied, current, or newly created Matplotlib axes.
    """
    if ax is not None:
        return ax
    if projection == "3d":
        fig = plt.gcf()
        current = fig.axes[-1] if fig.axes else None
        if current is not None and hasattr(current, "get_zlim"):
            return current
        return fig.add_subplot(111, projection="3d")
    return plt.gca()


def _rotation_z_to_vector(v: ArrayLike) -> RotationMatrixType:
    """Return a rotation whose local z-axis points along a vector."""
    v = vector(v, dim=3)
    if np.linalg.norm(v) <= np.finfo(float).eps:
        return np.eye(3)
    return vz2r(v, out="R")


def plotucs(x: ArrayLike, ucs_length: ArrayLike = np.ones(3), ucs_linewidth: float = 1, ucs_labels: Optional[Sequence[str]] = None, ucs_handles: Optional[List[Any]] = None, ax: Optional[plt.Axes] = None) -> Tuple[List[Any], plt.Axes]:
    """
    Plot coordinate frame UCS (User Coordinate System).

    Draw or update a 3D coordinate frame at a pose given as a position, quaternion,
    homogeneous transform, or rotation matrix. Axis labels can be added, and existing
    plot handles can be reused to refresh an already drawn frame.

    Parameters
    ----------
    x : ArrayLike
        Frame pose (position and/or orientation) in form (7,), (4, 4), (3,), (4,) or (3, 3).
    ucs_length : ArrayLike, optional
        Length of UCS axes, by default np.ones(3).
    ucs_linewidth : float, optional
        Line width of UCS axes, by default 1.
    ucs_labels : Sequence[str], optional
        Labels for UCS axes, by default None.
    ucs_handles : List[Any], optional
        Handles used for updating UCS. Updated handles are included in the
        returned handle list, by default None.
    ax : plt.Axes, optional
        Axes used to plot UCS, by default None.

    Returns
    -------
    hx : list
        Handles of drawn objects (lines and labels).
    ax : plt.Axes
        Axes where UCS has been plotted.

    Raises
    ------
    ValueError
        If the input parameter shapes are incorrect.
    """
    if ax is None:
        if plt.get_fignums():
            ax = plt.gca()
        else:
            fig = plt.figure()
            ax = fig.add_subplot(projection="3d")
    if ax.name != "3d":
        raise ValueError("Axes projection is not 3D")

    x = rbs_type(x)
    if x.shape == (7,):
        p, R = map_pose(x=x, out="pR")
    elif x.shape == (4, 4):
        p, R = map_pose(T=x, out="pR")
    else:
        p = np.zeros(3)
        R = np.eye(3)
        if x.shape == (3,):
            p = x
        elif x.shape == (4,):
            R = map_pose(Q=x, out="R")
        elif x.shape == (3, 3):
            R = x
        else:
            raise ValueError("Wrong input shape")

    # Check for axes handles
    if ax is None:
        if not plt.get_fignums():
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")
        else:
            ax = plt.gca()

    # Plot
    ucs_length = np.asarray(ucs_length, dtype="float")
    if isscalar(ucs_length):
        ucs_length = np.array([ucs_length, ucs_length, ucs_length])
    ucs_linewidth = float(ucs_linewidth)
    axlabel = ["x-axis", "y-axis", "z-axis"]
    c = np.eye(3)

    hx = []
    if not ucs_handles:
        for i in range(3):
            line = Line3D(
                [0, R[0, i] * ucs_length[i]] + p[0],
                [0, R[1, i] * ucs_length[i]] + p[1],
                [0, R[2, i] * ucs_length[i]] + p[2],
                color=c[i],
                linewidth=ucs_linewidth,
                label=axlabel[i],
            )
            ax.add_line(line)
            hx.append(line)
    else:
        for i in range(3):
            ucs_handles[i].set_xdata([0, R[0, i] * ucs_length[i]] + p[0])
            ucs_handles[i].set_ydata([0, R[1, i] * ucs_length[i]] + p[1])
            ucs_handles[i].set_3d_properties([0, R[2, i] * ucs_length[i]] + p[2])
        hx.extend(ucs_handles[:3])

    if ucs_labels:
        for i, _lab in enumerate(ucs_labels):
            label_position = (
                R[0, i] * ucs_length[i] + p[0],
                R[1, i] * ucs_length[i] + p[1],
                R[2, i] * ucs_length[i] + p[2],
            )
            if ucs_handles and len(ucs_handles) > i + 3:
                label_handle = ucs_handles[i + 3]
                label_handle.set_position(label_position[:2])
                label_handle.set_3d_properties(label_position[2])
                label_handle.set_text(_lab)
            else:
                label_handle = ax.text(*label_position, _lab, color=c[i])
            hx.append(label_handle)

    return hx, ax


def plotspheregrid(radius: float = 1.0, alpha: float = 1.0, pos: Vector3DType = np.array([0, 0, 0]), N: int = 36, ax: Optional[plt.Axes] = None) -> Tuple[List[Any], plt.Axes]:
    """
    Plot a sphere grid in 3D space.

    Create a spherical reference surface that helps visualize orientation trajectories
    or provides spatial context for 3D plots. The radius, position, transparency, and
    mesh density can be adjusted.

    Parameters
    ----------
    radius : float, optional
        Sphere radius, by default 1.0.
    alpha : float, optional
        Sphere transparency, by default 1.0.
    pos : Vector3DType, optional
        Sphere origin position, by default np.array([0, 0, 0]).
    N : int, optional
        Number of sphere grid lines, by default 36.
    ax : plt.Axes, optional
        Axes used to plot the sphere, by default None.

    Returns
    -------
    hx : list
        Handles of drawn objects (the sphere).
    ax : plt.Axes
        Axes where the sphere has been plotted.

    Raises
    ------
    ValueError
        If the input parameters are incorrect.
    """
    if ax is None:
        if plt.get_fignums():
            ax = plt.gca()
        else:
            fig = plt.figure()
            ax = fig.add_subplot(projection="3d")
    if ax.name != "3d":
        raise ValueError("Axes projection is not 3D")

    p = np.array(pos).flatten()
    if len(p) != 3:
        raise ValueError("Invalid 'pos' argument. It should be a 3-element numeric array.")

    if not isinstance(radius, (int, float, np.integer, np.floating)):
        raise ValueError("Invalid 'radius' argument. It should be a scalar numeric value.")
    radius = float(radius)

    if not isinstance(N, (int, np.integer)) or N < 12:
        raise ValueError("Invalid 'N' argument. It should be an integer greater than or equal to 12.")
    N = int(N)

    if not isinstance(alpha, (int, float, np.integer, np.floating)) or alpha < 0 or alpha > 1:
        raise ValueError("Invalid 'alpha' argument. It should be a numeric value between 0 and 1.")
    alpha = float(alpha)

    # Create sphere grid
    th, phi = np.meshgrid(np.linspace(0, 2 * np.pi, N + 1), np.linspace(0, np.pi, N + 1))
    x, y, z = np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)
    x = radius * x + p[0]
    y = radius * y + p[1]
    z = radius * z + p[2]

    # Plot
    hx = []
    if alpha == 1:
        hx.append(ax.plot_surface(x, y, z, facecolor=(1, 1, 1), alpha=1, edgecolor=(0.8, 0.8, 0.8)))
    else:
        hx.append(
            ax.plot_surface(
                x,
                y,
                z,
                facecolor=(0.9, 0.9, 0.9),
                alpha=alpha,
                edgecolor=(0.7, 0.7, 0.7),
            )
        )

    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim(p[0] - radius, p[0] + radius)
    ax.set_ylim(p[1] - radius, p[1] + radius)
    ax.set_zlim(p[2] - radius, p[2] + radius)

    return hx, ax


def plotarc(p: ArrayLike, R: RotationMatrixType, r: Union[float, ArrayLike], a1: float, a2: float, ax: Optional[Axes] = None, N: int = 38, **kwargs: Any) -> Line3D:
    """Plot an elliptical arc in the local x-y plane.

    Parameters
    ----------
    p : ArrayLike
        Arc center with shape ``(3,)``.
    R : RotationMatrixType
        Rotation matrix with shape ``(3, 3)`` defining the local arc frame.
    r : float or ArrayLike
        Radius or two semi-axis lengths.
    a1 : float
        Initial arc angle in radians.
    a2 : float
        Final arc angle in radians.
    ax : Axes, optional
        Three-dimensional axes. The current axes are used or created if omitted.
    N : int, optional
        Number of arc segments, by default 38.
    **kwargs : Any
        Additional keyword arguments passed to `Axes.plot`.

    Returns
    -------
    Line3D
        Line artist representing the arc.

    Raises
    ------
    ValueError
        If `p`, `R`, or `r` has an unsupported shape.
    """
    ax = _get_ax(ax, projection="3d")
    p = vector(p, dim=3)
    R = matrix(R, shape=(3, 3))

    rr = vector(r)
    if rr.size == 1:
        rr = np.repeat(rr, 2)
    if rr.size != 2:
        raise ValueError("r must be scalar or contain 2 elements")

    ang = np.linspace(a1, a2, int(N) + 1)
    local = np.vstack((rr[0] * np.cos(ang), rr[1] * np.sin(ang), np.zeros_like(ang)))
    xyz = p[:, None] + R @ local
    (line,) = ax.plot(xyz[0], xyz[1], xyz[2], **kwargs)
    return line


def plotline(p1: ArrayLike, p2: ArrayLike, ax: Optional[Axes] = None, handles: Optional[Any] = None, **kwargs: Any) -> Union[Line2D, Line3D]:
    """Plot or update a line between two points.

    Parameters
    ----------
    p1 : ArrayLike
        Initial point with shape ``(2,)`` or ``(3,)``.
    p2 : ArrayLike
        Final point with the same shape as `p1`.
    ax : Axes, optional
        Plot axes. Three-dimensional axes are selected for 3D points.
    handles : Any, optional
        Existing Matplotlib line to update. A new line is created if omitted.
    **kwargs : Any
        Additional line properties.

    Returns
    -------
    Line2D or Line3D
        Created or updated Matplotlib line artist.

    Raises
    ------
    ValueError
        If the points have different dimensions or are not 2D or 3D points.
    """
    p1 = vector(p1)
    p2 = vector(p2)
    if p1.size != p2.size or p1.size not in (2, 3):
        raise ValueError("p1 and p2 must both contain either 2 or 3 elements")

    is3d = p1.size == 3
    ax = _get_ax(ax, projection="3d" if is3d else None)

    if handles is None:
        if is3d:
            (line,) = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], **kwargs)
        else:
            (line,) = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], **kwargs)
        return line

    line = handles
    line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
    if is3d:
        line.set_3d_properties([p1[2], p2[2]])
    if kwargs:
        plt.setp(line, **kwargs)
    return line


def plotplane(p: ArrayLike, R: RotationMatrixType, ax: Optional[Axes] = None, a: float = 1.0, b: Optional[float] = None, color: Any = "r", alpha: float = 1.0, **kwargs: Any) -> Poly3DCollection:
    """Plot a rectangular plane whose local normal is the positive z-axis.

    Parameters
    ----------
    p : ArrayLike
        Plane center with shape ``(3,)``.
    R : RotationMatrixType
        Rotation matrix with shape ``(3, 3)`` defining the plane frame.
    ax : Axes, optional
        Three-dimensional axes. The current axes are used or created if omitted.
    a : float, optional
        Rectangle size along the local x-axis, by default 1.
    b : float, optional
        Rectangle size along the local y-axis. Defaults to `a`.
    color : Any, optional
        Matplotlib face color, by default ``"r"``.
    alpha : float, optional
        Face opacity, by default 1.
    **kwargs : Any
        Additional keyword arguments passed to `Poly3DCollection`.

    Returns
    -------
    Poly3DCollection
        Plane artist added to the axes.

    Raises
    ------
    ValueError
        If `p` or `R` has an unsupported shape.
    """
    ax = _get_ax(ax, projection="3d")
    p = vector(p, dim=3)
    R = matrix(R, shape=(3, 3))
    if b is None:
        b = a

    V = np.array([[a, b, 0.0], [-a, b, 0.0], [-a, -b, 0.0], [a, -b, 0.0]], dtype=float) / 2.0
    V = V @ R.T + p

    poly = Poly3DCollection([V], facecolors=color, edgecolors="none", alpha=alpha, **kwargs)
    poly.set_gid("plane")
    ax.add_collection3d(poly)
    return poly


def plotpoint(p: ArrayLike, r: float, ax: Optional[Axes] = None, color: Any = "b", alpha: float = 1.0, resolution: int = 20, **kwargs: Any) -> Poly3DCollection:
    """Plot a point as a sphere.

    Parameters
    ----------
    p : ArrayLike
        Sphere center with shape ``(3,)``.
    r : float
        Sphere radius.
    ax : Axes, optional
        Three-dimensional axes. The current axes are used or created if omitted.
    color : Any, optional
        Matplotlib surface color, by default ``"b"``.
    alpha : float, optional
        Surface opacity, by default 1.
    resolution : int, optional
        Number of samples between the poles; twice this number is used around
        the equator, by default 20.
    **kwargs : Any
        Additional keyword arguments passed to `Axes3D.plot_surface`.

    Returns
    -------
    Poly3DCollection
        Sphere surface added to the axes.

    Raises
    ------
    ValueError
        If `p` does not contain three elements.
    """
    ax = _get_ax(ax, projection="3d")
    p = vector(p, dim=3)
    r = float(r)

    u = np.linspace(0.0, 2.0 * np.pi, 2 * resolution + 1)
    v = np.linspace(0.0, np.pi, resolution + 1)
    X = p[0] + r * np.outer(np.cos(u), np.sin(v))
    Y = p[1] + r * np.outer(np.sin(u), np.sin(v))
    Z = p[2] + r * np.outer(np.ones_like(u), np.cos(v))

    surf = ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0, **kwargs)
    surf.set_gid("point")
    return surf


def plotsolidarrow(p1: ArrayLike, p2: ArrayLike, ax: Optional[Axes] = None, radius: Optional[float] = None, head_length: Optional[float] = None, head_radius: Optional[float] = None, color: Any = "k", lines: Union[bool, str] = False, alpha: float = 1.0, **kwargs: Any) -> Union[Line2D, Poly3DCollection]:
    """Plot a 2D line-arrow or a solid 3D arrow.

    Parameters
    ----------
    p1 : ArrayLike
        Initial point with shape ``(2,)`` or ``(3,)``.
    p2 : ArrayLike
        Final point with the same shape as `p1`.
    ax : Axes, optional
        Plot axes. Three-dimensional axes are selected for a solid arrow.
    radius : float, optional
        Shaft radius. Defaults to 2 percent of the arrow length.
    head_length : float, optional
        Head length. Defaults to 20 percent of the arrow length.
    head_radius : float, optional
        Head radius. Defaults to twice the shaft radius.
    color : Any, optional
        Matplotlib arrow color, by default ``"k"``.
    lines : bool or str, optional
        For 2D input, draw a line arrow when true or when set to ``"yes"``,
        ``"on"``, ``"true"``, or ``"1"``. Otherwise promote the input to 3D
        and render a solid arrow.
    alpha : float, optional
        Solid-arrow opacity, by default 1.
    **kwargs : Any
        Additional properties passed to `Axes.plot` or `Poly3DCollection`.

    Returns
    -------
    Line2D or Poly3DCollection
        Matplotlib line for a 2D line arrow or `Poly3DCollection` for a solid
        arrow.

    Raises
    ------
    ValueError
        If the points have different dimensions, are not 2D or 3D points, or
        coincide.
    """
    p1 = vector(p1)
    p2 = vector(p2)
    if p1.size != p2.size or p1.size not in (2, 3):
        raise ValueError("p1 and p2 must both contain either 2 or 3 elements")

    was_2d = p1.size == 2
    if was_2d:
        p1 = np.r_[p1, 0.0]
        p2 = np.r_[p2, 0.0]

    d = p2 - p1
    length = np.linalg.norm(d)
    if length == 0:
        raise ValueError("p1 and p2 must be different")

    radius = 0.02 * length if radius is None else float(radius)
    head_length = 0.2 * length if head_length is None else float(head_length)
    head_radius = 2.0 * radius if head_radius is None else float(head_radius)

    use_lines = lines if isinstance(lines, bool) else str(lines).lower() in {"yes", "on", "true", "1"}
    if was_2d and use_lines:
        ax = _get_ax(ax)
        phi = np.arctan2(head_radius, head_length)
        theta = np.arctan2(d[1], d[0])
        x = [p1[0], p2[0], p2[0] - np.cos(theta + phi) * head_length, p2[0], p2[0] - np.cos(theta - phi) * head_length]
        y = [p1[1], p2[1], p2[1] - np.sin(theta + phi) * head_length, p2[1], p2[1] - np.sin(theta - phi) * head_length]
        (line,) = ax.plot(x, y, color=color, linewidth=radius, **kwargs)
        return line

    ax = _get_ax(ax, projection="3d")
    shaft_end = max(0.0, length - head_length)
    n = 20
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    circle_r = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
    circle_h = np.column_stack((head_radius * np.cos(theta), head_radius * np.sin(theta)))

    vertices = [[0.0, 0.0, 0.0], [0.0, 0.0, shaft_end], [0.0, 0.0, length]]
    i_base, i_shaft_cap, i_tip = 0, 1, 2
    base_ring = []
    shaft_ring = []
    head_ring = []
    for xy in circle_r:
        base_ring.append(len(vertices))
        vertices.append([xy[0], xy[1], 0.0])
    for xy in circle_r:
        shaft_ring.append(len(vertices))
        vertices.append([xy[0], xy[1], shaft_end])
    for xy in circle_h:
        head_ring.append(len(vertices))
        vertices.append([xy[0], xy[1], shaft_end])

    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i_base, base_ring[j], base_ring[i]])
        faces.append([base_ring[i], base_ring[j], shaft_ring[j], shaft_ring[i]])
        faces.append([i_shaft_cap, shaft_ring[i], shaft_ring[j]])
        faces.append([shaft_ring[i], shaft_ring[j], head_ring[j], head_ring[i]])
        faces.append([head_ring[i], head_ring[j], i_tip])

    V = np.asarray(vertices, dtype=float)
    R = vz2r(d, out="R")
    V = V @ R.T + p1
    poly_faces = [[V[i] for i in face] for face in faces]
    poly = Poly3DCollection(poly_faces, facecolors=color, edgecolors="none", alpha=alpha, **kwargs)
    poly.set_gid("arrow")
    ax.add_collection3d(poly)
    return poly


def plotbox(p: ArrayLike, R: RotationMatrixType, a: ArrayLike, ax: Optional[Axes] = None, color: Any = "b", alpha: float = 1.0, **kwargs: Any) -> Poly3DCollection:
    """Plot an oriented 3D box.

    Parameters
    ----------
    p : ArrayLike
        Box center with shape ``(3,)``.
    R : RotationMatrixType
        Rotation matrix with shape ``(3, 3)`` defining the box frame.
    a : ArrayLike
        Box half-sizes along the local x-, y-, and z-axes, shape ``(3,)``.
    ax : Axes, optional
        Three-dimensional axes. The current axes are used or created if omitted.
    color : Any, optional
        Matplotlib face color, by default ``"b"``.
    alpha : float, optional
        Face opacity, by default 1.
    **kwargs : Any
        Additional keyword arguments passed to `Poly3DCollection`.

    Returns
    -------
    Poly3DCollection
        Box artist added to the axes.

    Raises
    ------
    ValueError
        If `p`, `R`, or `a` has an unsupported shape.
    """
    ax = _get_ax(ax, projection="3d")
    p = vector(p, dim=3)
    R = matrix(R, shape=(3, 3))
    a = vector(a, dim=3)

    vertices = (
        np.array(
            [
                [1, 1, 1],
                [-1, 1, 1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, -1],
                [1, -1, -1],
            ],
            dtype=float,
        )
        * a
    )
    vertices = vertices @ R.T + p
    faces = (
        (0, 1, 2, 3),
        (4, 7, 6, 5),
        (0, 3, 7, 4),
        (2, 1, 5, 6),
        (3, 2, 6, 7),
        (1, 0, 4, 5),
    )
    box = Poly3DCollection([vertices[list(face)] for face in faces], facecolors=color, edgecolors="none", alpha=alpha, **kwargs)
    box.set_gid("box")
    ax.add_collection3d(box)
    return box


def plotcylinder(p1: ArrayLike, p2: ArrayLike, r: Union[float, ArrayLike], ax: Optional[Axes] = None, color: Any = "b", alpha: float = 1.0, resolution: int = 36, **kwargs: Any) -> Poly3DCollection:
    """Plot a cylinder or truncated cone between two 3D points.

    Parameters
    ----------
    p1, p2 : ArrayLike
        Centers of the first and second end faces, each with shape ``(3,)``.
    r : float or ArrayLike
        Common radius or the two end radii.
    ax : Axes, optional
        Three-dimensional axes. The current axes are used or created if omitted.
    color : Any, optional
        Matplotlib surface color, by default ``"b"``.
    alpha : float, optional
        Surface opacity, by default 1.
    resolution : int, optional
        Number of angular surface segments, by default 36.
    **kwargs : Any
        Additional keyword arguments passed to `Axes3D.plot_surface`.

    Returns
    -------
    Poly3DCollection
        Cylinder or truncated-cone surface added to the axes.

    Raises
    ------
    ValueError
        If either point is not three-dimensional, the points coincide, or `r`
        is neither scalar nor a two-element sequence.
    """
    ax = _get_ax(ax, projection="3d")
    p1 = vector(p1, dim=3)
    p2 = vector(p2, dim=3)
    direction = p2 - p1
    length = np.linalg.norm(direction)
    if length <= np.finfo(float).eps:
        raise ValueError("p1 and p2 must be different")

    radii = np.asarray(r, dtype=float).reshape(-1)
    if radii.size == 1:
        radii = np.repeat(radii, 2)
    if radii.size != 2:
        raise ValueError("r must be scalar or contain 2 elements")

    phi = np.linspace(0, 2 * np.pi, int(resolution) + 1)
    X = np.vstack((radii[0] * np.cos(phi), radii[1] * np.cos(phi)))
    Y = np.vstack((radii[0] * np.sin(phi), radii[1] * np.sin(phi)))
    Z = np.vstack((np.zeros_like(phi), np.full_like(phi, length)))
    points = np.stack((X, Y, Z), axis=-1) @ _rotation_z_to_vector(direction).T + p1
    cylinder = ax.plot_surface(points[..., 0], points[..., 1], points[..., 2], color=color, alpha=alpha, edgecolor="none", **kwargs)
    cylinder.set_gid("cylinder")
    return cylinder


def plotdisc(p: ArrayLike, R: Union[RotationMatrixType, Vector3DType], ax: Optional[Axes] = None, r: float = 1.0, r1: Optional[float] = None, color: Any = "r", alpha: float = 1.0, resolution: int = 36, **kwargs: Any) -> Poly3DCollection:
    """Plot a filled disc or ellipse in 3D.

    Parameters
    ----------
    p : ArrayLike
        Disc center with shape ``(3,)``.
    R : RotationMatrixType or Vector3DType
        Disc rotation matrix with shape ``(3, 3)`` or its normal vector with
        shape ``(3,)``.
    ax : Axes, optional
        Three-dimensional axes. The current axes are used or created if omitted.
    r : float, optional
        Radius along the local x-axis, by default 1.
    r1 : float, optional
        Radius along the local y-axis. Defaults to `r`.
    color : Any, optional
        Matplotlib face color, by default ``"r"``.
    alpha : float, optional
        Face opacity, by default 1.
    resolution : int, optional
        Number of boundary samples, by default 36.
    **kwargs : Any
        Additional keyword arguments passed to `Poly3DCollection`.

    Returns
    -------
    Poly3DCollection
        Disc artist added to the axes.

    Raises
    ------
    ValueError
        If `p` or `R` has an unsupported shape.
    """
    ax = _get_ax(ax, projection="3d")
    p = vector(p, dim=3)
    R = np.asarray(R, dtype=float)
    if R.size == 3:
        R = _rotation_z_to_vector(R)
    else:
        R = matrix(R, shape=(3, 3))
    if r1 is None:
        r1 = r

    angle = np.linspace(0, 2 * np.pi, int(resolution), endpoint=False)
    vertices = np.column_stack((r * np.cos(angle), r1 * np.sin(angle), np.zeros_like(angle))) @ R.T + p
    disc = Poly3DCollection([vertices], facecolors=color, edgecolors="none", alpha=alpha, **kwargs)
    disc.set_gid("disc")
    ax.add_collection3d(disc)
    return disc


def plotellipsoid(x: ArrayLike, r: ArrayLike, ax: Optional[Axes] = None, n: int = 20, color: Any = "b", alpha: float = 1.0, **kwargs: Any) -> Poly3DCollection:
    """Plot an oriented ellipsoid.

    Parameters
    ----------
    x : ArrayLike
        Ellipsoid pose represented as a position ``(3,)``, quaternion ``(4,)``,
        position and quaternion ``(7,)``, rotation matrix ``(3, 3)``, homogeneous
        matrix ``(4, 4)``, or two endpoints ``(2, 3)``. With two endpoints, the
        third radius is replaced by half their distance.
    r : ArrayLike
        Ellipsoid radii along its local axes, shape ``(3,)``.
    ax : Axes, optional
        Three-dimensional axes. The current axes are used or created if omitted.
    n : int, optional
        Number of samples between the poles; twice this number is used around
        the equator, by default 20.
    color : Any, optional
        Matplotlib surface color, by default ``"b"``.
    alpha : float, optional
        Surface opacity, by default 1.
    **kwargs : Any
        Additional keyword arguments passed to `Axes3D.plot_surface`.

    Returns
    -------
    Poly3DCollection
        Ellipsoid surface added to the axes.

    Raises
    ------
    ValueError
        If `x` or `r` has an unsupported shape.
    """
    ax = _get_ax(ax, projection="3d")
    x = np.asarray(x, dtype=float)
    radii = vector(r, dim=3).copy()

    if x.shape == (4, 4):
        p, R = x[:3, 3], x[:3, :3]
    elif x.shape == (7,):
        p, R = map_pose(x=x, out="pR")
    elif x.shape == (3,):
        p, R = x, np.eye(3)
    elif x.shape == (3, 3):
        p, R = np.zeros(3), x
    elif x.shape == (4,):
        p = np.zeros(3)
        R = map_pose(Q=x, out="R")
    elif x.shape == (2, 3):
        direction = x[1] - x[0]
        p = (x[0] + x[1]) / 2
        R = _rotation_z_to_vector(direction)
        radii[2] = np.linalg.norm(direction) / 2
    else:
        raise ValueError("x must have shape (3,), (4,), (7,), (3,3), (4,4), or (2,3)")

    u = np.linspace(0, 2 * np.pi, 2 * int(n) + 1)
    v = np.linspace(0, np.pi, int(n) + 1)
    X = radii[0] * np.outer(np.cos(u), np.sin(v))
    Y = radii[1] * np.outer(np.sin(u), np.sin(v))
    Z = radii[2] * np.outer(np.ones_like(u), np.cos(v))
    points = np.stack((X, Y, Z), axis=-1) @ R.T + p
    ellipsoid = ax.plot_surface(points[..., 0], points[..., 1], points[..., 2], color=color, alpha=alpha, edgecolor="none", **kwargs)
    ellipsoid.set_gid("ellipsoid")
    return ellipsoid


def plotpath(
    p: ArrayLike,
    R: Optional[ArrayLike] = None,
    ax: Optional[Axes] = None,
    color: Any = "b",
    linewidth: float = 1.0,
    patch: Union[bool, str] = False,
    radius: Union[float, ArrayLike] = 0.01,
    ucs_index: Optional[Union[int, ArrayLike]] = None,
    ucs_rot: Optional[RotationMatrixType] = None,
    ucs_length: Union[float, ArrayLike] = 0.01,
    ucs_linewidth: float = 1.0,
    path_handles: Optional[Any] = None,
    **kwargs: Any,
) -> List[Any]:
    """Plot a Cartesian path and optional coordinate frames.

    Parameters
    ----------
    p : ArrayLike
        Positions with shape ``(n, 3)`` or poses with shape ``(n, 7)``. Poses
        contain position followed by a scalar-first quaternion.
    R : ArrayLike, optional
        Rotation matrices with shape ``(n, 3, 3)``. The MATLAB-compatible shape
        ``(3, 3, n)`` is also accepted. Must be omitted when `p` contains poses.
    ax : Axes, optional
        Three-dimensional axes. The current axes are used or created if omitted.
    color : Any, optional
        Matplotlib path color, by default ``"b"``.
    linewidth : float, optional
        Path line width when `patch` is false, by default 1.
    patch : bool or str, optional
        Draw a tubular surface instead of a line. The strings ``"on"``,
        ``"yes"``, ``"true"``, and ``"1"`` also enable the surface.
    radius : float or ArrayLike, optional
        Tube radius, either scalar or one value per path point, by default 0.01.
    ucs_index : int or ArrayLike, optional
        If scalar, number of evenly spaced coordinate frames. Otherwise, exact
        path indices at which frames are drawn.
    ucs_rot : RotationMatrixType, optional
        Additional local rotation applied to every coordinate frame.
    ucs_length : float or ArrayLike, optional
        Coordinate-frame axis length or three axis lengths, by default 0.01.
    ucs_linewidth : float, optional
        Coordinate-frame line width, by default 1.
    path_handles : Any, optional
        Existing path line or sequence whose last line is updated. Only used
        when `patch` is false.
    **kwargs : Any
        Additional keyword arguments passed to `Axes3D.plot` or
        `Axes3D.plot_surface`.

    Returns
    -------
    list
        Path artist followed by any coordinate-frame artists.

    Raises
    ------
    ValueError
        If an input has an unsupported shape or `radius` does not match the path.
    IndexError
        If `ucs_index` contains an invalid path index.
    """
    ax = _get_ax(ax, projection="3d")
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] not in (3, 7):
        raise ValueError("p must have shape (n,3) or (n,7)")
    if len(p) == 0:
        raise ValueError("p must contain at least one path point")

    n = len(p)
    xyz = p[:, :3]
    rotations = R
    if p.shape[1] == 7:
        if R is not None:
            raise ValueError("R must not be supplied when p has shape (n,7)")
        rotations = map_pose(Q=p[:, 3:], out="R")
    elif R is not None:
        rotations = np.asarray(R, dtype=float)
        if rotations.shape == (3, 3, n):
            rotations = np.moveaxis(rotations, 2, 0)
        if rotations.shape != (n, 3, 3):
            raise ValueError("R must have shape (n,3,3) or (3,3,n)")

    if n > 1:
        direction = np.vstack((np.diff(xyz, axis=0), xyz[-1] - xyz[-2]))
    else:
        direction = np.array([[0.0, 0.0, 1.0]])

    handles = []
    use_patch = patch if isinstance(patch, bool) else str(patch).lower() in {"on", "yes", "true", "1"}
    if not use_patch:
        if path_handles is None:
            (path_artist,) = ax.plot(
                xyz[:, 0],
                xyz[:, 1],
                xyz[:, 2],
                color=color,
                linewidth=linewidth,
                **kwargs,
            )
        else:
            if isinstance(path_handles, (list, tuple, np.ndarray)):
                path_artist = path_handles[-1]
            else:
                path_artist = path_handles
            path_artist.set_data(xyz[:, 0], xyz[:, 1])
            path_artist.set_3d_properties(xyz[:, 2])
        handles.append(path_artist)
    else:
        radii = np.asarray(radius, dtype=float)
        if radii.ndim == 0:
            radii = np.full(n, radii.item())
        else:
            radii = radii.reshape(-1)
        if radii.size != n:
            raise ValueError("radius must be scalar or have one value per path point")

        angle = np.linspace(0, 2 * np.pi, 19)
        circle = np.vstack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        X = np.empty((n, 19))
        Y = np.empty_like(X)
        Z = np.empty_like(X)
        for i in range(n):
            path_rotation = _rotation_z_to_vector(direction[i])
            points = path_rotation @ (radii[i] * circle) + xyz[i, :, None]
            X[i], Y[i], Z[i] = points

        path_artist = ax.plot_surface(X, Y, Z, color=color, edgecolor="none", **kwargs)
        path_artist.set_gid("path")
        handles.append(path_artist)

    if ucs_index is not None:
        if np.isscalar(ucs_index):
            if int(ucs_index) > 0:
                indices = np.rint(np.linspace(0, n - 1, int(ucs_index))).astype(int)
            else:
                indices = np.array([], dtype=int)
        else:
            indices = np.asarray(ucs_index, dtype=int).reshape(-1)

        local_rotation = np.eye(3) if ucs_rot is None else matrix(ucs_rot, shape=(3, 3))
        for index in indices:
            if not 0 <= index < n:
                raise IndexError("ucs_index contains an invalid path index")
            path_rotation = _rotation_z_to_vector(direction[index]) if rotations is None else rotations[index]
            frame_rotation = path_rotation @ local_rotation
            if use_patch:
                lengths = np.asarray(ucs_length, dtype=float).reshape(-1)
                if lengths.size == 1:
                    lengths = np.repeat(lengths, 3)
                if lengths.size != 3:
                    raise ValueError("ucs_length must be scalar or contain 3 elements")
                for axis_index, axis_color in enumerate(("r", "g", "b")):
                    endpoint = xyz[index] + frame_rotation[:, axis_index] * lengths[axis_index]
                    handles.append(
                        plotsolidarrow(
                            xyz[index],
                            endpoint,
                            ax=ax,
                            radius=min(lengths[axis_index] * 0.04, ucs_linewidth),
                            head_length=min(lengths[axis_index] * 0.25, ucs_linewidth * 5.0),
                            head_radius=min(lengths[axis_index] * 0.10, ucs_linewidth * 2.0),
                            color=axis_color,
                        )
                    )
                handles.append(plotpoint(xyz[index], min(np.min(lengths * 0.06), ucs_linewidth * 1.25), ax=ax, color="k"))
            else:
                pose = map_pose(p=xyz[index], R=frame_rotation)
                frame_handles, _ = plotucs(pose, ucs_length=ucs_length, ucs_linewidth=ucs_linewidth, ax=ax)
                handles.extend(frame_handles)

    return handles


def plotarrow(p1: Vector3DType, p2: Vector3DType, radius: float = 2, head_length: float = 0.12, head_radius: float = 0.04, color: str = "k", ax: Optional[plt.Axes] = None) -> Tuple[List[Any], plt.Axes]:
    """
    Plot an arrow from point p1 to point p2.

    Draw a lightweight 3D arrow between two points using Matplotlib line primitives.
    The shaft width, head geometry, and color can be tuned to annotate positions and
    directions in trajectory plots.

    Parameters
    ----------
    p1 : Vector3DType
        Initial arrow position (3,).
    p2 : Vector3DType
        Final arrow position (3,).
    radius : float, optional
        Arrow line width in points, by default 2.
    head_length : float, optional
        Relative arrow head length, by default 0.12.
    head_radius : float, optional
        Relative arrow head width, by default 0.04.
    color : str, optional
        Arrow color, by default "k" (black).
    ax : plt.Axes, optional
        Axes to be used for plotting the arrow, by default None.

    Returns
    -------
    hx : list
        Handles of drawn objects (the arrow).
    ax : plt.Axes
        Axes where the arrow has been plotted.

    Raises
    ------
    ValueError
        If input parameters are incorrect.
    """
    if ax is None:
        if plt.get_fignums():
            ax = plt.gca()
        else:
            fig = plt.figure()
            ax = fig.add_subplot(projection="3d")
    if ax.name != "3d":
        raise ValueError("Axes projection is not 3D")

    # Parameters
    p1 = vector(p1, dim=3)
    p2 = vector(p2, dim=3)
    dp = p2 - p1
    dp_norm = np.linalg.norm(dp)
    radius = float(radius)
    if radius <= 0:
        raise ValueError("Arrow line width has to be positive")
    head_length = head_length * dp_norm
    head_radius = head_radius * dp_norm

    if dp_norm > 0:
        direction = dp / dp_norm
        # Select the coordinate axis least aligned with the arrow to obtain a
        # stable perpendicular direction for the arrowhead in 3-D.
        reference = np.eye(3)[np.argmin(np.abs(direction))]
        perpendicular = np.cross(direction, reference)
        perpendicular /= np.linalg.norm(perpendicular)

        head_base = p2 - head_length * direction
        head_1 = head_base + head_radius * perpendicular
        head_2 = head_base - head_radius * perpendicular
        arrow_points = np.vstack((p1, p2, head_1, p2, head_2))
    else:
        arrow_points = np.vstack((p1, p2))

    hx = [ax.plot(arrow_points[:, 0], arrow_points[:, 1], arrow_points[:, 2], color=color, linewidth=radius)]
    return hx, ax


def plotcpos_ori(
    t: TimesType,
    x: Optional[Poses3DType] = None,
    T: Optional[HomogeneousMatricesType] = None,
    p: Optional[ArrayLike] = None,
    R: Optional[RotationMatricesType] = None,
    Q: Optional[QuaternionsType] = None,
    typ: str = "Pos",
    graph: str = "Time",
    grid: bool = True,
    UCS: bool = False,
    label: bool = False,
    alpha: float = 0.1,
    ori_sel: List[int] = [1, 2],
    fig_num: Union[str, int] = "Cartesian poses",
    fig_size: ArrayLike = (9, 6),
    ax: Optional[plt.Axes] = None,
) -> Tuple[List[Any], plt.Axes]:
    """Plot positions or orientations of Cartesian trajecotry

    Visualize a Cartesian trajectory either as time-domain signals or as a 3D curve.
    Position mode shows translational motion, while orientation mode shows quaternion
    components over time or projected orientation paths on a sphere.

    Trajectory is defined by one representation x, t, p, R, Q

    Parameters
    ----------
    t : TimesType
        time (n,)
    x : Poses3DType, optional
        Cartesian trajectory (n, 7), by default None
    T : HomogeneousMatricesType, optional
        Cartesian trajectory (n, 4, 4), by default None
    p : ArrayLike, optional
        Cartesian positions (n, 3), by default None
    R : RotationMatricesType, optional
        Cartesian rotations (n, 3, 3), by default None
    Q : QuaternionsType, optional
        quaternions (n, 4), by default None
    typ : str, optional
        Plot signal selection: positions ("Pos") or orientations ("Ori"), by default "Pos"
    graph : str, optional
        Plot type selection: time signals ("Time") or 3D plots ("3D"), by default "Time"
    grid : bool, optional
        Grid flag, by default True
    UCS : bool, optional
        Plot UCS flag, by default False
    label : bool, optional
        Plot labels for points in 3D, by default False
    alpha : float, optional
        Transparency of sphere grid for orientations, by default 0.1
    ori_sel : List[int], optional
        Selection of two quaternions rotations for 3D plot (1, 2 or 3), by default [1, 2]
    fig_num : str, optional
        Figure identifier, by default 1
    fig_size : ArrayLike, optional
        Figure size, by default (9, 6)
    ax : plt.Axes, optional
        Axes to be used for plot, by default None

    Returns
    -------
    hx : list
        handles of drawn objects
    ax : plt.Axes
        axes where UCS has been ploted

    Raises
    ------
    ValueError
        If the input parameters are invalid.
    """
    t = rbs_type(t)
    x = map_pose(x=x, T=T, p=p, R=R, Q=Q, out="x")
    typ = str(typ).upper()
    graph = str(graph).upper()
    if typ not in ("POS", "ORI"):
        raise ValueError("typ must be either 'Pos' or 'Ori'")
    if graph not in ("TIME", "3D"):
        raise ValueError("graph must be either 'Time' or '3D'")

    if ax is None:
        fig = plt.figure(num=fig_num, figsize=fig_size)
        fig.clear()
        if graph == "3D":
            ax = fig.add_subplot(projection="3d")
        else:
            ax = fig.add_subplot()
    else:
        if graph == "3D":
            if ax.name != "3d":
                raise ValueError("Axes projection is not 3D")
        else:
            if ax.name != "rectilinear":
                raise ValueError("Axes projection is not 2D")
        fig = ax.get_figure()

    hx = []
    if graph == "TIME":
        if typ == "POS":
            hx.append(ax.plot(t, x[:, 0:3]))
            ax.set_ylabel("$p$")
        elif typ == "ORI":
            hx.append(ax.plot(t, x[:, 3:]))
            ax.set_ylabel("$Q$")
        ax.set_xlabel("$t$")
        ax.grid(grid)

    elif graph == "3D":
        if typ == "POS":
            hx.append(ax.plot(x[:, 0], x[:, 1], x[:, 2]))
            if UCS:
                for i in range(x.shape[0]):
                    plotucs(x[i, :], ucs_length=0.04, ax=ax)
            ax.grid(grid)
            ax.axis("equal")
            if label:
                for i in range(x.shape[0]):
                    if i == 0 or not all(x[i, :] == x[i - 1, :]):
                        ax.text(
                            x[i, 0],
                            x[i, 1],
                            x[i, 2],
                            f"$P_{i}$",
                            fontsize=12,
                            verticalalignment="bottom",
                        )
            ax.set_xlabel("$x$", fontsize=12)
            ax.set_ylabel("$y$", fontsize=12)
            ax.set_zlabel("$z$", fontsize=12)
        elif typ == "ORI":
            if grid:
                plotspheregrid(ax=ax, alpha=alpha)
            ax.axis("off")
            ori_sel = np.asarray(ori_sel)
            if ori_sel.shape != (2,) or not np.issubdtype(ori_sel.dtype, np.integer) or np.any((ori_sel < 1) | (ori_sel > 3)) or ori_sel[0] == ori_sel[1]:
                raise ValueError("ori_sel must contain two distinct integers selected from {1, 2, 3}")
            qq = x[:, np.append(3, ori_sel + 3)]
            qq = vecnormalize(qq)
            hx.append(ax.plot(qq[:, 0], qq[:, 1], qq[:, 2]))
            if label:
                pnt = qq * 1.05
                for i in range(pnt.shape[0]):
                    if i == 0 or not np.array_equal(pnt[i, :], pnt[i - 1, :]):
                        hx.append(
                            ax.text(
                                pnt[i, 0],
                                pnt[i, 1],
                                pnt[i, 2],
                                f"$Q_{i}$",
                                fontsize=12,
                                verticalalignment="bottom",
                            )
                        )
    return hx, ax


def plotcpath(
    s: ArrayLike,
    path: Poses3DType,
    points: Optional[Poses3DType] = None,
    auxpoints: Optional[Poses3DType] = None,
    grid: bool = True,
    UCS: bool = True,
    label: bool = True,
    ori_sel: List[int] = [1, 2],
    norm_scale: Union[float, List[float], np.ndarray] = 1.0,
    fig_num: Union[str, int] = "Cartesian path",
    fig_size: ArrayLike = (9, 6),
    **kwargs: Any,
) -> Tuple[List[Any], List[plt.Axes]]:
    """
    Plot positions, orientations, velocities, and accelerations for a Cartesian path vs path parameter.

    Generate a combined overview of a Cartesian path, including 3D position,
    orientation evolution, and derivative signals with respect to the path parameter.
    Optional waypoints, auxiliary points, labels, and UCS frames can be overlaid for
    path debugging.

    Parameters
    ----------
    s : ArrayLike
        Path parameter (n,).
    path : Poses3DType
        Cartesian path (n, 7).
    points : Poses3DType, optional
        Cartesian points used to generate path (m, 7), by default None.
    auxpoints : Poses3DType, optional
        Auxiliary Cartesian points (m, 7), or (m, 3) for position-only paths.
        A single point may also be supplied as a vector. Default is None.
    grid : bool, optional
        Grid flag, by default True.
    UCS : bool, optional
        Plot UCS axes, by default True.
    label : bool, optional
        Label points, by default True.
    ori_sel : List[int], optional
        Selection of two quaternions rotations for 3D plot (1, 2 or 3), by default [1, 2]
    norm_scale : float or list of float or numpy.ndarray, optional
        Scale factors for the displayed path-derivative norm. A scalar
        scales only the orientation part, with position scale equal to 1.
        A two-element list or array specifies ``[position, orientation]``.
        The norm is ``sqrt((sp * ||dp/ds||)**2 + (sr * ||omega_s||)**2)``.
        For a position-only path, only sp is used. Default is 1.
        Factors must be finite and nonnegative; zero excludes a part.
        Component plots and the path itself are not rescaled.
    fig_num : str, optional
        Figure identifier, by default "Cartesian path".
    fig_size : ArrayLike, optional
        Figure size, by default (9, 6)
    ax : plt.Axes, optional
        Axes to be used for plot, by default None.

    Returns
    -------
    hx : list
        Handles of drawn objects (path points, labels, etc.).
    ax : list
        Axes where the plot was drawn.
    """
    position_scale, orientation_scale = parse_norm_scale(norm_scale)

    si = rbs_type(s)
    xi = rbs_type(path)
    xaux = None if auxpoints is None else np.atleast_2d(np.asarray(auxpoints, dtype=float))
    nd = xi.shape[1]

    hx = []
    # 3D positions
    fig_rgt = plt.figure(num=fig_num, figsize=fig_size)
    fig_rgt.clear()
    ax3d = fig_rgt.add_subplot(position=[0.0, 0.5, 0.38, 0.45], projection="3d")
    # ax3d.set_position([0.0, 0.5, 0.45, 0.45])
    if points is not None:
        hx.append(ax3d.plot(points[:, 0], points[:, 1], points[:, 2], "r--", linewidth=2))
    if auxpoints is not None:
        hx.append(ax3d.plot(xaux[:, 0], xaux[:, 1], xaux[:, 2], "c.", markersize=10))
    hx.append(ax3d.plot(xi[:, 0], xi[:, 1], xi[:, 2], "m", linewidth=2))
    # 3D UCS for orientations
    if nd == 7 and UCS:
        if auxpoints is not None:
            for _x in xaux:
                plotucs(_x, ucs_length=0.04, ucs_linewidth=1)
        for _x in xi:
            plotucs(_x, ucs_length=0.025, ucs_linewidth=0.5)
        plotucs(xi[0, :], ucs_length=0.1, ucs_linewidth=2)
    # Labels for points
    if points is not None and label:
        for i in range(points.shape[0]):
            if i == 0 or any(points[i, :3] != points[i - 1, :3]):
                ax3d.text(points[i, 0], points[i, 1], points[i, 2], "$P_" + str(i + 1) + "$")

    ax3d.grid(visible=grid)
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")
    ax3d.set_title("Generated path positions")
    ax3d.axis("equal")

    # 3D Euler angles
    if nd == 7:
        ax3do = fig_rgt.add_subplot(position=[0.0, 0.0, 0.38, 0.4], projection="3d")
        # ax3do.set_position([0.0, 0.0, 0.45, 0.45])
        plotspheregrid(ax=ax3do, alpha=0.1)
        ax3do.axis("off")
        ax3do.set_title("Generated path orientations")
        ori_sel = np.asarray(ori_sel)
        if ori_sel.shape != (2,) or not np.issubdtype(ori_sel.dtype, np.integer) or np.any((ori_sel < 1) | (ori_sel > 3)) or ori_sel[0] == ori_sel[1]:
            raise ValueError("ori_sel must contain two distinct integers selected from {1, 2, 3}")
        if points is not None:
            ptq = vecnormalize(points[:, np.append(3, np.array(ori_sel) + 3)]) * 1.05
            hx.append(ax3do.plot(ptq[:, 0], ptq[:, 1], ptq[:, 2], "r--", linewidth=2))
        if auxpoints is not None:
            qq = vecnormalize(xaux[:, np.append(3, np.array(ori_sel) + 3)]) * 1.05
            hx.append(ax3do.plot(qq[:, 0], qq[:, 1], qq[:, 2], "c.", markersize=10))
        qi = vecnormalize(xi[:, np.append(3, np.array(ori_sel) + 3)]) * 1.04
        hx.append(ax3do.plot(qi[:, 0], qi[:, 1], qi[:, 2], "m", linewidth=2))

        if points is not None and label:
            for i in range(points.shape[0]):
                if i == 0 or any(ptq[i, :] != ptq[i - 1, :]):
                    ax3do.text(ptq[i, 0], ptq[i, 1], ptq[i, 2], "$Q_" + str(i + 1) + "$")

    # Path responses versis s
    _dx = 0.22
    _dy = 0.20
    _x0 = 0.45
    _y0 = 0.04
    _xd = 0.30
    _yd = 0.25

    sid = gradientPath(si)
    if nd == 7:
        xid = gradientCartesianPath(xi, si)
        nxid = np.sqrt((orientation_scale * np.linalg.norm(xid[:, 3:], axis=1)) ** 2 + (position_scale * np.linalg.norm(xid[:, :3], axis=1)) ** 2)
    else:
        xid = gradientPath(xi, si)
        nxid = np.abs(position_scale) * np.linalg.norm(xid, axis=1)
    # sidd = gradientPath(sid)
    xidd = gradientPath(xid, si)

    axs1 = fig_rgt.add_subplot(position=[_x0, _y0 + _yd * 3, _dx, _dy])
    hx.append(axs1.plot(si, sid, **kwargs))
    axs1.set_ylim([0, np.max(sid) * 1.1])
    axs1.grid(visible=grid)
    axs1.set_ylabel("$\\Delta s$")

    axs2 = fig_rgt.add_subplot(position=[_x0 + _xd, _y0 + _yd * 3, _dx, _dy])
    hx.append(axs2.plot(si, nxid, **kwargs))
    axs2.set_ylim([0, np.max(nxid) * 1.1])
    axs2.grid(visible=grid)
    axs2.set_ylabel("$\\|\\dot x\\|$")

    axs3 = fig_rgt.add_subplot(position=[_x0, _y0 + _yd * 2, _dx, _dy])
    hx.append(axs3.plot(si, xi[:, :3], **kwargs))
    axs3.grid(visible=grid)
    axs3.set_ylabel("$p$")

    axs4 = fig_rgt.add_subplot(position=[_x0, _y0 + _yd * 1, _dx, _dy])
    hx.append(axs4.plot(si, xid[:, :3], **kwargs))
    hx.append(axs4.plot(si, np.linalg.norm(xid[:, :3], axis=1), "k--"))
    axs4.grid(visible=grid)
    axs4.set_ylabel("$\\dot p$")

    axs5 = fig_rgt.add_subplot(position=[_x0, _y0, _dx, _dy])
    hx.append(axs5.plot(si, xidd[:, :3], **kwargs))
    axs5.grid(visible=grid)
    axs5.set_ylabel("$\\ddot p$")

    if nd == 7:
        axs6 = fig_rgt.add_subplot(position=[_x0 + _xd, _y0 + _yd * 2, _dx, _dy])
        hx.append(axs6.plot(si, xi[:, 3:], **kwargs))
        axs6.grid(visible=grid)
        axs6.set_ylabel("$Q$")

        axs7 = fig_rgt.add_subplot(position=[_x0 + _xd, _y0 + _yd * 1, _dx, _dy])
        hx.append(axs7.plot(si, xid[:, 3:], **kwargs))
        hx.append(axs7.plot(si, np.linalg.norm(xid[:, 3:], axis=1), "k--"))
        axs7.grid(visible=grid)
        axs7.set_ylabel("$\\omega$")

        axs8 = fig_rgt.add_subplot(position=[_x0 + _xd, _y0, _dx, _dy])
        hx.append(axs8.plot(si, xidd[:, 3:], **kwargs))
        axs8.grid(visible=grid)
        axs8.set_ylabel("$\\dot \\omega$")

    ax = []
    ax.append(ax3d)
    if nd == 7:
        ax.append(ax3do)
    ax.append(axs1)
    ax.append(axs2)
    ax.append(axs3)
    ax.append(axs4)
    ax.append(axs5)
    if nd == 7:
        ax.append(axs6)
        ax.append(axs7)
        ax.append(axs8)
    return hx, ax


def plotctraj(
    t: TimesType,
    xt: Poses3DType,
    xdt: Optional[Velocities3DType] = None,
    xddt: Optional[Accelerations3DType] = None,
    *,
    grid: bool = True,
    fig_num: Union[str, int] = "Cartesian trajectory",
    fig_size: ArrayLike = (9, 6),
    ax: Optional[np.ndarray] = None,
    **kwargs,
) -> Tuple[List[Any], np.ndarray]:
    """
    Plot positions, orientations, velocities, and accelerations for Cartesian trajectory.

    Plot a Cartesian trajectory and its first and second derivatives in aligned
    subplots. If velocity and acceleration are not provided, they are estimated
    numerically from the trajectory and time vector.

    Parameters
    ----------
    t : TimesType
        Time array (n,).
    xt : Poses3DType
        Cartesian position trajectory (n, 7).
    xdt : Velocities3DType, optional
        Cartesian velocity trajectory (n, 6). If omitted, it is estimated from
        ``xt``, by default None.
    xddt : Accelerations3DType, optional
        Cartesian acceleration trajectory (n, 6). If omitted, it is estimated
        from ``xdt``, by default None.
    grid : bool, optional
        Grid flag, by default True.
    fig_num : str or int, optional
        Figure identifier, by default "Cartesian trajectory".
    fig_size : ArrayLike, optional
        Figure size, by default (9, 6)
    ax : np.ndarray, optional
        Axes used for plotting, with shape (3, 2) for pose trajectories or
        (3,) for position trajectories, by default None.
    **kwargs : optional
        Additional arguments passed to plot commands.

    Returns
    -------
    hx : list
        Handles of drawn objects.
    ax : np.ndarray
        Axes of subplots.
    """
    t = vector(t)
    xt = rbs_type(xt)
    nd = xt.shape[1]
    hx = []
    if nd == 7:
        if ax is None:
            fig = plt.figure(num=fig_num, figsize=fig_size)
            fig.clear()
            ax = fig.subplots(3, 2)
        else:
            if ax.shape != (3, 2):
                raise ValueError("Axes have to represent (3, 2) subplots")

        if xdt is None:
            xdt = gradientCartesianPath(xt, t)
        else:
            xdt = rbs_type(xdt)
        if xddt is None:
            xddt = gradientPath(xdt, t)
        else:
            xddt = rbs_type(xddt)

        hx.append(ax[0, 0].plot(t, xt[:, :3], **kwargs))
        ax[0, 0].grid(visible=grid)
        # ax[0, 0].set_xlabel("$t$")
        ax[0, 0].set_ylabel("$p$")

        hx.append(ax[1, 0].plot(t, xdt[:, :3], **kwargs))
        ax[1, 0].grid(visible=grid)
        # ax[1, 0].set_xlabel("$t$")
        ax[1, 0].set_ylabel("$\\dot p$")

        hx.append(ax[2, 0].plot(t, xddt[:, :3], **kwargs))
        ax[2, 0].grid(visible=grid)
        ax[2, 0].set_xlabel("$t$")
        ax[2, 0].set_ylabel("$\\ddot p$")

        hx.append(ax[0, 1].plot(t, xt[:, 3:], **kwargs))
        ax[0, 1].grid(visible=grid)
        # ax[0, 1].set_xlabel("$t$")
        ax[0, 1].set_ylabel("$Q$")

        hx.append(ax[1, 1].plot(t, xdt[:, 3:], **kwargs))
        ax[1, 1].grid(visible=grid)
        # ax[1, 1].set_xlabel("$t$")
        ax[1, 1].set_ylabel("$\\omega$")

        hx.append(ax[2, 1].plot(t, xddt[:, 3:], **kwargs))
        ax[2, 1].grid(visible=grid)
        ax[2, 1].set_xlabel("$t$")
        ax[2, 1].set_ylabel("$\\dot \\omega$")

    else:
        if ax is None:
            fig = plt.figure(num=fig_num)
            fig.clear()
            ax = fig.subplots(3, 1)
        else:
            if ax.shape != (3,):
                raise ValueError("Axes have to represent (3,) subplots")

        if xdt is None:
            xdt = gradientPath(xt, t)
        else:
            xdt = rbs_type(xdt)
        if xddt is None:
            xddt = gradientPath(xdt, t)
        else:
            xddt = rbs_type(xddt)

        hx.append(ax[0].plot(t, xt[:, :3], **kwargs))
        ax[0].grid(visible=grid)
        # ax[0].set_xlabel("$t$")
        ax[0].set_ylabel("$p$")

        hx.append(ax[1].plot(t, xdt[:, :3], **kwargs))
        ax[1].grid(visible=grid)
        # ax[1].set_xlabel("$t$")
        ax[1].set_ylabel("$\\dot p$")

        hx.append(ax[2].plot(t, xddt[:, :3], **kwargs))
        ax[2].grid(visible=grid)
        ax[2].set_xlabel("$t$")
        ax[2].set_ylabel("$\\ddot p$")

    plt.tight_layout()
    return hx, ax


def plotpathpoints(x: Optional[Poses3DType] = None, T: Optional[HomogeneousMatricesType] = None, p: Optional[ArrayLike] = None, label: bool = False, fig_num: Union[str, int] = "Path", fig_size: ArrayLike = (9, 6), ax: Optional[plt.Axes] = None, **kwargs: Any) -> Tuple[List[Any], plt.Axes]:
    """
    Plot the path points of a Cartesian trajectory.

    Draw Cartesian sample points as a dashed 3D path with point markers. Optional
    labels help identify the original path points or waypoints that define the motion.

    Parameters
    ----------
    x : Poses3DType, optional
        Cartesian trajectory (n, 7), by default None.
    T : HomogeneousMatricesType, optional
        Cartesian trajectory (n, 4, 4), by default None.
    p : ArrayLike, optional
        Cartesian positions (n, 3), by default None.
    label : bool, optional
        Label points, by default False.
    fig_num : str, optional
        Figure identifier, by default "Path".
    fig_size : ArrayLike, optional
        Figure size, by default (9, 6)
    ax : plt.Axes, optional
        Axes to be used for plot, by default None.
    **kwargs : optional
        Additional arguments passed to the path line plot.

    Returns
    -------
    hx : list
        Handles of drawn objects (points).
    ax : plt.Axes
        Axes where the points were plotted.
    """
    if ax is None:
        fig = plt.figure(num=fig_num, figsize=fig_size)
        fig.clear()
        ax = fig.add_subplot(projection="3d")
    if ax.name != "3d":
        raise ValueError("Axes projection is not 3D")

    points = map_pose(x=x, T=T, p=p, out="p")
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[0] <= 1 or points.shape[1] != 3:
        raise ValueError("At least two Cartesian path points are required")
    hx = []
    line_kwargs = {"color": "r", "linestyle": "--", "linewidth": 2}
    line_kwargs.update(kwargs)
    hx.append(ax.plot(points[:, 0], points[:, 1], points[:, 2], **line_kwargs))
    hx.append(ax.plot(points[:, 0], points[:, 1], points[:, 2], "c.", markersize=10))
    ax.axis("equal")
    if label:
        for i in range(points.shape[0]):
            if i == 0 or any(points[i, :3] != points[i - 1, :3]):
                hx.append(
                    ax.text(
                        points[i, 0],
                        points[i, 1],
                        points[i, 2],
                        "$P_" + str(i + 1) + "$",
                    )
                )
    return hx, ax


def plotwrench(t: TimesType, FTt: WrenchType, grid: bool = True, ax: Optional[np.ndarray] = None, fig_num: Union[str, int] = "Task forces", fig_size: ArrayLike = (9, 6), **kwargs: Any) -> Tuple[List[Any], np.ndarray]:
    """
    Plot force and torque signals over time.

    Plot the force and torque components of a wrench in separate subplots so task-space
    loads can be inspected over time.

    Parameters
    ----------
    t : TimesType
        Time (n,).
    FTt : WrenchType
        Force and torque signals (n, 6).
    grid : bool, optional
        Grid flag, by default True.
    fig_num : str, optional
        Figure identifier, by default "Task forces".
    fig_size : ArrayLike, optional
        Figure size, by default (9, 6)
    ax : np.ndarray, optional
        Axes used for plotting, with shape (2,), by default None.
    **kwargs : optional
        Additional arguments passed to plot commands.

    Returns
    -------
    hx : list
        Handles of drawn objects.
    ax : np.ndarray
        Axes of subplots.
    """
    t = vector(t)
    FTt = rbs_type(FTt)

    hx = []
    if ax is None:
        fig = plt.figure(num=fig_num, figsize=fig_size)
        fig.clear()
        ax = fig.subplots(2, 1)
    else:
        if ax.shape != (2,):
            raise ValueError("Axes have to represent (2,) subplots")

    hx.append(ax[0].plot(t, FTt[:, :3], **kwargs))
    ax[0].grid(visible=grid)
    ax[0].set_xlabel("$t$")
    ax[0].set_ylabel("$F$")

    hx.append(ax[1].plot(t, FTt[:, 3:], **kwargs))
    ax[1].grid(visible=grid)
    ax[1].set_xlabel("$t$")
    ax[1].set_ylabel("$T$")

    return hx, ax


def plotjtraj(
    t: TimesType,
    qt: JointPathType,
    qdt: Optional[JointPathType] = None,
    qddt: Optional[JointPathType] = None,
    *,
    grid: bool = True,
    ax: Optional[np.ndarray] = None,
    fig_num: Union[str, int] = "Joint trajectory",
    fig_size: ArrayLike = (9, 6),
    **kwargs,
) -> Tuple[List[Any], np.ndarray]:
    """
    Plot positions, velocities, and accelerations for joint trajectory.

    Visualize joint motion together with velocity and acceleration profiles. Missing
    derivative signals are estimated numerically from the supplied joint trajectory.

    Parameters
    ----------
    t : TimesType
        Time (n,).
    qt : JointPathType
        Joint position trajectory (n, nj).
    qdt : JointPathType, optional
        Joint velocity trajectory (n, nj). If omitted, it is estimated from
        ``qt``, by default None.
    qddt : JointPathType, optional
        Joint acceleration trajectory (n, nj). If omitted, it is estimated from
        ``qdt``, by default None.
    grid : bool, optional
        Grid flag, by default True.
    fig_num : str or int, optional
        Figure identifier, by default "Joint trajectory".
    fig_size : ArrayLike, optional
        Figure size, by default (9, 6)
    ax : np.ndarray, optional
        List of axes to be used for plot (3,), by default None.
    **kwargs : optional
        Additional arguments passed to plot commands.

    Returns
    -------
    hx : list
        Handles of drawn objects.
    ax : np.ndarray
        Axes of subplots.
    """
    t = vector(t)
    qt = rbs_type(qt)
    if qdt is None:
        qdt = gradientPath(qt, t)
    else:
        qdt = rbs_type(qdt)
    if qddt is None:
        qddt = gradientPath(qdt, t)
    else:
        qddt = rbs_type(qddt)

    hx = []
    if ax is None:
        fig = plt.figure(num=fig_num, figsize=fig_size)
        fig.clear()
        ax = fig.subplots(3, 1)
    else:
        if ax.shape != (3,):
            raise ValueError("Axes have to represent (3, ) subplots")

    hx.append(ax[0].plot(t, qt, **kwargs))
    ax[0].grid(visible=grid)
    # ax[0].set_xlabel("$t$")
    ax[0].set_ylabel("$q$")

    hx.append(ax[1].plot(t, qdt, **kwargs))
    ax[1].grid(visible=grid)
    # ax[1].set_xlabel("$t$")
    ax[1].set_ylabel("$\\dot q$")

    hx.append(ax[2].plot(t, qddt, **kwargs))
    ax[2].grid(visible=grid)
    ax[2].set_xlabel("$t$")
    ax[2].set_ylabel("$\\ddot q$")

    plt.tight_layout()
    return hx, ax


def plotjctraj(
    t: TimesType,
    qt: JointPathType,
    xt: Poses3DType,
    qdt: Optional[JointPathType] = None,
    xdt: Optional[Velocities3DType] = None,
    *,
    grid: bool = True,
    ax: Optional[np.ndarray] = None,
    fig_num: Union[str, int] = "Joint and task trajectory",
    fig_size: ArrayLike = (12, 4),
    **kwargs,
) -> Tuple[List[Any], np.ndarray]:
    """
    Plot positions, orientations, and velocities for joint and task trajectory.

    Show joint-space and Cartesian-space signals side by side so manipulator motion can
    be compared with the resulting task-space path and velocity behavior.

    Parameters
    ----------
    t : TimesType
        Time (n,).
    qt : JointPathType
        Joint position trajectory (n, nj).
    xt : Poses3DType
        Cartesian pose trajectory (n, 7).
    qdt : JointPathType, optional
        Joint velocity trajectory (n, nj). If omitted, it is estimated from
        ``qt``, by default None.
    xdt : Velocities3DType, optional
        Cartesian velocity trajectory (n, 6). If omitted, it is estimated from
        ``xt``, by default None.
    grid : bool, optional
        Grid flag, by default True.
    fig_num : str or int, optional
        Figure identifier, by default "Joint and task trajectory".
    fig_size : ArrayLike, optional
        Figure size, by default (12, 4)
    ax : np.ndarray, optional
        Axes to be used for plotting, with shape (2, 3), by default None.
    **kwargs : optional
        Additional arguments passed to plot commands.

    Returns
    -------
    hx : list
        Handles of drawn objects.
    ax : np.ndarray
        Axes of subplots.
    """
    t = vector(t)
    qt = rbs_type(qt)
    xt = rbs_type(xt)
    if xt.shape[1] != 7:
        raise ValueError("xt is not Cartesian path!")

    if qdt is None:
        qdt = gradientPath(qt, t)
    else:
        qdt = rbs_type(qdt)
    if xdt is None:
        xdt = gradientCartesianPath(xt, t)
    else:
        xdt = rbs_type(xdt)

    hx = []
    if ax is None:
        fig = plt.figure(num=fig_num, figsize=fig_size)
        fig.clear()
        ax = fig.subplots(2, 3)
    else:
        if ax.shape != (2, 3):
            raise ValueError("Axes have to represent (2, 3) subplots")

    hx.append(ax[0, 0].plot(t, qt, **kwargs))
    ax[0, 0].grid(visible=grid)
    ax[0, 0].set_xlabel("$t$")
    ax[0, 0].set_ylabel("$q$")

    hx.append(ax[1, 0].plot(t, qdt, **kwargs))
    ax[1, 0].grid(visible=grid)
    ax[1, 0].set_xlabel("$t$")
    ax[1, 0].set_ylabel("$\\dot q$")

    hx.append(ax[0, 1].plot(t, xt[:, :3], **kwargs))
    ax[0, 1].grid(visible=grid)
    ax[0, 1].set_xlabel("$t$")
    ax[0, 1].set_ylabel("$p$")

    hx.append(ax[1, 1].plot(t, xdt[:, :3], **kwargs))
    ax[1, 1].grid(visible=grid)
    ax[1, 1].set_xlabel("$t$")
    ax[1, 1].set_ylabel("$\\dot p$")

    hx.append(ax[0, 2].plot(t, xt[:, 3:], **kwargs))
    ax[0, 2].grid(visible=grid)
    ax[0, 2].set_xlabel("$t$")
    ax[0, 2].set_ylabel("$Q$")

    hx.append(ax[1, 2].plot(t, xdt[:, 3:], **kwargs))
    ax[1, 2].grid(visible=grid)
    ax[1, 2].set_xlabel("$t$")
    ax[1, 2].set_ylabel("$\\omega$")

    plt.tight_layout()
    return hx, ax


def plot_circle(r: float = 1, center: ArrayLike = (0, 0), color: str = "b", linestyle: str = "-", linewidth: float = 2) -> None:
    """
    Plots a circle with a given radius and center using Matplotlib.

    Draw a 2D circle on the current axes using a sampled parametric curve. The radius,
    center, color, line style, and line width can all be customized.

    Parameters
    ----------
    r : float, optional
        Radius of the circle. Defaults to 1.
    center : ArrayLike, optional
        Coordinates of the circle center (x, y). Defaults to (0,0).
    color : str, optional
        Color of the circle. Defaults to 'b' (blue).
    linestyle : str, optional
        Line style for the circle. Defaults to '-'.
    linewidth : float, optional
        Width of the circle line. Defaults to 2.

    Returns
    -------
    None
        This function has no return value. It draws the circle on the current axes.
    """
    theta = np.linspace(0, 2 * np.pi, 300)  # Generate 300 points around the circle
    x = center[0] + r * np.cos(theta)  # X coordinates
    y = center[1] + r * np.sin(theta)  # Y coordinates

    plt.plot(x, y, color=color, linestyle=linestyle, linewidth=linewidth)


def linkxaxes(ax: Optional[Sequence[plt.Axes]] = None) -> None:
    """
    Share the x-axis between all axes in the list.

    Link the x-limits of multiple subplots so zooming or panning one axis updates the
    others. If no axes are provided, all axes in the current figure are linked.

    Parameters
    ----------
    ax : Sequence[plt.Axes], optional
        List of axes, by default None (link all subplots in current figure).

    Returns
    -------
    None
        This function has no return value. It links the x-axes of the given axes.
    """
    if ax is None:
        ax = plt.gcf().axes
    if len(ax) == 0:
        return
    parent = ax[0]
    for i in range(1, len(ax)):
        ax[i].sharex(parent)


def display_images(images: Sequence[Union[OpenCVIntImageType, NumpyIntImageType, NumpyFloatImageType]], bgr2rgb: bool = False) -> None:
    """
    Display a collection of images in a near-square grid.

    Arrange a list of images into a compact grid for quick visual inspection. The
    layout is chosen automatically to be close to square, and OpenCV-style BGR images
    can optionally be converted to RGB before display.

    The function arranges the given images into a grid whose number of rows
    and columns is chosen to be as close to square as possible. Each image is
    rendered using a grayscale colormap and axes are hidden.

    Parameters
    ----------
    images : Sequence[OpenCVIntImageType | NumpyIntImageType | NumpyFloatImageType]
        A sequence of 2D (H, W) or 3D (H, W, C) NumPy arrays representing images.
        Images are displayed in the order provided.
    bgr2rgb : bool, optional
        Convert 3-channel OpenCV BGR images to RGB before display, by default False.

    Returns
    -------
    None
        This function has no return value. It renders the images using
        Matplotlib.

    Notes
    -----
    The grid dimensions are computed as:

    - ``cols = ceil(sqrt(N))``
    - ``rows = ceil(N / cols)``

    where ``N`` is the number of images.
    """
    N = len(images)
    cols = math.ceil(math.sqrt(N))
    if cols == 0:
        rows = 1
    else:
        rows = math.ceil(N / cols)

    for i, img in enumerate(images):
        if bgr2rgb and img.ndim == 3 and img.shape[2] == 3:
            img = img[:, :, ::-1]
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img, cmap="gray")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def latex_to_image(text, fontsize=24, color="black", dpi=100, padding=4):
    fig = Figure(figsize=(1, 1), dpi=dpi)
    FigureCanvasAgg(fig)
    fig.patch.set_alpha(0)

    fig.text(0, 0, text, fontsize=fontsize, color=color, va="baseline", ha="left")

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=padding / dpi)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGBA")
    image.load()
    buffer.close()
    return image
