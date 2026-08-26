"""Utility helpers for working with Python MuJoCo models and data.

This module provides convenience functions for querying MuJoCo model
structure, navigating bodies, geoms, and sites, accessing keyframes and actuator
ranges, and performing environment-distance or collision checks.

Copyright (c) 2024- Jozef Stefan Institute

Authors: Leon Zlajpah.
"""

from typing import Iterable, Sequence, Tuple, List, Union, SupportsInt, Optional, Dict, Any
import numpy as np
from copy import copy
import xml.etree.ElementTree as ET
from robotblockset.transformations import map_pose

try:
    import mujoco
except Exception as e:
    raise ModuleNotFoundError(f"{e}\nMuJoCo not installed. \nYou can install MuJoCo through pip:\n   pip install mujoco") from None

# Constants
BODY = mujoco.mjtObj.mjOBJ_BODY
GEOM = mujoco.mjtObj.mjOBJ_GEOM
SITE = mujoco.mjtObj.mjOBJ_SITE
JOINT = mujoco.mjtObj.mjOBJ_JOINT
KEY = mujoco.mjtObj.mjOBJ_KEY
ACTUATOR = mujoco.mjtObj.mjOBJ_ACTUATOR

CONNECT = mujoco.mjtEq.mjEQ_CONNECT
WELD = mujoco.mjtEq.mjEQ_WELD


def save_state_to_keyframe(model: mujoco.MjModel, data: mujoco.MjData, k: int, time: Optional[float] = None, include_act: bool = True, include_mocap: bool = True) -> None:
    """
    Save the current simulator state into an existing MuJoCo keyframe slot.

    Copies ``data`` fields into the model’s keyframe arrays at index ``k``:
    simulation time, generalized position/velocity (``qpos``, ``qvel``), and
    optionally actuator activations (``act``) and mocap poses
    (``mocap_pos``, ``mocap_quat``).

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model containing the keyframe storage.
    data : mujoco.MjData
        Current simulator data whose state will be stored.
    k : int
        Keyframe index in ``[0, model.nkey)`` to overwrite.
    time : float, optional
        Timestamp to store in the keyframe. If ``None`` (default), uses
        ``data.time``.
    include_act : bool, optional
        If ``True`` (default) and the model has actuators (``model.na > 0``),
        store ``data.act`` in ``model.key_act``.
    include_mocap : bool, optional
        If ``True`` (default) and the model has mocap bodies (``model.nmocap > 0``),
        store mocap positions and orientations in ``model.key_mpos`` and
        ``model.key_mquat``.

    Raises
    ------
    IndexError
        If ``k`` is outside ``[0, model.nkey)``.

    Notes
    -----
    - The number of keyframes (``model.nkey``) is fixed by the MJCF; you cannot
      add new keyframes at runtime—only overwrite existing ones.
    - Controls (``ctrl``) are **not** part of keyframes.

    Returns
    -------
    None
        This method overwrites the selected keyframe in place.
    """
    if not (0 <= k < model.nkey):
        raise IndexError(f"keyframe index {k} out of range [0, {model.nkey})")

    na, nm = model.na, model.nmocap

    # time
    model.key_time[k] = data.time if time is None else float(time)

    # generalized position/velocity
    model.key_qpos[k, :] = data.qpos
    model.key_qvel[k, :] = data.qvel

    # activations (if any actuators with dynamics)
    if include_act and na > 0:
        model.key_act[k, :] = data.act

    # mocap bodies (if any)
    if include_mocap and nm > 0:
        model.key_mpos[k, :] = data.mocap_pos.ravel()
        model.key_mquat[k, :] = data.mocap_quat.ravel()


def get_keyframe_qpos(model: mujoco.MjModel, name: str) -> np.ndarray:
    """
    Retrieve the ``qpos`` vector stored in a named keyframe.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model containing keyframes.
    name : str
        Keyframe name as defined in the MJCF (``<key name="...">``).

    Returns
    -------
    numpy.ndarray
        A copy of the generalized positions ``qpos`` stored in the keyframe.

    Raises
    ------
    RuntimeError
        If a keyframe with the given ``name`` is not found.
    """
    key_id = mujoco.mj_name2id(model, KEY, name)
    if key_id < 0:
        raise RuntimeError(f"Keyframe '{name}' not found")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    return data.qpos.copy()


def get_robot_joints_data(model: mujoco.MjModel, joint_names: Sequence[str]) -> Tuple[List[int], np.ndarray]:
    """
    Collect qpos addresses and joint bounds for a list of named 1-DoF joints.

    Parameters
    ----------
    model : mujoco.MjModel
        MuJoCo model.
    joint_names : Sequence[str]
        Names of joints to include (order defines the state-vector order).

    Returns
    -------
    qaddr : list of int
        Indices into `data.qpos` for each joint (length = n_joints).
    bounds : (n_joints, 2) ndarray of float
        Lower/upper bounds per joint; unlimited hinge/slide get sane defaults.

    Raises
    ------
    ValueError
        If any joint name is not found in the model.
    """
    qaddr: List[int] = []
    bounds: List[Tuple[float, float]] = []
    for jn in joint_names:
        jid = mujoco.mj_name2id(model, JOINT, jn)
        if jid < 0:
            raise ValueError(f"Joint '{jn}' not found.")
        lo, hi = model.jnt_range[jid]
        if lo == 0.0 and hi == 0.0:
            # Unlimited in XML/defaults -> fall back by joint type
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
                lo, hi = -np.pi, np.pi
            else:  # slide (1-DoF)
                lo, hi = -1.0, 1.0
        qaddr.append(int(model.jnt_qposadr[jid]))
        bounds.append((float(lo), float(hi)))
    return qaddr, np.asarray(bounds, dtype=float)


def get_body_id(model: mujoco.MjModel, name_or_id: Union[int, str]) -> int:
    """
    Resolve a body name or id to an integer id.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str]
        Body identifier as an integer id or body name.

    Returns
    -------
    int
        Body id.

    Raises
    ------
    ValueError
        If a name is provided and not found.
    """
    if isinstance(name_or_id, int):
        return int(name_or_id)
    bid = mujoco.mj_name2id(model, BODY, name_or_id)
    if bid < 0:
        raise ValueError(f"Body '{name_or_id}' not found")
    return bid


def get_body_children(model: mujoco.MjModel, name_or_id: Union[int, str]) -> List[int]:
    """
    Direct child bodies (ids) of a given body.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str]
        Parent body identifier as an integer id or body name.

    Returns
    -------
    list of int
        Child body ids (may be empty).
    """
    bid = get_body_id(model, name_or_id)
    child_ids = np.where(model.body_parentid == bid)[0]
    return child_ids[child_ids != bid].astype(int).tolist()


def get_root_body_of_body(model: mujoco.MjModel, name_or_id: Union[int, str, Iterable[Union[int, str]]], del_dup: bool = True) -> List[int]:
    """
    Root body ids of the non-world tree containing the given body/bodies.

    The root body is the highest ancestor below worldbody. If the input body is
    itself directly under worldbody, that body id is returned.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str, Iterable[Union[int, str]]]
        One body identifier or an iterable of body identifiers.
    del_dup : bool, optional
        If `True`, remove duplicates when multiple bodies are passed.

    Returns
    -------
    list of int
        Root body ids.

    Raises
    ------
    ValueError
        If worldbody is passed, since it has no non-world root body.
    """

    def _root_for_one(b) -> int:
        bid = get_body_id(model, b)
        if bid == 0:
            raise ValueError("Worldbody has no non-world root body")

        cur = bid
        parent = int(model.body_parentid[cur])
        while parent != 0:
            cur = parent
            parent = int(model.body_parentid[cur])
        return cur

    if isinstance(name_or_id, Iterable) and not isinstance(name_or_id, (str, bytes)):
        out: List[int] = []
        for b in name_or_id:
            out.append(_root_for_one(b))
        if del_dup:
            seen: set[int] = set()
            out = [b for b in out if (b not in seen and not seen.add(b))]
        return out
    else:
        return [_root_for_one(name_or_id)]


def get_body_descendants(model: mujoco.MjModel, name_or_id: Union[int, str, Iterable[Union[int, str]]], include_self: bool = False, del_dup: bool = True) -> List[int]:
    """
    All descendant body ids for one or more roots.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str, Iterable[Union[int, str]]]
        Root body identifier or iterable of root body identifiers.
    include_self : bool, optional
        If `True`, include each root body in the result.
    del_dup : bool, optional
        If `True`, avoid duplicates if subtrees overlap.

    Returns
    -------
    list of int
        Descendant body ids (order: DFS).
    """
    # Normalize roots
    if isinstance(name_or_id, Iterable) and not isinstance(name_or_id, (str, bytes)):
        roots = [get_body_id(model, b) for b in name_or_id]
    else:
        roots = [get_body_id(model, name_or_id)]

    # Build adjacency
    children = [[] for _ in range(model.nbody)]
    for b in range(model.nbody):
        p = int(model.body_parentid[b])
        if p >= 0 and p != b:
            children[p].append(b)

    out: List[int] = []
    seen: set[int] = set()
    for root in roots:
        stack = [root] if include_self else children[root].copy()
        while stack:
            cur = stack.pop()
            if del_dup and cur in seen:
                continue
            out.append(cur)
            if del_dup:
                seen.add(cur)
            stack.extend(children[cur])
    return out


def get_body_names(model: mujoco.MjModel, ids: Iterable[int]) -> List[str]:
    """
    Map body IDs to names, falling back to ``'bodyN'`` if unnamed.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    ids : Iterable[int]
        Body IDs to resolve.

    Returns
    -------
    list of str
        Resolved body names in the same order as ``ids``. For unnamed bodies,
        the placeholder ``'body{N}'`` is returned where ``N`` is the body ID.
    """
    names: List[str] = []
    for b in ids:
        n = mujoco.mj_id2name(model, BODY, int(b))
        names.append(n if n is not None else f"body{int(b)}")
    return names


def get_geoms_of_body(model: mujoco.MjModel, name_or_id: Union[int, str, Iterable[Union[int, str]]], del_dup: bool = True) -> List[int]:
    """
    Geom ids directly attached to the given body/bodies (no descendants).

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str, Iterable[Union[int, str]]]
        One body identifier or an iterable of body identifiers.
    del_dup : bool, optional
        If `True`, remove duplicates when multiple bodies are passed.

    Returns
    -------
    list of int
        Geom ids.
    """

    def _geoms_for_one(b) -> List[int]:
        bid = get_body_id(model, b)
        start = int(model.body_geomadr[bid])
        count = int(model.body_geomnum[bid])
        return list(range(start, start + count))

    if isinstance(name_or_id, Iterable) and not isinstance(name_or_id, (str, bytes)):
        out: List[int] = []
        for b in name_or_id:
            out.extend(_geoms_for_one(b))
        if del_dup:
            seen: set[int] = set()
            out = [g for g in out if (g not in seen and not seen.add(g))]
        return out
    else:
        return _geoms_for_one(name_or_id)


def get_site_id(model: mujoco.MjModel, name_or_id: Union[int, str]) -> int:
    """
    Resolve a site name or id to an integer site ID.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str]
        Site identifier as an integer id or site name.

    Returns
    -------
    int
        Site id.

    Raises
    ------
    ValueError
        If a site with the given name does not exist.
    """
    if isinstance(name_or_id, int):
        if not (0 <= name_or_id < model.nsite):
            raise ValueError(f"site index {name_or_id} out of range [0, {model.nsite})")
        return int(name_or_id)
    sid = mujoco.mj_name2id(model, SITE, name_or_id)
    if sid < 0:
        raise ValueError(f"Site '{name_or_id}' not found")
    return sid


def get_sites_of_body(model: mujoco.MjModel, name_or_id: Union[int, str, Iterable[Union[int, str]]], del_dup: bool = True) -> List[int]:
    """
    Sorted site ids directly attached to the given body/bodies (no descendants).

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str, Iterable[Union[int, str]]]
        One body identifier or an iterable of body identifiers.
    del_dup : bool, optional
        If `True`, remove duplicates when multiple bodies are passed.

    Returns
    -------
    list of int
        Sorted site ids.
    """

    def _sites_for_one(b) -> List[int]:
        bid = get_body_id(model, b)
        return np.where(model.site_bodyid == bid)[0].astype(int).tolist()

    if isinstance(name_or_id, Iterable) and not isinstance(name_or_id, (str, bytes)):
        out: List[int] = []
        for b in name_or_id:
            out.extend(_sites_for_one(b))
        if del_dup:
            out = list(set(out))
        return sorted(out)
    else:
        return sorted(_sites_for_one(name_or_id))


def get_all_geoms_for_tree_with_site(model: mujoco.MjModel, site_id: Union[int, str]) -> List[int]:
    """
    List all geoms in the non-world body tree containing a site.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    site_id : Union[int, str]
        Site id or name.

    Returns
    -------
    list of int
        Geom ids attached to the root body containing ``site_id`` and all of
        that root body's descendants.
    """
    sid = get_site_id(model, site_id)
    if not (0 <= sid < model.nsite):
        raise ValueError(f"site index {sid} out of range [0, {model.nsite})")

    body_id = int(model.site_bodyid[sid])
    root_body_id = get_root_body_of_body(model, body_id)[0]
    body_tree_ids = get_body_descendants(model, root_body_id, include_self=True, del_dup=True)
    return get_geoms_of_body(model, body_tree_ids, del_dup=True)


def _free_joint_addresses(model: mujoco.MjModel, body_id: int) -> Optional[Tuple[int, int]]:
    """
    Return qpos/qvel addresses for the free joint attached to a body.

    Returns ``None`` if the body has no free joint.
    """
    if not 0 <= body_id < model.nbody:
        raise ValueError(f"body index {body_id} out of range [0, {model.nbody})")

    jadr = int(model.body_jntadr[body_id])
    jnum = int(model.body_jntnum[body_id])
    for jid in range(jadr, jadr + jnum):
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])

    return None


def move_free_body(model: mujoco.MjModel, data: mujoco.MjData, body_id: Union[int, str], pose: Any) -> None:
    """
    Move a body controlled by a free joint to a target pose.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    data : mujoco.MjData
        MuJoCo runtime data associated with ``model``.
    body_id : Union[int, str]
        Body id or name. If the body has no free joint, no action is taken.
    pose : Any
        Target body pose as a 7D pose ``[px, py, pz, qw, qx, qy, qz]`` or a
        4x4 homogeneous transformation matrix.

    Raises
    ------
    ValueError
        If ``body_id`` is invalid or ``pose`` is not a supported shape.
    """
    bid = get_body_id(model, body_id)
    addresses = _free_joint_addresses(model, bid)
    if addresses is None:
        return
    qposadr, qveladr = addresses

    pose_arr = np.asarray(pose, dtype=float)
    if pose_arr.shape == (4, 4):
        x = map_pose(T=pose_arr, out="x")
    elif pose_arr.shape == (7,):
        x = map_pose(x=pose_arr, out="x")
    else:
        raise ValueError(f"Pose shape {pose_arr.shape} not supported")

    data.qpos[qposadr : qposadr + 3] = x[:3]
    data.qpos[qposadr + 3 : qposadr + 7] = x[3:]
    data.qvel[qveladr : qveladr + 6] = 0.0
    mujoco.mj_forward(model, data)


def check_object_weld(model: mujoco.MjModel, data: mujoco.MjData, body_id: Union[int, str], recursive: bool = True) -> List[int]:
    """
    List active weld equality constraints involving sites in a body subtree.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    data : mujoco.MjData
        MuJoCo runtime data associated with ``model``.
    body_id : Union[int, str]
        Body id or name defining the object tree.
    recursive : bool, optional
        If ``True`` (default), also include active weld equality constraints
        connected through recursively welded object trees.

    Returns
    -------
    list of int
        Active weld equality ids whose first or second site belongs to the
        body subtree rooted at ``body_id``. If ``recursive`` is ``True``, ids
        from recursively connected welded object trees are included too.
    """

    def _site_ids_in_tree(root_body_id: int) -> set[int]:
        body_tree_ids = get_body_descendants(model, root_body_id, include_self=True, del_dup=True)
        return set(get_sites_of_body(model, body_tree_ids, del_dup=True))

    def _direct_welds_for_sites(site_ids: set[int]) -> List[int]:
        if not site_ids:
            return []

        direct_weld_ids: List[int] = []
        for eid in range(model.neq):
            if int(data.eq_active[eid]) == 0:
                continue

            eq = model.equality(eid)
            if int(eq.type[0]) != int(WELD):
                continue

            site1_id = int(eq.obj1id[0])
            site2_id = int(eq.obj2id[0])
            if site1_id in site_ids or site2_id in site_ids:
                direct_weld_ids.append(eid)

        return direct_weld_ids

    root_body_id = get_body_id(model, body_id)
    if not recursive:
        return _direct_welds_for_sites(_site_ids_in_tree(root_body_id))

    weld_ids: List[int] = []
    seen_weld_ids: set[int] = set()
    visited_body_roots: set[int] = set()
    pending_body_roots: List[int] = [root_body_id]

    while pending_body_roots:
        current_body_root = pending_body_roots.pop(0)
        if current_body_root in visited_body_roots:
            continue
        visited_body_roots.add(current_body_root)

        site_ids = _site_ids_in_tree(current_body_root)
        for eid in _direct_welds_for_sites(site_ids):
            if eid not in seen_weld_ids:
                weld_ids.append(eid)
                seen_weld_ids.add(eid)

            eq = model.equality(eid)
            for site_id in (int(eq.obj1id[0]), int(eq.obj2id[0])):
                if site_id in site_ids or not (0 <= site_id < model.nsite):
                    continue

                next_body_id = int(model.site_bodyid[site_id])
                if next_body_id == 0:
                    continue
                next_body_root = get_root_body_of_body(model, next_body_id)[0]
                if next_body_root not in visited_body_roots:
                    pending_body_roots.append(next_body_root)

    return weld_ids


def weld_objects(model: mujoco.MjModel, data: mujoco.MjData, eq_id: Union[int, str]) -> None:
    """
    Align two weld sites and activate the weld equality constraint.

    The equality is expected to be a site-based weld where ``eq_obj1id`` is the
    fixed site and ``eq_obj2id`` is the object site. The object body is resolved
    from ``model.site_bodyid[eq_obj2id]``, then the non-world root body of that
    tree is moved so the object site matches the fixed site before the weld is
    activated.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    data : mujoco.MjData
        MuJoCo runtime data associated with ``model``.
    eq_id : Union[int, str]
        Weld equality id or name.

    Raises
    ------
    ValueError
        If the equality is not a weld or the object root body cannot be moved
        through a free joint.
    """

    eq = model.equality(eq_id)
    eid = int(eq.id)

    if int(eq.type[0]) != int(WELD):
        raise ValueError(f"Equality {eq_id!r} is not a weld")

    fixed_site_id = int(eq.obj1id[0])
    object_site_id = int(eq.obj2id[0])
    if not (0 <= fixed_site_id < model.nsite):
        raise ValueError(f"fixed site id {fixed_site_id} from equality {eq_id!r} is invalid")
    if not (0 <= object_site_id < model.nsite):
        raise ValueError(f"object site id {object_site_id} from equality {eq_id!r} is invalid")

    object_body_id = int(model.site_bodyid[object_site_id])
    object_root_body_id = get_root_body_of_body(model, object_body_id)[0]

    data.eq_active[eid] = 0
    mujoco.mj_forward(model, data)

    p_body = np.asarray(data.body(object_root_body_id).xpos, dtype=float).copy()
    R_body = np.asarray(data.body(object_root_body_id).xmat, dtype=float).reshape(3, 3).copy()
    p_object_site = np.asarray(data.site_xpos[object_site_id], dtype=float).copy()
    R_object_site = np.asarray(data.site_xmat[object_site_id], dtype=float).reshape(3, 3).copy()
    p_fixed_site = np.asarray(data.site_xpos[fixed_site_id], dtype=float).copy()
    R_fixed_site = np.asarray(data.site_xmat[fixed_site_id], dtype=float).reshape(3, 3).copy()

    R_body_to_site = R_body.T @ R_object_site
    p_body_to_site = R_body.T @ (p_object_site - p_body)

    R_body_new = R_fixed_site @ R_body_to_site.T
    p_body_new = p_fixed_site - R_body_new @ p_body_to_site

    move_free_body(model, data, object_root_body_id, map_pose(p=p_body_new, R=R_body_new))
    data.eq_active[eid] = 1
    mujoco.mj_forward(model, data)


def weld_all_objects(model: mujoco.MjModel, data: mujoco.MjData, body_id: Union[int, str]) -> List[int]:
    """
    Recursively weld all active object welds starting from a root body.

    Traversal follows the site-based weld convention used by ``weld_objects``:
    ``eq.obj1id`` is the fixed/parent site and ``eq.obj2id`` is the object/child
    site that gets moved into alignment. Only active weld constraints are
    considered.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    data : mujoco.MjData
        MuJoCo runtime data associated with ``model``.
    body_id : Union[int, str]
        Root body id or name from which recursive welding starts.

    Returns
    -------
    list of int
        Weld equality ids processed in traversal order.
    """

    def _site_ids_in_tree(root_body_id: int) -> set[int]:
        body_tree_ids = get_body_descendants(model, root_body_id, include_self=True, del_dup=True)
        return set(get_sites_of_body(model, body_tree_ids, del_dup=True))

    processed_weld_ids: List[int] = []
    processed_weld_set: set[int] = set()
    visited_roots: set[int] = set()

    def _weld_from(root_body_id: int) -> None:
        if root_body_id in visited_roots:
            return
        visited_roots.add(root_body_id)

        site_ids = _site_ids_in_tree(root_body_id)
        if not site_ids:
            return

        for eid in check_object_weld(model, data, root_body_id, recursive=False):
            if eid in processed_weld_set:
                continue

            eq = model.equality(eid)
            if int(eq.type[0]) != int(WELD):
                continue

            fixed_site_id = int(eq.obj1id[0])
            object_site_id = int(eq.obj2id[0])

            if fixed_site_id not in site_ids:
                continue
            if not (0 <= object_site_id < model.nsite):
                continue

            object_body_id = int(model.site_bodyid[object_site_id])
            object_root_body_id = get_root_body_of_body(model, object_body_id)[0]
            if object_root_body_id in visited_roots:
                continue

            weld_objects(model, data, eid)
            processed_weld_ids.append(eid)
            processed_weld_set.add(eid)
            _weld_from(object_root_body_id)

    _weld_from(get_body_id(model, body_id))
    return processed_weld_ids


def geoms_of_welded_objects(model: mujoco.MjModel, data: mujoco.MjData, body_id: Union[int, str]) -> List[int]:
    """
    List geoms of all objects recursively welded to a root body tree.

    Traversal follows active site-based welds where ``eq.obj1id`` belongs to
    the current object tree and ``eq.obj2id`` belongs to the next welded object.
    The geoms of ``body_id`` itself are not included.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    data : mujoco.MjData
        MuJoCo runtime data associated with ``model``.
    body_id : Union[int, str]
        Root body id or name from which welded objects are discovered.

    Returns
    -------
    list of int
        Geom ids of all recursively welded child object trees.
    """

    def _site_ids_in_tree(root_body_id: int) -> set[int]:
        body_tree_ids = get_body_descendants(model, root_body_id, include_self=True, del_dup=True)
        return set(get_sites_of_body(model, body_tree_ids, del_dup=True))

    geom_ids: List[int] = []
    seen_geoms: set[int] = set()
    visited_roots: set[int] = set()
    processed_welds: set[int] = set()

    def _add_geoms(root_body_id: int) -> None:
        body_tree_ids = get_body_descendants(model, root_body_id, include_self=True, del_dup=True)
        for geom_id in get_geoms_of_body(model, body_tree_ids, del_dup=True):
            if geom_id not in seen_geoms:
                geom_ids.append(geom_id)
                seen_geoms.add(geom_id)

    def _collect_from(root_body_id: int) -> None:
        if root_body_id in visited_roots:
            return
        visited_roots.add(root_body_id)

        site_ids = _site_ids_in_tree(root_body_id)
        if not site_ids:
            return

        for eid in check_object_weld(model, data, root_body_id, recursive=False):
            if eid in processed_welds:
                continue

            eq = model.equality(eid)
            if int(eq.type[0]) != int(WELD):
                continue

            fixed_site_id = int(eq.obj1id[0])
            object_site_id = int(eq.obj2id[0])
            if fixed_site_id not in site_ids:
                continue
            if not (0 <= object_site_id < model.nsite):
                continue

            object_body_id = int(model.site_bodyid[object_site_id])
            object_root_body_id = get_root_body_of_body(model, object_body_id)[0]
            if object_root_body_id in visited_roots:
                continue

            processed_welds.add(eid)
            _add_geoms(object_root_body_id)
            _collect_from(object_root_body_id)

    _collect_from(get_body_id(model, body_id))
    return geom_ids


def get_geom_names(model: mujoco.MjModel, geom_ids: Iterable[SupportsInt]) -> List[str]:
    """
    Map geom IDs to names, falling back to ``'geomN'`` if unnamed.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    geom_ids : Iterable[SupportsInt]
        Geom IDs to resolve.

    Returns
    -------
    list of str
        Resolved geom names in the same order as ``geom_ids``. For unnamed geoms,
        the placeholder ``'geom{N}'`` is returned where ``N`` is the geom ID.
    """
    out: List[str] = []
    for gid in geom_ids:
        n = mujoco.mj_id2name(model, GEOM, int(gid))
        out.append(n if n is not None else f"geom{int(gid)}")
    return out


def get_geom_id(model: mujoco.MjModel, name_or_id: Union[int, str]) -> int:
    """
    Resolve a geom name or id to an integer geom ID.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str]
        Geom identifier: an existing geom ID (int) or geom name (str).

    Returns
    -------
    int
        Geom ID.

    Raises
    ------
    ValueError
        If a geom with the given name does not exist.
    """
    if isinstance(name_or_id, int):
        return int(name_or_id)
    gid = mujoco.mj_name2id(model, GEOM, name_or_id)
    if gid < 0:
        raise ValueError(f"Geom '{name_or_id}' not found")
    return gid


def get_body_of_geom(model: mujoco.MjModel, name_or_id: Union[int, str], return_name: bool = False) -> Union[int, str]:
    """
    Get the body that owns a given geom.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    name_or_id : Union[int, str]
        Geom id or name.
    return_name : bool, optional
        If True, return the body name instead of id.

    Returns
    -------
    int or str
        Body id (default) or body name if `return_name=True`.
    """
    gid = get_geom_id(model, name_or_id)
    bid = int(model.geom_bodyid[gid])
    if return_name:
        nm = mujoco.mj_id2name(model, BODY, bid)
        return nm if nm is not None else f"body{bid}"
    return bid


def get_bodies_of_geoms(model: mujoco.MjModel, geoms: Iterable[Union[int, str]], return_names: bool = False) -> List[Union[int, str]]:
    """
    Vectorized version: get bodies for multiple geoms.

    Parameters
    ----------
    model : mujoco.MjModel
        mujoco.MjModel
    geoms : Iterable[Union[int, str]]
        Geom ids/names.
    return_names : bool, optional
        If True, return body names.

    Returns
    -------
    list of int or str
        Body ids (default) or names.
    """
    out: List[Union[int, str]] = []
    for g in geoms:
        out.append(get_body_of_geom(model, g, return_name=return_names))
    return out


def get_joints_under_body(model: mujoco.MjModel, parent_body: Union[int, str]) -> Tuple[List[str], List[int]]:
    """
    Return a list of all joint names in the subtree rooted at the given body.

    Parameters
    ----------
    model : mujoco.MjModel
        mujoco.MjModel
    parent_body_name_or_id : int or str
        Name or id of the root body (e.g. "Panda" or 1).

    Returns
    -------
    Tuple[List[str], List[int]]
        Names of all joints in that subtree (excluding unnamed joints).
    """
    root_bid = get_body_id(model, parent_body)

    joint_names: List[str] = []
    joint_ids: List[int] = []

    def collect(bid: int):
        # joints attached to this body
        jadr = model.body_jntadr[bid]
        jnum = model.body_jntnum[bid]

        for jid in range(jadr, jadr + jnum):
            name = mujoco.mj_id2name(model, JOINT, jid)
            joint_ids.append(jid)
            if name:
                joint_names.append(name)
            else:
                # even unnamed joints get an id; we still record the id
                joint_names.append("")

        # recurse into children
        for child_bid in get_body_children(model, bid):
            collect(child_bid)

    collect(root_bid)
    return joint_names, joint_ids


def get_actuators_for_joints(model: mujoco.MjModel, robot_name: Optional[str] = None, joints: Optional[Union[List[str], List[int]]] = None) -> Tuple[List[str], List[int]]:
    """
    Return actuator names and IDs for the robot defined either by:
      - robot_name (body subtree), or
      - joints (list of joint names or list of joint IDs).

    Parameters
    ----------
    model : mujoco.MjModel
        mujoco.MjModel
    robot_name : str, optional
        Name of the root body of the robot. If provided, joints_under_body is used.
    joints : Union[List[str], List[int]], optional
        List of joint names or joint IDs.

    Returns
    -------
    actuator_names : list[str]
    actuator_ids   : list[int]

    Raises
    ------
    ValueError if neither robot_name nor joints is provided.
    """

    if joints is None and robot_name is None:
        raise ValueError("Either robot_name or joints must be provided.")

    if joints is not None:
        if len(joints) == 0:
            raise ValueError("joints list must not be empty.")

        if isinstance(joints[0], str):
            # joint names → joint IDs
            joint_ids = []
            for jn in joints:
                jid = mujoco.mj_name2id(model, JOINT, jn)
                if jid < 0:
                    raise ValueError(f"Joint '{jn}' not found in model.")
                joint_ids.append(jid)
        else:
            joint_ids = list(map(int, joints))
    else:
        # Use robot_name: extract joints from subtree
        _, joint_ids = get_joints_under_body(model, robot_name)

    # Convert to set for fast lookup
    joint_ids_set = set(joint_ids)

    actuator_names: List[str] = []
    actuator_ids: List[int] = []

    for aid in range(model.nu):
        # actuator_trnid[aid][0] → joint id used by actuator
        jid = model.actuator_trnid[aid][0]

        if jid in joint_ids_set:
            actuator_ids.append(aid)
            name = mujoco.mj_id2name(model, ACTUATOR, aid)
            actuator_names.append(name if name else "")

    return actuator_names, actuator_ids


def min_body_env_distance_x(model: mujoco.MjModel, data: mujoco.MjData, body_name_or_id: Union[int, str], distmax: Optional[float] = None, env_geom_ids: Optional[Sequence[int]] = None) -> Tuple[float, Optional[Tuple[int, int]], Optional[np.ndarray]]:
    """
    Minimal signed distance between all geoms of one body and a set of
    'environment' geoms (defaults to all geoms not in this body).

    Parameters
    ----------
    model : mujoco.MjModel
        mujoco.MjModel
    data : mujoco.MjData
        mujoco.MjData
    body_name_or_id : Union[int, str]
        Body whose geoms we treat as 'robot body'.
    distmax : float, optional
        Max distance searched; defaults to 2 * model.stat.extent.
    env_geom_ids : Sequence[int], optional
        Explicit list of environment geom ids. If None, all geoms whose
        body != this body are used.

    Returns
    -------
    mindist : float
        Smallest signed distance (margin-subtracted).
    pair : (int, int) or None
        (geom_id_body, geom_id_env) that attains the minimum, or None.
    fromto : np.ndarray or None
        Segment [x1,y1,z1,x2,y2,z2] in world coordinates, or None.
    """
    data = copy(data)

    if distmax is None:
        distmax = float(model.stat.extent) * 2.0

    # Body id + all geoms directly attached (use your helper)
    body_id = get_body_id(model, body_name_or_id)
    body_geom_ids = get_geoms_of_body(model, body_id)

    # Default environment: all geoms not attached to this body
    if env_geom_ids is None:
        env_geom_ids = [g for g in range(model.ngeom) if model.geom_bodyid[g] != body_id]

    mindist = distmax
    best_pair: Optional[Tuple[int, int]] = None
    best_fromto: Optional[np.ndarray] = None

    fromto = np.zeros(6, dtype=float)

    # print(f"Computing min distance between body {body_name_or_id} geoms {body_geom_ids} and env geoms {env_geom_ids}")
    for g_body in body_geom_ids:
        for g_env in env_geom_ids:
            d = mujoco.mj_geomDistance(model, data, g_body, g_env, distmax, fromto)
            if d < mindist:
                mindist = d
                best_pair = (g_body, g_env)
                best_fromto = fromto.copy()
                # print(f"New min dist: {mindist} between geoms {best_pair} ffromto {best_fromto}")

    if best_pair is None:
        return distmax, None, None

    return mindist, best_pair, best_fromto


def min_robot_env_distance_x(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_roots: Union[int, str, Iterable[Union[int, str]]],
    distmax: Optional[float] = None,
    exclude_bodies: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    env_bodies: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> tuple[float, Optional[Dict[str, Any]], Optional[np.ndarray]]:
    """
    Compute the minimal signed distance between robot and environment geoms.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    data : mujoco.MjData
        MuJoCo runtime data associated with `model`.
    robot_roots : Union[int, str, Iterable[Union[int, str]]]
        Root body identifier, body name, or iterable of roots defining the
        robot subtree. All descendant bodies are included in the robot set.
    distmax : float, optional
        Maximum distance to search. If `None`, defaults to
        ``2 * model.stat.extent``.
    exclude_bodies : Union[int, str, Iterable[Union[int, str]]], optional
        Body identifier, body name, or iterable of bodies excluded from the
        default environment set.
    env_bodies : Union[int, str, Iterable[Union[int, str]]], optional
        Explicit body identifier, body name, or iterable of bodies that define
        the environment. When provided, this overrides the default environment
        construction based on `exclude_bodies`.

    Returns
    -------
    mindist : float
        Smallest signed distance between any robot geom and any environment
        geom.
    argmin : dict or None
        Metadata describing the minimizing pair, or `None` if no environment
        geoms are available. The dictionary contains the robot body id and
        name, together with the minimizing robot and environment geom ids.
    fromto : np.ndarray or None
        World-coordinate segment ``[x1, y1, z1, x2, y2, z2]`` returned by the
        MuJoCo distance query, or `None` when no pair is found.
    """
    data = copy(data)

    if distmax is None:
        distmax = float(model.stat.extent) * 2.0

    # -- Helper: convert name/id/iterable -> body-id set ------------------------
    def to_body_ids(x) -> set[int]:
        if x is None:
            return set()
        if isinstance(x, (int, str)):
            return {get_body_id(model, x)}
        ids = set()
        for elem in x:
            ids.add(get_body_id(model, elem))
        return ids

    excluded_body_ids = to_body_ids(exclude_bodies)
    explicit_env_body_ids = to_body_ids(env_bodies)

    # -- 1) Robot bodies (descendants of roots) ---------------------------------
    if isinstance(robot_roots, Iterable) and not isinstance(robot_roots, (str, bytes)):
        robot_body_list: list[int] = []
        for root in robot_roots:
            robot_body_list.extend(get_body_descendants(model, root, include_self=True, del_dup=False))
        robot_bodies = set(robot_body_list)
    else:
        robot_bodies = set(get_body_descendants(model, robot_roots, include_self=True, del_dup=True))

    # -- 2) Environment bodies ---------------------------------------------------
    if env_bodies is not None:
        # User explicitly defines environment
        env_bodies_set = explicit_env_body_ids
    else:
        # Default environment = all bodies except robot and exclude_bodies
        env_bodies_set = {b for b in range(model.nbody) if b not in robot_bodies and b not in excluded_body_ids}

    # -- 3) Environment geoms ---------------------------------------------------
    env_geom_ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in env_bodies_set]

    if not env_geom_ids:
        return distmax, None, None

    # -- 4) Loop over robot bodies, find minimal distance ------------------------
    global_min = distmax
    global_argmin: Optional[Dict[str, Any]] = None
    global_fromto: Optional[np.ndarray] = None

    for b in robot_bodies:
        d, pair, fromto = min_body_env_distance_x(
            model,
            data,
            body_name_or_id=b,
            distmax=global_min,
            env_geom_ids=env_geom_ids,
        )

        if pair is None:
            continue

        if d < global_min:
            global_min = d
            geom_robot, geom_env = pair
            global_argmin = {
                "body_id": int(b),
                "body_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b),
                "geom_robot": int(geom_robot),
                "geom_env": int(geom_env),
            }
            global_fromto = fromto.copy() if fromto is not None else None

    return global_min, global_argmin, global_fromto


def min_body_env_distance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name_or_id: Union[int, str],
    distmax: Optional[float] = None,
    env_bodies: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    contype: Optional[int] = None,
) -> Tuple[float, Optional[Tuple[int, int]], Optional[np.ndarray]]:
    """
    Minimal signed distance between all geoms of one body and geoms belonging
    to a set of environment bodies.

    Parameters
    ----------
    model : mujoco.MjModel
        mujoco.MjModel
    data : mujoco.MjData
        mujoco.MjData
    body_name_or_id : Union[int, str]
        The body whose geoms form the 'robot side' of the distance query.
    distmax : float, optional
        Max distance to search; defaults to 2 * model.stat.extent.
    env_bodies : Union[int, str, Iterable[Union[int, str]]], optional
        Bodies that define the environment. If None, all bodies except this
        body are treated as environment.
    contype : int, optional
        If None, all geom pairs are considered (pure geometric distance).
        If an int bitmask, only geom pairs that *could* collide according to
        MuJoCo's contact filtering (contype/conaffinity) and that involve this
        bit are considered.

    Returns
    -------
    mindist : float
        Smallest signed distance (margin-subtracted).
    pair : (int, int) or None
        (geom_id_body, geom_id_env) that attains the minimum, or None.
    fromto : np.ndarray or None
        Segment [x1,y1,z1,x2,y2,z2] in world coordinates, or None.
    """
    data = copy(data)

    if distmax is None:
        distmax = float(model.stat.extent) * 2.0

    # --- Robot body and its geoms ---
    body_id = get_body_id(model, body_name_or_id)
    body_geom_ids = get_geoms_of_body(model, body_id)

    # --- Environment bodies -> IDs ---
    def to_body_ids(x) -> set[int]:
        if x is None:
            return set()
        if isinstance(x, (int, str)):
            return {get_body_id(model, x)}
        ids: set[int] = set()
        for b in x:
            ids.add(get_body_id(model, b))
        return ids

    if env_bodies is None:
        env_body_ids = {b for b in range(model.nbody) if b != body_id}
    else:
        env_body_ids = to_body_ids(env_bodies)
        # Make sure we don't include the body itself as environment
        if body_id in env_body_ids:
            env_body_ids.remove(body_id)

    # --- Environment geoms ---
    env_geom_ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in env_body_ids]

    if not env_geom_ids or not body_geom_ids:
        return distmax, None, None

    mindist = distmax
    best_pair: Optional[Tuple[int, int]] = None
    best_fromto: Optional[np.ndarray] = None

    fromto = np.zeros(6, dtype=float)

    for g_body in body_geom_ids:
        for g_env in env_geom_ids:
            # Optional contact-filtering via contype/conaffinity
            if contype is not None:
                # Require that at least one geom uses this contype bit
                if (model.geom_contype[g_body] & contype) == 0 and (model.geom_contype[g_env] & contype) == 0:
                    continue

                # Require that the pair *could* collide according to MuJoCo
                if (model.geom_contype[g_body] & model.geom_conaffinity[g_env]) == 0 and (model.geom_contype[g_env] & model.geom_conaffinity[g_body]) == 0:
                    continue

            d = mujoco.mj_geomDistance(model, data, g_body, g_env, distmax, fromto)
            if d == 0.0 and not np.all(fromto[:3] - fromto[3:] == 0.0):
                # mj_geomDistance returns 0.0 and zero segment when distance > distmax
                continue
            if d < mindist:
                mindist = d
                best_pair = (g_body, g_env)
                best_fromto = fromto.copy()
                # print(f"New min dist: {mindist} between geoms {best_pair} fromto {best_fromto} dist: {best_fromto[:3] - best_fromto[3:]}")

    if best_pair is None:
        return distmax, None, None

    return mindist, best_pair, best_fromto


def min_robot_env_distance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot_roots: Union[int, str, Iterable[Union[int, str]]],
    distmax: Optional[float] = None,
    exclude_bodies: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    env_bodies: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
    contype: Optional[int] = None,
) -> Tuple[float, Optional[Dict[str, Any]], Optional[np.ndarray]]:
    """
    Compute the minimal signed distance between robot and environment geoms.

    Parameters
    ----------
    model : mujoco.MjModel
        Loaded MuJoCo model.
    data : mujoco.MjData
        MuJoCo runtime data associated with `model`.
    robot_roots : Union[int, str, Iterable[Union[int, str]]]
        Root body identifier, body name, or iterable of roots defining the
        robot subtree. All descendant bodies are included in the robot set.
    distmax : float, optional
        Maximum distance to search. If `None`, defaults to
        ``2 * model.stat.extent``.
    exclude_bodies : Union[int, str, Iterable[Union[int, str]]], optional
        Body identifier, body name, or iterable of bodies excluded from the
        default environment set.
    env_bodies : Union[int, str, Iterable[Union[int, str]]], optional
        Explicit body identifier, body name, or iterable of bodies that define
        the environment. When provided, this overrides the default environment
        construction based on `exclude_bodies`.
    contype : int, optional
        Optional contact-type bitmask used to restrict the tested geom pairs to
        those that could collide according to MuJoCo contact filtering.

    Returns
    -------
    mindist : float
        Smallest signed distance between any robot geom and any environment
        geom.
    argmin : dict or None
        Metadata describing the minimizing pair, or `None` if no valid pair is
        found. The dictionary contains the robot body id and name, together
        with the minimizing robot and environment geom ids.
    fromto : np.ndarray or None
        Closest-point segment ``[x1, y1, z1, x2, y2, z2]`` in world coordinates,
        or `None` if no valid pair is found.

    Notes
    -----
    Environment bodies are selected as follows:

    - If `env_bodies` is provided, only those bodies are treated as the
      environment.
    - Otherwise, the environment consists of all bodies except the robot
      subtree and any bodies listed in `exclude_bodies`.

    If `contype` is provided, only geom pairs compatible with MuJoCo
    `contype`/`conaffinity` filtering are considered.
    """
    data = copy(data)

    if distmax is None:
        distmax = float(model.stat.extent) * 2.0

    # -- Helpers ---------------------------------------------------------------
    def to_body_ids(x) -> set[int]:
        if x is None:
            return set()
        if isinstance(x, (int, str)):
            return {get_body_id(model, x)}
        ids: set[int] = set()
        for b in x:
            ids.add(get_body_id(model, b))
        return ids

    excluded_body_ids = to_body_ids(exclude_bodies)
    explicit_env_body_ids = to_body_ids(env_bodies)

    # -- 1) Robot bodies (descendants of robot_roots) --------------------------
    if isinstance(robot_roots, Iterable) and not isinstance(robot_roots, (str, bytes)):
        robot_body_list: list[int] = []
        for root in robot_roots:
            robot_body_list.extend(get_body_descendants(model, root, include_self=True, del_dup=False))
        robot_bodies = set(robot_body_list)
    else:
        robot_bodies = set(get_body_descendants(model, robot_roots, include_self=True, del_dup=True))

    # -- 2) Environment bodies -------------------------------------------------
    if env_bodies is not None:
        env_bodies_set = explicit_env_body_ids
    else:
        env_bodies_set = {b for b in range(model.nbody) if b not in robot_bodies and b not in excluded_body_ids}

    if not env_bodies_set or not robot_bodies:
        return distmax, None, None

    # -- 3) Loop over robot bodies, find global min ----------------------------
    global_min = distmax
    global_argmin: Optional[Dict[str, Any]] = None
    global_fromto: Optional[np.ndarray] = None

    for b in robot_bodies:
        d, pair, fromto = min_body_env_distance(
            model,
            data,
            body_name_or_id=b,
            distmax=global_min,  # shrink search radius progressively
            env_bodies=env_bodies_set,
            contype=contype,
        )

        if pair is None:
            continue

        if d < global_min:
            global_min = d
            geom_robot, geom_env = pair
            global_argmin = {
                "body_id": int(b),
                "body_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b),
                "geom_robot": int(geom_robot),
                "geom_env": int(geom_env),
            }
            global_fromto = fromto.copy() if fromto is not None else None

    return global_min, global_argmin, global_fromto


def check_collisions(q: Sequence[float], model: mujoco.MjModel, data: mujoco.MjData, robot_geoms_ids: Iterable[int], qaddr: Sequence[int], clearance: float = 0.0) -> bool:
    """
    Check whether a configuration produces any contact closer than `clearance`
    involving the specified robot geoms.

    Parameters
    ----------
    q : Sequence[float]
        Joint vector; order must match `qaddr`.
    model : mujoco.MjModel
        mujoco.MjModel
    data : mujoco.MjData
        Provides a qpos template; not mutated.
    robot_geoms_ids : Iterable[int]
        Geom ids that belong to the robot.
    qaddr : Sequence[int]
        Indices in qpos for planned joints.
    clearance : float, optional
        Any contact with `dist < clearance` counts as a collision.

    Returns
    -------
    bool
        True if **in collision** (or violating clearance), False otherwise.
    """
    # Prepare a private data and template qpos
    work = copy(data)
    qpos = np.array(data.qpos, copy=True)
    qpos[list(qaddr)] = np.asarray(q, dtype=float)
    work.qpos[:] = qpos
    work.qvel[:] = 0.0

    mujoco.mj_forward(model, work)

    robot_geoms = {int(g) for g in robot_geoms_ids}
    for i in range(work.ncon):
        con = work.contact[i]
        if con.geom1 not in robot_geoms and con.geom2 not in robot_geoms:
            continue
        if con.dist < clearance:
            return True
    return False


def check_path_for_collisions(path: np.ndarray, robot: Any, clearance: float = 0.0) -> Union[np.ndarray, bool]:
    """
    Check a single configuration or an array of configurations for collisions.

    Parameters
    ----------
    path : np.ndarray
        One q vector or a stack of q vectors.
    robot : Any
        Robot handle (single or composite with `.robots`).
    clearance : float, optional
        Distance threshold.

    Returns
    -------
    bool or (m,) ndarray of bool
        Collision flags.
    """
    # Resolve model/data and joint mapping
    if hasattr(robot, "robots"):
        _model = robot.robots[0].scene.model
        _data = robot.robots[0].scene.data
        joint_names = [name for r in robot.robots for name in r.JointNames]
        qaddr, _ = get_robot_joints_data(_model, joint_names)
        bases = [r.BaseName for r in robot.robots]
    else:
        _model = robot.scene.model
        _data = robot.scene.data
        qaddr, _ = get_robot_joints_data(_model, robot.JointNames)
        bases = [robot.BaseName]

    robot_bodies_ids = get_body_descendants(_model, bases, include_self=True)
    robot_geoms_ids = get_geoms_of_body(_model, robot_bodies_ids)

    if path.ndim == 1:
        return check_collisions(path, _model, _data, robot_geoms_ids, qaddr, clearance=clearance)
    else:
        return np.array([check_collisions(path[i], _model, _data, robot_geoms_ids, qaddr, clearance=clearance) for i in range(path.shape[0])], dtype=bool)


def get_actuator_range(model: mujoco.MjModel, actuator_name: Union[int, str]) -> np.ndarray:
    """
    Retrieves the control range of a specific actuator in the MuJoCo model.

    The control range defines the minimum and maximum values that can be applied
    to the actuator during the simulation. This function supports retrieving
    the control range using either the actuator's index or its name.

    Parameters
    ----------
    model : mujoco.MjModel
        The MuJoCo model object from which to retrieve the actuator's control range.
    actuator_name : Union[int, str]
        The identifier of the actuator for which the control range is to be retrieved.
        This can be either the actuator's index (int) or name (str).

    Returns
    -------
    np.ndarray
        An array containing the control range [min, max] for the specified actuator.
    """
    return model.actuator(actuator_name).ctrlrange


def make_free_camera(model: mujoco.MjModel, azimuth: float = 140.0, elevation: float = -20.0, distance: Optional[float] = None, lookat: Optional[Sequence[float]] = None, fovy: Optional[float] = None) -> mujoco.MjvCamera:
    """
    Create a configured FREE camera for use with `mujoco.Renderer.update_scene`.

    Parameters
    ----------
    model : mujoco.MjModel
        mujoco.MjModel
    azimuth : float, optional
        Yaw in degrees.
    elevation : float, optional
        Pitch in degrees.
    distance : float, optional
        Camera distance; defaults to `1.5 * model.stat.extent`.
    lookat : Sequence[float], optional
        World-space point the camera looks at; defaults to `model.stat.center`.
    fovy : float, optional
        Vertical field-of-view (degrees). If given, sets `model.vis.global.fovy`.

    Returns
    -------
    mujoco.MjvCamera
        Configured camera object.
    """
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if lookat is None:
        lookat = model.stat.center
    if distance is None:
        distance = 1.5 * model.stat.extent
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    cam.distance = float(distance)
    cam.lookat[:] = lookat
    if fovy is not None:
        model.vis.global_.fovy = float(fovy)  # vertical FOV in degrees
    return cam


def compute_camera_matrix(renderer: mujoco.Renderer, model: mujoco.MjModel, data: mujoco.MjData, camera: mujoco.MjvCamera) -> np.ndarray:
    """
    Returns the 3x4 camera matrix.

    Parameters
    ----------
      renderer : mujoco.Renderer
          Renderer instance (used for width/height and to access scene.camera).
      model : mujoco.MjModel
          mujoco.MjModel (used for FOV from model.vis.global_.fovy).
      data : mujoco.MjData
          mujoco.MjData (passed to renderer.update_scene).
      camera : mujoco.MjvCamera
          Camera object (used to update the scene and extract position/orientation).

      Returns
      -------
      np.ndarray
          3x4 camera projection matrix that maps world points to image coordinates.
    """
    # If the camera is a 'free' camera, we get its position and orientation
    # from the scene data structure. It is a stereo camera, so we average over
    # the left and right channels. Note: we call `self.update()` in order to
    # ensure that the contents of `scene.camera` are correct.
    renderer.update_scene(data, camera=camera)
    pos = np.mean([camera.pos for camera in renderer.scene.camera], axis=0)
    z = -np.mean([camera.forward for camera in renderer.scene.camera], axis=0)
    y = np.mean([camera.up for camera in renderer.scene.camera], axis=0)
    rot = np.vstack((np.cross(y, z), y, z))
    fov = model.vis.global_.fovy

    # Translation matrix (4x4).
    translation = np.eye(4)
    translation[0:3, 3] = -pos

    # Rotation matrix (4x4).
    rotation = np.eye(4)
    rotation[0:3, 0:3] = rot

    # Focal transformation matrix (3x4).
    focal_scaling = (1.0 / np.tan(np.deg2rad(fov) / 2)) * renderer.height / 2.0
    focal = np.diag([-focal_scaling, focal_scaling, 1.0, 0])[0:3, :]

    # Image matrix (3x3).
    image = np.eye(3)
    image[0, 2] = (renderer.width - 1) / 2.0
    image[1, 2] = (renderer.height - 1) / 2.0
    return image @ focal @ rotation @ translation


def project_to_camera_view(pts: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    """
    Project 3D world points to 2D image coordinates using camera matrix.

    Parameters
    ----------
        pts: 3D points with shape (n, 3) where each row is a point [x, y, z]
        camera_matrix: Camera matrix with shape (3, 4)

    Returns
    -------
    np.ndarray
        Array of projected 2D image coordinates with shape (n, 2).
    """
    if camera_matrix.shape == (4, 4):
        camera_matrix = camera_matrix[:3, :]

    # Create homogeneous coordinates [x, y, z, 1]
    pts_homogenous = np.ones((pts.shape[0], 4), dtype=float)
    pts_homogenous[:, :3] = pts

    # Project world coordinates to pixel space using camera matrix
    xs, ys, s = camera_matrix @ pts_homogenous.T

    # Normalize by the scaling factor to get pixel coordinates
    x = xs / s
    y = ys / s

    return np.column_stack((x, y))


def compute_camera_matrix_from_free_camera(cam: mujoco.MjvCamera, model: mujoco.MjModel, height: int, width: int) -> np.ndarray:
    """
    Compute the 3x4 camera projection matrix for a free camera created with make_free_camera.

    This function computes the camera matrix directly from the MjvCamera parameters without
    requiring a renderer instance.

    Parameters
    ----------
    cam : mujoco.MjvCamera
        The free camera object created with make_free_camera.
    model : mujoco.MjModel
        The MuJoCo model (used for FOV from model.vis.global_.fovy).
    height : int
        The image height in pixels, e.g. ``renderer.height``.
    width : int
        The image width in pixels, e.g. ``renderer.width``.

    Returns
    -------
    np.ndarray
        3x4 camera projection matrix that maps world points to image coordinates.
    """
    # Match MuJoCo's mjv_cameraFrame convention for FREE/TRACKING cameras.
    azimuth_rad = np.radians(cam.azimuth)
    elevation_rad = np.radians(cam.elevation)
    distance = np.float32(cam.distance)
    lookat = np.array(cam.lookat, dtype=np.float32)

    ca = np.cos(azimuth_rad)
    sa = np.sin(azimuth_rad)
    ce = np.cos(elevation_rad)
    se = np.sin(elevation_rad)

    forward = np.array([ce * ca, ce * sa, se], dtype=np.float32)
    up = np.array([-se * ca, -se * sa, ce], dtype=np.float32)
    pos = lookat - distance * forward

    # Camera coordinate system: x=right, y=up, z=-forward
    z = -forward
    y = up
    x = np.cross(y, z)

    # Rotation matrix (world to camera)
    rot = np.vstack((x, y, z))

    # Translation matrix
    translation = np.eye(4)
    translation[0:3, 3] = -pos

    # Rotation matrix
    rotation = np.eye(4)
    rotation[0:3, 0:3] = rot

    # Focal transformation matrix
    fov = model.vis.global_.fovy
    focal_scaling = (1.0 / np.tan(np.deg2rad(fov) / 2.0)) * height / 2.0
    focal = np.zeros((3, 4))
    focal[0, 0] = -focal_scaling  # negative for left-handed coordinate system
    focal[1, 1] = focal_scaling
    focal[2, 2] = 1.0

    # Image transformation matrix (principal point)
    image = np.eye(3)
    image[0, 2] = (width - 1) / 2.0  # principal point x
    image[1, 2] = (height - 1) / 2.0  # principal point y

    # Final projection matrix: image @ focal @ rotation @ translation
    return image @ focal @ rotation @ translation


def add_visual_capsule(scene: mujoco.MjvScene, point1: Sequence[float], point2: Sequence[float], radius: float, rgba: np.ndarray) -> None:
    """Add a visual capsule between two points in an mjvScene.

    Parameters
    ----------
    scene : mujoco.MjvScene
        Scene object to modify.
    point1 : Sequence[float]
        World-space coordinates of the capsule start point.
    point2 : Sequence[float]
        World-space coordinates of the capsule end point.
    radius : float
        Capsule radius in world units.
    rgba : np.ndarray
        Color and alpha for the capsule, shape ``(4,)``.
    """
    if scene.ngeom >= scene.maxgeom:
        return
    scene.ngeom += 1  # increment ngeom
    # initialise a new capsule, add it to the scene using mjv_connector
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom - 1],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.zeros(9),
        rgba.astype(np.float32),
    )
    mujoco.mjv_connector(
        scene.geoms[scene.ngeom - 1],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        radius,
        point1,
        point2,
    )


def add_path_to_scene(scene: mujoco.MjvScene, path: np.ndarray, width: float = 0.001, rgba: Sequence[float] = (1.0, 0.0, 0.0, 1.0)) -> None:
    """Draw a path trace in an mjvScene using a chain of capsules.

    Parameters
    ----------
    scene : mujoco.MjvScene
        Scene object to modify.
    path : np.ndarray
        Path points in world coordinates with shape ``(n, 3)``.
    width : float, optional
        Capsule radius used for each segment.
    rgba : Sequence[float], optional
        Color and alpha for the path capsules.
    """
    for i in range(path.shape[0] - 1):
        radius = width
        add_visual_capsule(scene, path[i], path[i + 1], radius, np.asarray(rgba, dtype=np.float32))


def print_body_tree_model(model: mujoco.MjModel, parent: Union[int, str], level: int = 0) -> None:
    """
    Print the body tree starting from the given parent body

    Parameters
    ----------
    model : mujoco.MjModel
        Compiled MuJoCo model.
    parent : Union[int, str]
        Body id or body name from which to start printing the body tree.
    level : int, optional
        Current level in the body tree (used for indentation).
    """

    # Resolve parent body id
    if isinstance(parent, str):
        bid = mujoco.mj_name2id(model, BODY, parent)
        if bid < 0:
            raise ValueError(f"Body '{parent}' not found in model.")
    else:
        bid = int(parent)

    def _print_body(bid: int, level: int) -> None:
        body_name = mujoco.mj_id2name(model, BODY, bid) or f"body[{bid}]"

        # header on root call
        if level == 0:
            print(f'Body Tree for "{body_name}"')

        # collect joints attached to this body
        jadr = model.body_jntadr[bid]
        jnum = model.body_jntnum[bid]

        joint_strs = []
        for jid in range(jadr, jadr + jnum):
            jname = mujoco.mj_id2name(model, JOINT, jid) or f"joint[{jid}]"
            jtype_enum = mujoco.mjtJoint(model.jnt_type[jid])
            jtype_name = jtype_enum.name.split("_")[-1]  # e.g. mjJNT_HINGE → HINGE
            joint_strs.append(f"{jname}-{jtype_name}")

        # line for this body
        line = "-" + body_name
        if joint_strs:
            line += " (Joints: " + ",".join(joint_strs) + ")"

        indent = "-" * level
        print(indent + line)

        # recurse into children
        child_ids = np.where(model.body_parentid == bid)[0]
        child_ids = [x for x in child_ids if x != 0]
        for cbid in child_ids:
            _print_body(int(cbid), level + 1)

    _print_body(bid, level)


def print_body_tree_from_xml(xml_path: str, root_body_name: str = "Robot") -> None:
    """
    Print the body tree starting from the given root body name in an MJCF XML file.

    Parameters
    ----------
    xml_path : str
        Path to the MJCF XML file.
    root_body_name : str, optional
        Name of the root body from which to start printing.

    Returns
    -------
    None
    """
    tree = ET.parse(xml_path)
    mjcf_root = tree.getroot()

    # Find the root body element with the given name
    root_body = None
    for body in mjcf_root.iter("body"):
        if body.get("name") == root_body_name:
            root_body = body
            break

    if root_body is None:
        print(f'Body with name "{root_body_name}" not found in MJCF file.')
        return

    def _print_subtree(parent_body: ET.Element, level: int) -> None:
        # Iterate over direct child bodies
        for body in parent_body.findall("body"):
            body_name = body.get("name", "unnamed_body")

            # Collect joints on this body
            joint_strs = []
            for j in body.findall("joint"):
                jname = j.get("name", "")
                jtype = j.get("type", "hinge")  # MuJoCo default type is hinge
                if jname:
                    joint_strs.append(f"{jname}-{jtype}")
                else:
                    joint_strs.append(jtype)

            line = "-" + body_name
            if joint_strs:
                line += " (Joints: " + ",".join(joint_strs) + ")"

            print("-" * level + line)

            # Recurse into this child's children
            _print_subtree(body, level + 1)

    # Header, like your original function
    print(f'Body Tree for "{root_body_name}"')
    _print_subtree(root_body, level=0)
