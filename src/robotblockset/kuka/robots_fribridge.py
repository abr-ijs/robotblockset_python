"""RobotBlockSet KUKA iiwa interface through the rbs-fri-bridge service.

This module connects the RobotBlockSet robot API to a KUKA LBR iiwa 14
through the standalone C++ bridge whose sources are in ``RBS/rbs-fri-bridge``.
The bridge runs the cyclic KUKA FRI SDK communication; this Python backend
uses :class:`~robotblockset.kuka.fri_udp_client.FriUdpClient` and the RBU2 UDP
protocol to send references and receive asynchronously published robot state.
The ``pyfri`` package is not required by this backend.

Two communication paths are provided through the bridge:

- joint references and robot-state feedback over RBU2 UDP, with the bridge
  handling the real-time FRI exchange with the KUKA controller; and
- non-cyclic configuration requests over RBU2 UDP, forwarded by the bridge
  over TCP to the Sunrise ``FlexibleFriServer`` application. These requests
  are processed outside the real-time FRI loop.

The public :class:`iiwa14` class combines the kinematic model from
:class:`robotblockset.robot_spec.iiwa14_spec` with the motion, trajectory, and
task-space functionality of :class:`robotblockset.robots.robot`. It supports
joint-position, joint-impedance, and Cartesian-impedance strategy selection,
compliance configuration, FRI sample-time configuration, diagnostics, and
explicit error recovery. Cartesian references are converted through the RBS
kinematics into joint-space commands. Joint measurements and velocity
estimates arrive from the bridge; Cartesian pose and velocity are calculated
locally from the robot model.

``FRI_hostname`` and ``FRI_port`` identify the bridge endpoint, not the KUKA
controller. Construction connects the UDP client and, unless ``read_only``
is enabled, acquires exclusive control ownership. State reception runs in
the UDP client's background thread. A separate monitor reconciles the RBS
strategy with fresh FRI state; motion start requires synchronized strategies.
Use ``Close()`` or the context-manager interface to release bridge resources.

``Start()`` opens a reference stream and ``Stop()`` ends it, leaving the last
FRI output reference held by the bridge. ``Stop()`` is not a safety stop or
a braking command. The RBS command period is independent of the bridge's
FRI sample time. Cyclic UDP commands do not wait for execution acknowledgments.

For hardware operation, the bridge and the matching Sunrise
``FlexibleFriServer`` application must be running and configured. The bridge's
``Mock=true`` mode simulates FRI state and FFS configuration without hardware.
See ``RBS/rbs-fri-bridge/README.md`` and its ``docs/`` directory for setup,
protocol, and configuration details.

Copyright (c) 2026- Jozef Stefan Institute

Authors: Leon Zlajpah.
"""

from __future__ import annotations
import time
import threading
from types import TracebackType
from typing import Any, Optional, Union
import numpy as np
from robotblockset.robot_spec import iiwa14_spec
from robotblockset.robots import robot, MotionResultCodes, CommandModeCodes
from robotblockset.rbs_typing import ArrayLike, JointConfigurationType, JointVelocityType, JointTorqueType, Velocity3DType, WrenchType, Pose3DType, HomogeneousMatrixType
from robotblockset.tools import _struct, check_option, isscalar, isvector, vector
from robotblockset.transformations import x2x

from robotblockset.kuka.fri_udp_client import FriUdpClient


class _kuka_defaults(_struct):
    def __init__(self) -> None:
        """
        Initialize the standard joint and Cartesian compliance settings.

        Returns
        -------
        None
            Default stiffness and damping arrays are stored in the instance.
        """
        self.JointStiffness = np.full(7, 1000.0)
        self.JointDamping = np.full(7, 0.7)
        self.CartesianStiffness = np.array([2000.0, 2000.0, 2000.0, 200.0, 200.0, 200.0])
        self.CartesianDamping = np.full(6, 0.7)


class iiwa14(iiwa14_spec, robot):
    """
    KUKA iiwa 14 RBS backend through a remote rbs-fri-bridge.

    Parameters
    ----------
    FRI_hostname : str
        Hostname/IP address of the *bridge* (not of the KUKA controller).
    FRI_port : int
        Bridge RBU2 UDP request port (default 30100).
    state_port : int
        Local UDP port for receiving asynchronous state, 0 for ephemeral.
    broadcast : bool
        Listen to bridge state broadcasts (requires matched bridge config).
    read_only : bool, optional
        If True, subscribe to state without acquiring control. Motion and FFS
        configuration commands are disabled; another client may own the robot.
    timeout : float, optional
        Timeout for reliable bridge control requests in seconds.
    name : str, optional
        Name of the RBS robot instance.
    **kwargs : Any
        Additional arguments passed to the base RBS robot constructor.

    Notes
    -----
    The UDP client connects during construction. In writable mode this also
    acquires exclusive control ownership. The first state is not awaited; use
    ``isConnected()`` or ``StartFRIClient(wait_for_state=True)`` when required.
    """

    def __init__(self, FRI_hostname: str = "127.0.0.1", FRI_port: int = 30100, name: str = "iiwa14", state_port: int = 0, broadcast: bool = False, timeout: float = 0.25, read_only: bool = False, **kwargs: Any) -> None:
        """
        Initialize the RBS robot and connect to the UDP FRI bridge.

        Parameters
        ----------
        FRI_hostname : str, optional
            Bridge hostname or IP address.
        FRI_port : int, optional
            Bridge RBU2 UDP port, by default 30100.
        name : str, optional
            Robot instance name.
        state_port : int, optional
            UDP port for receiving states; 0 selects an ephemeral port.
        broadcast : bool, optional
            Whether to receive broadcast rather than subscribed unicast states.
        timeout : float, optional
            Reliable UDP control-request timeout in seconds.
        read_only : bool, optional
            Receive states without acquiring control or allowing commands.
        **kwargs : Any
            Additional RBS robot constructor arguments.

        Raises
        ------
        OSError
            The bridge cannot be reached or the UDP socket cannot be opened.
        RuntimeError
            Exclusive ownership cannot be acquired in writable mode.

        Notes
        -----
        Calls ``StartFRIClient(wait_for_state=False)`` automatically. A fresh
        state may not be available immediately after construction.
        """
        self.FRI_hostname, self.FRI_port = FRI_hostname, int(FRI_port)
        iiwa14_spec.__init__(self)
        robot.__init__(self, **kwargs)
        self.Name = name
        self.tsamp = 0.01
        self._default.AllowJointMotion = True
        self._bridge: Optional[FriUdpClient] = None
        self._bridge_lock = threading.RLock()
        self._state_port = state_port
        self._broadcast = broadcast
        self._timeout = timeout
        self._read_only = bool(read_only)

        self._kuka_default = _kuka_defaults()
        self._joint_stiffness = self._kuka_default.JointStiffness.copy()
        self._joint_damping = self._kuka_default.JointDamping.copy()
        self._cart_stiffness = self._kuka_default.CartesianStiffness.copy()
        self._cart_damping = self._kuka_default.CartesianDamping.copy()
        self._control_strategy: Optional[str] = None
        self._strategy_setter_mapping = {
            "JointPosition": self._SetJointPosition,
            "JointImpedance": self._SetJointImpedance,
            "CartesianImpedance": self._SetCartesianImpedance,
        }
        self._supports_wrench_joint_command = True
        self._q_meas = np.zeros(7)
        self._q_ipo = np.zeros(7)
        self._qdot_est = np.zeros(7)
        self._tau_meas = np.zeros(7)
        self._tau_ext = np.zeros(7)
        self._fri_tsamp: Optional[float] = None
        self._fri_control_mode = None
        self._fri_session_state = None
        self._strategy_initialized: bool = False
        self._strategy_synchronized: bool = False
        self._strategy_pending: bool = False
        self._strategy_pending_deadline: float = 0.0
        self._strategy_request_in_progress: bool = False
        self._strategy_last_report: Optional[str] = None
        self._strategy_monitor_stop = threading.Event()
        self._strategy_monitor_thread: Optional[threading.Thread] = None
        self._fri_quality = None
        self._fri_tracking_performance = 0.0
        self._fri_lock = threading.RLock()
        self._active_motion = False
        self._last_state_sequence = -1
        self._initializing = True
        try:
            self.StartFRIClient(wait_for_state=True, timeout=5.0)
            self.GetState()
            self.Init()
        except Exception:
            self.StopFRIClient()
            raise
        finally:
            self._initializing = False

        self._start_strategy_monitor()
        self.Message("FRI bridge backend initialized and connected", 1)

    def StartFRIClient(self, wait_for_state: bool = True, timeout: float = 5.0) -> None:
        """
        Connect to the bridge and optionally wait for the first fresh state.

        Parameters
        ----------
        wait_for_state : bool, optional
            Wait until a valid FRI state has arrived. Defaults to True for
            explicit calls; ``__init__`` uses False to avoid blocking.
        timeout : float, optional
            Maximum time to wait for fresh state, in seconds.

        Raises
        ------
        TimeoutError
            No valid state arrived before the deadline.
        OSError
            Communication with the UDP bridge failed.

        Notes
        -----
        The method is idempotent. Writable instances acquire exclusive control;
        read-only instances only subscribe to state.
        """
        with self._bridge_lock:
            if self._bridge is None:
                client = FriUdpClient(self.FRI_hostname, self.FRI_port, timeout=self._timeout, state_port=self._state_port, broadcast=self._broadcast)
                try:
                    if not self._read_only:
                        client.acquire_control()
                except Exception:
                    client.close()
                    raise
                self._bridge = client
        if hasattr(self, "_strategy_monitor_stop"):
            self._start_strategy_monitor()
        if wait_for_state:
            end = time.monotonic() + float(timeout)
            while time.monotonic() < end:
                if self._refresh_state():
                    return
                time.sleep(0.01)
            raise TimeoutError("No fresh bridge state received")

    def _start_strategy_monitor(self) -> None:
        """Start periodic strategy reconciliation of asynchronously received FRI state."""
        if self._strategy_monitor_thread is not None and self._strategy_monitor_thread.is_alive():
            return
        self._strategy_monitor_stop.clear()
        self._strategy_monitor_thread = threading.Thread(target=self._strategy_monitor_loop, name="FRI-strategy-monitor", daemon=True)
        self._strategy_monitor_thread.start()

    def _strategy_monitor_loop(self) -> None:
        """Monitor actual FRI strategy until the client is closed."""
        last_error: Optional[str] = None
        while not self._strategy_monitor_stop.wait(0.05):
            try:
                self._refresh_state()
                last_error = None
            except Exception as exc:
                # Report once per distinct error, rather than flooding the log.
                error = str(exc)
                if error != last_error:
                    self.DebugMessage(f"Strategy monitor state read failed: {error}")
                    last_error = error

    def StopFRIClient(self) -> None:
        """
        Close the bridge connection and release this client's ownership.

        Notes
        -----
        A read-only client does not release another client's control. This is
        not a robot safety-stop command.
        """
        monitor_stop = getattr(self, "_strategy_monitor_stop", None)
        if monitor_stop is not None:
            monitor_stop.set()
        monitor_thread = getattr(self, "_strategy_monitor_thread", None)
        if monitor_thread is not None and monitor_thread is not threading.current_thread():
            monitor_thread.join(timeout=0.5)
        with self._bridge_lock:
            client, self._bridge = self._bridge, None
            self._active_motion = False
        if client is not None:
            client.close()
        # Cached FRI telemetry is no longer valid after the UDP client closes.
        # Preserve the locally selected RBS strategy, but revoke its confirmation.
        with self._fri_lock:
            self._fri_session_state = None
            self._fri_quality = None
            self._fri_control_mode = None
            self._fri_tsamp = None
            self._fri_tracking_performance = None
            self._strategy_synchronized = False
            self._strategy_pending = False
            self._strategy_pending_deadline = 0.0
            self._strategy_last_report = None
            self._last_state_sequence = -1
            self._last_received_ns = -1
            self._last_state_at = 0.0

    def ErrorRecovery(self) -> dict[str, Any]:
        """
        Attempt error recovery and report the outcome and reason.

        The method checks the current bridge status before sending ``RECOVERY``.
        On success, it verifies the resulting status and resets the local RBS
        target. It does not start a new motion or change control ownership.

        Returns
        -------
        dict[str, Any]
            Dictionary containing:

            - ``success`` : bool -- whether recovery completed or was unnecessary.
            - ``reason`` : str -- ``RECOVERED``, ``NOT_REQUIRED``, a bridge
              ``recovery_block_reason``, ``RECOVERY_REJECTED``,
              ``POSTCHECK_FAILED``, ``STATUS_INCONSISTENT`` or ``STATUS_UNAVAILABLE``.
            - ``message`` : str -- human-readable explanation.
            - ``status_before`` : dict or None -- status before the request.
            - ``status_after`` : dict or None -- status after the request.

        Notes
        -----
        Expected recovery refusals are reported in the return value rather than
        raised. A failed attempt never resets the RBS target. The ``first_fault``
        record remains available in the bridge diagnostic status. This method
        does not replace a robot safety recovery procedure.

        Examples
        --------
        >>> result = r.ErrorRecovery()
        >>> if not result["success"]:
        ...     print(result["reason"], result["message"])
        """

        def report(success: bool, reason: str, message: str, before: Optional[dict[str, Any]] = None, after: Optional[dict[str, Any]] = None) -> dict[str, Any]:
            result = {"success": success, "reason": reason, "message": message, "status_before": before, "status_after": after}
            if success:
                self.Message(message, 1)
            else:
                self.WarningMessage(message)
            return result

        try:
            client = self._require_control()
            before = client.get_status()
        except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
            return report(False, "STATUS_UNAVAILABLE", f"Recovery not attempted: {exc}")

        if not before.get("recovery_required", False):
            if before.get("fault_reason", "NONE") != "NONE":
                return report(False, "STATUS_INCONSISTENT", "Recovery not requested, but the bridge reports a fault; inspect diagnostics.", before, before)
            return report(True, "NOT_REQUIRED", "Recovery not required; bridge state unchanged.", before, before)

        if not before.get("recovery_allowed", False):
            reason = str(before.get("recovery_block_reason") or "UNKNOWN")
            return report(False, reason, f"Recovery blocked by bridge: {reason}.", before, before)

        try:
            client.recovery()
        except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
            try:
                after = client.get_status()
            except (RuntimeError, OSError, TimeoutError, ValueError):
                after = None
            reason = str(after.get("recovery_block_reason") or "RECOVERY_REJECTED") if after else "RECOVERY_REJECTED"
            if reason == "NONE":
                reason = "RECOVERY_REJECTED"
            return report(False, reason, f"Recovery rejected or communication failed: {exc}", before, after)

        try:
            after = client.get_status()
        except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
            return report(False, "STATUS_UNAVAILABLE", f"RECOVERY acknowledged, but final status could not be verified: {exc}", before)

        if after.get("recovery_required", True) or after.get("motion_state") != "IDLE" or after.get("fault_reason", "UNKNOWN") != "NONE":
            return report(False, "POSTCHECK_FAILED", "RECOVERY acknowledged, but bridge has not confirmed fault-free IDLE state.", before, after)

        self._active_motion = False
        try:
            self.GetState()
            self.ResetCurrentTarget()
            self.Stop()
        except Exception as exc:
            return report(False, "RBS_SYNC_FAILED", f"Bridge recovered, but RBS state/target synchronization failed: {exc}", before, after)
        return report(True, "RECOVERED", "Recovery successful: bridge in IDLE; a new Start() is required for motion.", before, after)

    def Close(self) -> None:
        """
        Close the bridge connection and release any owned control session.

        Notes
        -----
        Explicit cleanup is recommended before restarting a Jupyter kernel.
        It is not a robot safety stop. A forcibly terminated kernel cannot
        reliably invoke this method.
        """
        self.StopFRIClient()

    def __enter__(self) -> "iiwa14":
        """Return the connected robot for context-manager use."""
        return self

    def __exit__(self, exc_type: Optional[type[BaseException]], exc_value: Optional[BaseException], traceback: Optional[TracebackType]) -> None:
        """Release the connection upon leaving a context-manager block."""
        self.Close()

    def _require_control(self) -> FriUdpClient:
        """
        Return the connected client or reject a read-only operation.

        Returns
        -------
        FriUdpClient
            Writable bridge client.

        Raises
        ------
        RuntimeError
            The instance is read-only or disconnected.
        """
        if self._read_only:
            raise RuntimeError("Read-only FRI client: motion and FFS configuration are disabled")
        return self._require_bridge()

    def _require_bridge(self) -> FriUdpClient:
        """
        Return the connected UDP bridge client.

        Returns
        -------
        FriUdpClient
            Connected client instance.

        Raises
        ------
        RuntimeError
            Client was not initialized or has been closed.
        """
        if self._bridge is None:
            raise RuntimeError("StartFRIClient() must be called first")
        return self._bridge

    def _refresh_state(self) -> bool:
        """
        Refresh cached FRI measurements from the latest UDP state.

        Returns
        -------
        bool
            True if the most recent state is valid and sufficiently fresh.
        """
        client = self._bridge
        if client is None:
            return False
        state = client.get_state()
        if state is None:
            return False
        # Verify monotonic freshness locally: steady_clock on different hosts
        # cannot be compared to the bridge's received_ns.
        if not hasattr(self, "_last_state_at") or state.sequence != self._last_state_sequence or state.received_ns != getattr(self, "_last_received_ns", -1):
            self._last_state_at = time.monotonic()
            self._last_state_sequence = state.sequence
            self._last_received_ns = state.received_ns
        with self._fri_lock:
            self._q_meas = np.asarray(state.q, dtype=float)
            self._q_ipo = np.asarray(state.q_ipo, dtype=float)
            self._qdot_est = np.asarray(state.qdot, dtype=float)
            self._tau_meas = np.asarray(state.tau_meas, dtype=float)
            self._tau_ext = np.asarray(state.tau_ext, dtype=float)
            self._fri_tsamp = float(state.sample_time)
            self._fri_tracking_performance = float(state.tracking_performance)
            self._fri_session_state = state.status[0]
            self._fri_quality = state.status[1]
            self._fri_control_mode = state.status[3]
        fresh = time.monotonic() - self._last_state_at < 0.1 and bool(state.valid)
        self._update_strategy_sync(fresh)
        return fresh

    # The numbers are the KUKA FRI EControlMode values; the mock exposes
    # the same 0/1/2 mapping. -1 means controller not selected.
    _FRI_STRATEGY_MAP = {0: "JointPosition", 1: "CartesianImpedance", 2: "JointImpedance"}
    _FRI_COMMANDING_ACTIVE = 4

    def _update_strategy_sync(self, fresh: bool) -> None:
        """
        Reconcile RBS and robot control modes, logging only state changes.

        Parameters
        ----------
        fresh : bool
            True if the received FRI state is valid and current.
        """
        with self._fri_lock:
            session = self._fri_session_state
            mode = self._fri_control_mode
            observed = self._FRI_STRATEGY_MAP.get(mode) if fresh and session == self._FRI_COMMANDING_ACTIVE else None
            expected = self._control_strategy
            initialized = self._strategy_initialized
            pending = self._strategy_pending
            requesting = self._strategy_request_in_progress
            if requesting:
                return
            if not initialized and observed is not None:
                self._control_strategy = observed
                self._strategy_initialized = True
                self._strategy_synchronized = True
                self._strategy_last_report = f"INITIAL:{observed}"
                log = ("info", f"Initial FRI control strategy detected: {observed}; RBS strategy synchronized automatically.")
            elif not initialized:
                self._strategy_synchronized = False
                return
            elif pending and observed == expected:
                self._strategy_pending = False
                self._strategy_synchronized = True
                self._strategy_last_report = f"MATCH:{observed}"
                log = ("debug", f"FRI control strategy confirmed: {observed}.")
            elif pending and time.monotonic() < self._strategy_pending_deadline:
                self._strategy_synchronized = False
                return
            else:
                self._strategy_pending = False
                matches = observed is not None and expected is not None and observed == expected
                self._strategy_synchronized = bool(matches)
                if matches:
                    key = f"MATCH:{observed}"
                    log = ("debug", f"FRI and RBS control strategies synchronized: {observed}.")
                elif observed is not None and expected is not None:
                    key = f"MISMATCH:{expected}:{observed}"
                    log = ("warn", f"Control strategy mismatch: RBS={expected}, FRI={observed}. Motion start is blocked.")
                elif pending:
                    key = f"UNCONFIRMED:{expected}"
                    log = ("warn", f"FRI did not confirm requested control strategy {expected} before timeout. Motion start is blocked.")
                else:
                    # Monitoring/disconnection is not a strategy mismatch: the
                    # last command mode is not evidence of an active controller.
                    key = "UNAVAILABLE"
                    log = ("debug", "FRI control strategy unavailable (not in COMMANDING_ACTIVE or state not fresh).")
                if key == self._strategy_last_report:
                    return
                self._strategy_last_report = key
        # Read-only viewers track strategy state but do not log its transitions.
        if self._read_only:
            return
        if log[0] == "warn":
            self.WarningMessage(log[1])
        elif log[0] == "info":
            self.Message(log[1], 1)
        else:
            self.DebugMessage(log[1])

    def GetActualStrategy(self) -> Optional[str]:
        """
        Return the actual control strategy from a fresh commanding FRI state.

        Returns
        -------
        Optional[str]
            ``JointPosition``, ``JointImpedance``, ``CartesianImpedance``, or
            ``None`` if the robot is monitoring, disconnected or unrecognized.
        """
        if not self._refresh_state():
            return None
        with self._fri_lock:
            return self._FRI_STRATEGY_MAP.get(self._fri_control_mode) if self._fri_session_state == self._FRI_COMMANDING_ACTIVE else None

    def isStrategySynchronized(self) -> bool:
        """
        Return whether the selected RBS strategy matches fresh FRI state.

        Returns
        -------
        bool
            True only when commanding is active, both modes match and no
            strategy change is awaiting FRI confirmation.
        """
        if not self._refresh_state():
            return False
        with self._fri_lock:
            return self._strategy_synchronized and not self._strategy_pending

    def SyncStrategy(self) -> bool:
        """
        Explicitly adopt the actual control mode into RBS without FFS commands.

        Returns
        -------
        bool
            True if a fresh active FRI mode was available and adopted.
        """
        actual = self.GetActualStrategy()
        if actual is None:
            self.WarningMessage("Strategy synchronization unavailable: no fresh active FRI control mode.")
            return False
        with self._fri_lock:
            previous = self._control_strategy
            self._control_strategy = actual
            self._strategy_initialized = True
            self._strategy_pending = False
            self._strategy_synchronized = True
            self._strategy_last_report = f"MATCH:{actual}"
        self.DebugMessage(f"RBS control strategy synchronized explicitly: {previous} -> {actual}.")
        return True

    def isConnected(self) -> bool:
        """
        Check whether a valid, recent FRI state is available.

        Returns
        -------
        bool
            True when asynchronous FRI state reception is healthy.
        """
        return bool(self._refresh_state())

    def isReady(self) -> bool:
        """
        Check whether the bridge reports ready FRI operation.

        Returns
        -------
        bool
            True if the FRI side is ready and recovering is not required.
        """
        if not self.isConnected():
            return False
        status = self._require_bridge().get_status()
        return bool(status.get("fri_ready") and not status.get("recovery_required"))

    def isActive(self) -> bool:
        """
        Check whether the bridge permits starting a motion.

        Returns
        -------
        bool
            True if FRI commanding is available without a recovery fault.
        """
        if not self.isConnected():
            return False
        status = self._require_bridge().get_status()
        return bool(status.get("fri_can_start_motion") and not status.get("recovery_required"))

    def Start(self) -> bool:
        """
        Start one RBS reference stream with a fresh bridge motion ID.

        Returns
        -------
        bool
            True when the bridge accepted ``start_motion()``.

        Raises
        ------
        RuntimeError
            Client is read-only, motion is already active, or the RBS and FRI
            control strategies are not synchronized.

        Notes
        -----
        Called by RBS at the beginning of each motion. This is not a safety
        enable operation.
        """
        self._require_control()
        if not self.isStrategySynchronized():
            raise RuntimeError(f"Motion refused: control strategies not synchronized (RBS={self.GetStrategy()}, FRI={self.GetActualStrategy()}).")
        if self._active_motion:
            raise RuntimeError("Motion already started")
        self._require_bridge().start_motion()
        self._active_motion = True
        self._abort_motion = False
        self._command.mode = CommandModeCodes.START.value
        self._last_control_time = self.simtime()
        self._motion_error = None
        self.Update()
        return True

    def Stop(self) -> None:
        """
        End the current RBS reference stream.

        Notes
        -----
        Calls ``stop_motion()`` if motion is active and leaves the last output
        reference held by the bridge. This is NOT a safety stop or braking.
        """
        self._require_control()
        if self._active_motion:
            self._require_bridge().stop_motion()
            self._active_motion = False
        self._command.mode = CommandModeCodes.STOP.value
        self._command.qdot = np.zeros(self.nj)
        self._command.v = np.zeros(6)
        self._command.ux = np.zeros(6)
        self._command.uq = np.zeros(self.nj)
        self._command.uNS = np.zeros(self.nj)
        self._abort_motion = False
        self._motion_error = None
        self.reset_threads()
        self.Update()

    def GoTo_q(self, q: JointConfigurationType, qdot: Optional[JointVelocityType] = None, trq: Optional[JointTorqueType] = None, wait: Optional[float] = None, *, FT: Optional[WrenchType] = None, **kwargs: Any) -> int:
        """
        Send one joint-space reference during an active RBS motion.

        Parameters
        ----------
        q : JointConfigurationType
            Joint positions in radians, shape ``(7,)``.
        qdot : JointVelocityType, optional
            Desired joint velocities in rad/s, shape ``(7,)``.
        trq : JointTorqueType, optional
            Additional torque references in N m, shape ``(7,)``.
        wait : float, optional
            RBS command synchronization period in seconds.
        FT : WrenchType, optional
            Cartesian wrench reference, shape ``(6,)``.
        **kwargs : Any
            Reserved for RBS motion API compatibility.

        Returns
        -------
        int
            ``MOTION_SUCCESS`` when locally submitted, or ``NOT_READY`` if the
            asynchronously received bridge status requires recovery.

        Raises
        ------
        RuntimeError
            No motion is active or the instance is read-only.
        ValueError
            Reference contains a non-finite element.

        Notes
        -----
        The cached fault check does not perform any UDP request and cannot
        acknowledge the command just submitted. A fault from the preceding
        command is normally observed in a subsequent call.
        """
        client = self._require_control()
        if not self._active_motion:
            raise RuntimeError("Start() required before GoTo_q()")

        def check_cached_fault() -> Optional[int]:
            fault = client.get_cached_fault()
            if fault is None or fault.get("recovery_required") is not True:
                self._last_cached_fault_report = None
                return None
            reason = fault.get("fault_reason") or "UNKNOWN"
            code = fault.get("fault_reason_code")
            key = (code, reason)
            self._motion_error = f"FRI bridge recovery required: {reason}"
            self._abort_motion = True
            self._last_status = MotionResultCodes.NOT_READY.value
            if getattr(self, "_last_cached_fault_report", None) != key:
                self.WarningMessage(f"GoTo_q aborted: bridge requires recovery (fault={reason}, code={code}).")
                self._last_cached_fault_report = key
            return MotionResultCodes.NOT_READY.value

        fault_result = check_cached_fault()
        if fault_result is not None:
            return fault_result
        
        wait = self.tsamp if wait is None else wait
        self._synchro_control(wait)
        fault_result = check_cached_fault()
        if fault_result is not None:
            return fault_result
        q = np.asarray(q, dtype=float).reshape(self.nj).copy()
        qdot_command = np.zeros(self.nj) if qdot is None else np.asarray(qdot, dtype=float).reshape(self.nj)
        trq_command = np.zeros(self.nj) if trq is None else np.asarray(trq, dtype=float).reshape(self.nj)
        FT_command = np.zeros(6) if FT is None else np.asarray(FT, dtype=float).reshape(6)
        if not all(np.isfinite(x).all() for x in (q, qdot_command, trq_command, FT_command)):
            raise ValueError("Joint reference contains NaN or infinity")
        x, J = self.Kinmodel(q)
        with self._fri_lock:
            self._command.q = q.copy()
            self._command.x = x.copy()
            self._command.qdot = qdot_command.copy()
            self._command.trq = trq_command.copy()
            self._command.FT = FT_command.copy()
            self._command.v = J @ qdot_command
        client.set_command(q, qdot=qdot_command, tau=trq_command, wrench=FT_command)
        self.Update()
        fault_result = check_cached_fault()
        if fault_result is not None:
            return fault_result
        return MotionResultCodes.MOTION_SUCCESS.value

    def AvailableStrategies(self) -> list[str]:
        """
        List FFS strategies supported by this RBS backend.

        Returns
        -------
        list[str]
            JointPosition, JointImpedance and CartesianImpedance.
        """
        return list(self._strategy_setter_mapping)

    def SetStrategy(self, new_strategy: str, wait: bool = True, timeout: float = 5.0) -> None:
        """Select a KUKA control strategy through FFS and optionally await FRI confirmation.

        Parameters
        ----------
        new_strategy : str
            One of ``JointPosition``, ``JointImpedance`` or ``CartesianImpedance``.
        wait : bool, optional
            Wait for a fresh, stable FRI ``COMMANDING_ACTIVE`` state and bridge
            permission to start motion, by default True. False returns after
            FFS accepts the request, while background monitoring continues.
        timeout : float, optional
            Maximum time in seconds for FRI confirmation after FFS acceptance,
            by default 5.0. Also sets the internal pending-confirmation deadline
            when ``wait=False``.

        Raises
        ------
        ValueError
            Unsupported strategy or non-positive/non-finite timeout.
        RuntimeError
            FFS rejects the request or control is unavailable.
        TimeoutError
            FFS accepted the request but FRI did not confirm it within timeout.

        Notes
        -----
        FFS ``OK`` only acknowledges the configuration request; FRI confirms
        that the controller is active. Waiting requires 350 ms of stable FRI
        confirmation, including bridge permission to start motion. A timeout
        does not undo the request,
        change strategy back, or initiate ErrorRecovery(). The asynchronous
        monitor can still recognize a later confirmation.
        """
        timeout = float(timeout)
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("Strategy confirmation timeout must be positive and finite")
        self.DebugMessage(f"Requesting control strategy: {new_strategy}.")
        self._require_control()
        if new_strategy not in self._strategy_setter_mapping:
            raise ValueError(f"Unsupported strategy: {new_strategy}")
        with self._fri_lock:
            self._strategy_request_in_progress = True
        try:
            if not self._strategy_setter_mapping[new_strategy]():
                raise RuntimeError(f"Strategy {new_strategy} not accepted by FFS")
        except Exception as exc:
            self.DebugMessage(f"Control strategy {new_strategy} not set: {exc}.")
            raise
        else:
            with self._fri_lock:
                previous = self._control_strategy
                self._control_strategy = new_strategy
                self._strategy_initialized = True
                self._strategy_pending = True
                self._strategy_pending_deadline = time.monotonic() + timeout
                self._strategy_synchronized = False
                self._strategy_last_report = "PENDING"
                deadline = self._strategy_pending_deadline
            self.DebugMessage(f"FFS accepted strategy {new_strategy} (previous RBS={previous}); awaiting actual FRI confirmation.")
        finally:
            with self._fri_lock:
                self._strategy_request_in_progress = False
        self._refresh_state()
        if not wait:
            return
        # FFS may acknowledge before Sunrise enters MONITORING. An old ACTIVE
        # packet must not complete SetStrategy(). Require a post-acknowledgement
        # packet, a stable active control mode and the bridge START permission.
        with self._fri_lock:
            confirmation_after = (self._last_state_sequence, getattr(self, "_last_received_ns", None))
        stable_since: Optional[float] = None
        stable_time = 0.35  # Longer than the mock FFS transition (200 ms).
        last_bridge_status: dict[str, Any] = {}
        last_status_error: Optional[str] = None
        next_status_poll = 0.0
        bridge_ready = False
        while time.monotonic() < deadline:
            fresh = self._refresh_state()
            with self._fri_lock:
                packet_is_new = (self._last_state_sequence, getattr(self, "_last_received_ns", None)) != confirmation_after
                fri_confirmed = fresh and packet_is_new and self._fri_session_state == self._FRI_COMMANDING_ACTIVE and self._FRI_STRATEGY_MAP.get(self._fri_control_mode) == new_strategy and self._strategy_synchronized and not self._strategy_pending
            # Poll bridge readiness independently of FRI strategy confirmation.
            # Otherwise a timeout in MONITORING produces the misleading
            # bridge_can_start=None despite the status endpoint being available.
            now = time.monotonic()
            if now >= next_status_poll:
                next_status_poll = now + 0.2
                try:
                    last_bridge_status = self.GetBridgeStatus()
                    last_status_error = None
                    bridge_ready = bool(last_bridge_status.get("fri_can_start_motion") and not last_bridge_status.get("recovery_required"))
                except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                    last_status_error = str(exc)
                    bridge_ready = False
            if fri_confirmed and bridge_ready:
                if stable_since is None:
                    stable_since = time.monotonic()
                elif time.monotonic() - stable_since >= stable_time:
                    self.DebugMessage(f"FRI control strategy {new_strategy} is stable and bridge is ready for motion.")
                    return
            else:
                stable_since = None
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        self._refresh_state()
        with self._fri_lock:
            session, mode, quality = self._fri_session_state, self._fri_control_mode, self._fri_quality
            last_state_age = time.monotonic() - getattr(self, "_last_state_at", 0.0)
        raise TimeoutError(
            f"FRI did not stabilize control strategy {new_strategy} within {timeout:g} s "
            f"(actual={self.GetActualStrategy()}, session={session}, mode={mode}, quality={quality}, "
            f'state_age={last_state_age:.3f}s, bridge_can_start={last_bridge_status.get("fri_can_start_motion")}, '
            f'fri_ready={last_bridge_status.get("fri_ready")}, recovery_required={last_bridge_status.get("recovery_required")}, '
            f'fault_reason={last_bridge_status.get("fault_reason")}, bridge_status_error={last_status_error}).'
        )

    def ResetCurrentTarget(self, do_move: bool = False, **kwargs: Any) -> int:
        """
        Reset the local RBS target using the base implementation.

        Parameters
        ----------
        do_move : bool, optional
            Forwarded to the base RBS implementation.
        **kwargs : Any
            Additional reset arguments.

        Returns
        -------
        int
            Result from the base RBS implementation.

        Notes
        -----
        This method remains available for explicit RBS target resets, but it
        is not called implicitly by strategy configuration.
        """
        return robot.ResetCurrentTarget(self, do_move=do_move, **kwargs)

    def _ffs_success(self, request: str) -> bool:
        """
        Send a text configuration command through the bridge FFS channel.

        Parameters
        ----------
        request : str
            FlexibleFriServer command line.

        Returns
        -------
        bool
            True if the reply begins with ``OK``.
        """
        action = request.split(maxsplit=1)[0]
        self.DebugMessage(f"Sending FFS command: {action}.")
        try:
            result = self._require_control().ffs_command(request)
        except Exception as exc:
            self.DebugMessage(f"FFS command {action} failed: {exc}.")
            raise
        if not result.startswith("OK"):
            self.DebugMessage(f"FFS command {action} not accepted: {result}.")
            self.WarningMessage(f"FFS rejected {action}: {result}")
            return False
        self.DebugMessage(f"FFS command {action} accepted: {result}.")
        return True

    def _SetJointPosition(self) -> bool:
        """
        Request FFS joint-position control.

        Returns
        -------
        bool
            True when FFS accepts the request.
        """
        return self._ffs_success("JointPosition")

    def _SetJointImpedance(self, stiffness: Optional[ArrayLike] = None, damping: Optional[ArrayLike] = None) -> bool:
        """
        Request FFS joint-impedance control.

        Parameters
        ----------
        stiffness : ArrayLike, optional
            Joint stiffness vector with seven elements in N m/rad.
        damping : ArrayLike, optional
            Seven normalized joint damping values.

        Returns
        -------
        bool
            True when FFS accepts the request; False if the FRI period exceeds
            five milliseconds or FFS rejects the command.
        """
        if self._fri_tsamp is not None and self._fri_tsamp > 0.005:
            self.DebugMessage(f"Joint impedance not selected: FRI sample time {self._fri_tsamp:g} s exceeds 0.005 s.")
            self.WarningMessage("Joint impedance requires FRI sample time <= 5 ms")
            return False
        stiff = self._joint_stiffness if stiffness is None else vector(stiffness, dim=self.nj)
        damp = self._joint_damping if damping is None else vector(damping, dim=self.nj)
        return self._ffs_success("JointImpedance " + " ".join(f"{v:.6g}" for v in np.hstack((stiff, damp))))

    def _SetCartesianImpedance(self, stiffness: Optional[ArrayLike] = None, damping: Optional[ArrayLike] = None) -> bool:
        """
        Request FFS Cartesian-impedance control.

        Parameters
        ----------
        stiffness : ArrayLike, optional
            Six translational and rotational stiffness values.
        damping : ArrayLike, optional
            Six normalized damping values.

        Returns
        -------
        bool
            True if FFS accepts the request; False if the FRI period exceeds
            five milliseconds or FFS rejects the command.
        """
        if self._fri_tsamp is not None and self._fri_tsamp > 0.005:
            self.DebugMessage(f"Cartesian impedance not selected: FRI sample time {self._fri_tsamp:g} s exceeds 0.005 s.")
            self.WarningMessage("Cartesian impedance requires FRI sample time <= 5 ms")
            return False
        stiff = self._cart_stiffness if stiffness is None else vector(stiffness, dim=6)
        damp = self._cart_damping if damping is None else vector(damping, dim=6)
        return self._ffs_success("CartesianImpedance " + " ".join(f"{v:.6g}" for v in np.hstack((stiff, damp))))

    def SetFRITsamp(self, tsamp: float, wait: bool = True, timeout: float = 5.0) -> None:
        """Request an FRI sample period and optionally wait for confirmation.

        Parameters
        ----------
        tsamp : float
            Requested FRI sample time in seconds: 1, 2, 5, or 10 ms.
            Impedance strategies require at most 5 ms.
        wait : bool, optional
            Wait for a new, fresh FRI state confirming the requested period
            and return to the prior commanding state, by default True.
        timeout : float, optional
            Maximum wait for FRI confirmation after FFS acceptance in seconds,
            by default 5.0; must be positive and finite.

        Raises
        ------
        ValueError
            Invalid period or timeout.
        RuntimeError
            The FFS request is rejected or control is unavailable.
        TimeoutError
            FFS accepted the request but FRI did not confirm the period and
            restore the previous commanding state within ``timeout``.

        Notes
        -----
        FFS ``OK`` acknowledges the session reconfiguration, not its FRI
        confirmation. The method requires a state received *after* the FFS
        request and, if commanding was active before the change, a fresh
        ``COMMANDING_ACTIVE`` state with the synchronized strategy. It does
        not modify the independent RBS command period ``self.tsamp``.
        A timeout does not initiate ErrorRecovery() or revert the period.
        """
        timeout = float(timeout)
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("FRI sample time confirmation timeout must be positive and finite")
        self._require_control()
        tsamp = float(tsamp)
        if not np.isfinite(tsamp) or not any(abs(tsamp - value) < 1e-9 for value in (0.001, 0.002, 0.005, 0.01)):
            raise ValueError("FRI sample time must be one of 1, 2, 5, 10 ms")
        if self._control_strategy in ("JointImpedance", "CartesianImpedance") and tsamp > 0.005:
            raise ValueError("Impedance mode requires FRI sample time <= 5 ms")
        self._refresh_state()
        with self._fri_lock:
            if self._fri_tsamp is not None and abs(self._fri_tsamp - tsamp) < 1e-9:
                self.DebugMessage(f"FRI sample time already set to {tsamp:g} s; no FFS command sent.")
                return
            before = (self._last_state_sequence, getattr(self, "_last_received_ns", None))
            was_commanding = self._fri_session_state == self._FRI_COMMANDING_ACTIVE and self._strategy_synchronized
        if not self._ffs_success(f"sample {int(round(tsamp * 1000))}"):
            self.DebugMessage(f"FRI sample time not changed to {tsamp:g} s: FFS rejected the request.")
            raise RuntimeError("FFS rejected requested FRI sample time")
        self.DebugMessage(f"FRI sample time change to {tsamp:g} s accepted by FFS (awaiting confirmation from FRI state).")
        if not wait:
            return
        deadline = time.monotonic() + timeout
        while True:
            fresh = self._refresh_state()
            with self._fri_lock:
                new_packet = (self._last_state_sequence, getattr(self, "_last_received_ns", None)) != before
                period_matches = self._fri_tsamp is not None and abs(self._fri_tsamp - tsamp) < 1e-9
                session_ready = self._fri_session_state == self._FRI_COMMANDING_ACTIVE if was_commanding else self._fri_session_state in (2, self._FRI_COMMANDING_ACTIVE)
                strategy_ready = self._strategy_synchronized and not self._strategy_pending if was_commanding else True
            if fresh and new_packet and period_matches and session_ready and strategy_ready:
                self.DebugMessage(f"FRI sample time confirmed: {tsamp:g} s.")
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
        raise TimeoutError(f"FRI did not confirm sample time {tsamp:g} s within {timeout:g} s (actual={self._fri_tsamp}, session={self._fri_session_state}).")

    def StopController(self) -> None:
        """
        Request FFS controller stop without closing the UDP client.

        Notes
        -----
        Unlike RBS ``Stop()``, this is an FFS controller command.
        """
        if self._ffs_success("stop"):
            self._control_strategy = None
            self._strategy_initialized = True
            self._strategy_synchronized = False
            self._strategy_pending = False
            self.DebugMessage("Controller stopped by FFS; local control strategy cleared.")
        else:
            self.DebugMessage("Controller stop not executed; local control strategy unchanged.")

    def CloseFRIServer(self) -> None:
        """Request termination of Sunrise FlexibleFriServer through FFS."""
        if self._ffs_success("quit"):
            self._control_strategy = None
            self._strategy_initialized = True
            self._strategy_synchronized = False
            self._strategy_pending = False
            self.DebugMessage("FFS server quit accepted; local control strategy cleared.")
        else:
            self.DebugMessage("FFS server quit not executed; local control strategy unchanged.")

    def Check(self, silent: bool = False) -> list[str]:
        """
        Report detected bridge and FRI fault conditions.

        Parameters
        ----------
        silent : bool, optional
            Retained for RBS API compatibility.

        Returns
        -------
        list[str]
            Fault and recovery status identifiers, or an empty list.
        """
        if not self.isConnected():
            return ["FRI_NOT_CONNECTED"]
        status = self._require_bridge().get_status()
        problems = []
        if status.get("fault_reason") not in (None, "NONE"):
            problems.append(str(status["fault_reason"]))
        if status.get("recovery_required"):
            problems.append("RECOVERY_REQUIRED")
        if not status.get("fri_ready"):
            problems.append("FRI_NOT_READY")
        with self._fri_lock:
            if self._strategy_initialized and not self._strategy_pending and self._fri_session_state == self._FRI_COMMANDING_ACTIVE and self._control_strategy is not None and self._FRI_STRATEGY_MAP.get(self._fri_control_mode) not in (None, self._control_strategy):
                problems.append("STRATEGY_MISMATCH")
        return problems

    def GetBridgeStatus(self) -> dict[str, Any]:
        """
        Return FRI, motion, ownership and UDP diagnostics.

        Returns
        -------
        dict[str, Any]
            Bridge status as returned by the RBU2 protocol.
        """
        return self._require_bridge().get_status()

    def PrintFRIStatus(self) -> dict[str, Any]:
        """Print a concise FRI/bridge status snapshot and return its values.

        Returns
        -------
        dict[str, Any]
            Human-readable FRI status values and relevant bridge diagnostics.
            A missing or unreadable bridge status is reported in ``status_error``.

        Notes
        -----
        ``FRI commanding active`` refers to the FRI session, whereas ``Bridge
        motion state`` refers to whether an RBS reference stream is running.
        ``Can start motion`` is the bridge permission and does not imply that
        the robot is currently executing an RBS motion.
        """
        connected = bool(self._refresh_state())
        with self._fri_lock:
            session = self._fri_session_state
            quality = self._fri_quality
            mode = self._fri_control_mode
            tsamp = self._fri_tsamp
            expected = self._control_strategy
            synchronized = bool(self._strategy_synchronized and not self._strategy_pending and connected)
            pending = bool(self._strategy_pending)
        session_names = {0: "IDLE", 1: "MONITORING_WAIT", 2: "MONITORING_READY", 3: "COMMANDING_WAIT", 4: "COMMANDING_ACTIVE"}
        quality_names = {0: "POOR", 1: "FAIR", 2: "GOOD", 3: "EXCELLENT"}
        # Never report cached telemetry as current when the FRI stream is unavailable.
        session, quality, mode, tsamp = (session, quality, mode, tsamp) if connected else (None, None, None, None)
        actual = self._FRI_STRATEGY_MAP.get(mode) if connected and session == self._FRI_COMMANDING_ACTIVE else None
        status_error = None
        status = {}
        if self._bridge is not None:
            try:
                status = self.GetBridgeStatus()
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                status_error = str(exc)
        recovery = status.get("recovery_required")
        info = {
            "fri_connected": connected,
            "fri_session_state": session,
            "fri_session_name": session_names.get(session, "UNKNOWN") if connected else None,
            "fri_connection_quality": quality,
            "fri_quality_name": quality_names.get(quality, "UNKNOWN") if connected else None,
            "fri_commanding_active": session == self._FRI_COMMANDING_ACTIVE if connected else None,
            "fri_sample_time": tsamp,
            "fri_control_mode": mode,
            "fri_control_strategy": actual,
            "rbs_control_strategy": expected,
            "strategy_synchronized": synchronized if connected else None,
            "strategy_pending": pending,
            "fri_ready": bool(status.get("fri_ready") and not recovery) if connected and status else None,
            "fri_can_start_motion": bool(status.get("fri_can_start_motion") and not recovery) if connected and status else None,
            "bridge_motion_state": status.get("motion_state") if connected else None,
            "bridge_client_state": status.get("client_state") if connected else None,
            "recovery_required": recovery if connected else None,
            "fault_reason": status.get("fault_reason") if connected else None,
            "fri_cycles": status.get("fri_cycles") if connected else None,
            "status_error": status_error,
        }
        labels = (
            ("FRI connected", "fri_connected"),
            ("FRI session state", "fri_session_state"),
            ("FRI quality", "fri_connection_quality"),
            ("FRI commanding active", "fri_commanding_active"),
            ("FRI sample time [ms]", "fri_sample_time"),
            ("FRI control mode", "fri_control_mode"),
            ("FRI control strategy", "fri_control_strategy"),
            ("RBS control strategy", "rbs_control_strategy"),
            ("Strategy synchronized", "strategy_synchronized"),
            ("Strategy change pending", "strategy_pending"),
            ("FRI ready", "fri_ready"),
            ("Can start motion", "fri_can_start_motion"),
            ("Bridge motion state", "bridge_motion_state"),
            ("Bridge client state", "bridge_client_state"),
            ("Recovery required", "recovery_required"),
            ("Fault reason", "fault_reason"),
            ("FRI cycles", "fri_cycles"),
            ("Bridge status error", "status_error"),
        )
        print("FRI / bridge status")
        print("-" * 53)
        for label, key in labels:
            value = info[key]
            if key == "fri_session_state":
                value = f'{value} ({info["fri_session_name"]})' if value is not None else None
            elif key == "fri_connection_quality":
                value = f'{value} ({info["fri_quality_name"]})' if value is not None else None
            elif key == "fri_sample_time" and value is not None:
                value = f"{1000 * value:g}"
            print(f"{label:29s}: {value}")
        return info

    def GetState(self) -> None:
        """
        Update the RBS robot state in place from cached FRI data.

        Returns
        -------
        None
            Measurements are copied into ``self._actual``; no state container
            is returned.

        Notes
        -----
        FRI provides joint-side state. Cartesian pose and velocity are calculated
        from the measured joint positions and velocities using the RBS kinematic
        model.
        This method neither waits for a new FRI packet nor checks whether the
        cached measurements are fresh; use :meth:`isConnected` to check freshness.
        """
        self._refresh_state()
        with self._fri_lock:
            q = self._q_meas.copy()
            qdot = self._qdot_est.copy()
            trq = self._tau_meas.copy()
            trq_ext = self._tau_ext.copy()

        self._actual.q = q
        self._actual.qdot = qdot
        self._actual.trq = trq
        self._actual.trqExt = trq_ext

        # FRI gives joint state, not TCP pose.
        # This is calculated actual pose from measured joints.
        x, J = self.Kinmodel(self._actual.q)
        self._actual.x = x.copy()
        self._actual.v = J @ self._actual.qdot

        self._tt = self.simtime()
        self._last_update = self.simtime()

    @property
    def q_cmd(self) -> JointConfigurationType:
        """
        Get the last joint position command sent to FRI.

        Returns
        -------
        np.ndarray
            Last commanded joint positions [rad], shape (nj,).
        """
        return self.GetFRICommandedQ()

    def GetFRICommandedQ(self) -> JointConfigurationType:
        """Return the last joint position command sent to FRI.

        Returns
        -------
        np.ndarray
            Last commanded joint positions [rad], shape (7,).

        Raises
        ------
        RuntimeError
            If FRI command diagnostics are unavailable.
        """
        status = self.GetBridgeStatus()
        diag = status.get("fri_command_diagnostics", {})

        if not diag.get("available", False):
            raise RuntimeError("FRI command diagnostics unavailable")

        return np.asarray(diag["output_q"], dtype=float).copy()

    def GoTo_T(self, x: Union[Pose3DType, HomogeneousMatrixType], v: Optional[Velocity3DType] = None, FT: Optional[WrenchType] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """
        Move the robot to the target pose and velocity in Cartesian space.

        Parameters
        ----------
        x : Union[Pose3DType, HomogeneousMatrixType]
            Target end-effector pose as ``[p, Q]`` with shape ``(7,)`` or as a
            homogeneous transformation matrix with shape ``(4, 4)``.
        v : Velocity3DType, optional
            Target end-effector velocity in Cartesian space. Default is a zero
            velocity vector ``(6,)``.
        FT : WrenchType, optional
            Target force/torque in Cartesian space. Default is a zero wrench vector
            ``(6,)``.
        wait : float, optional
            Compatibility argument retained from the generic RBS ``GoTo_T`` API.
            It is currently not used by this backend.
        **kwargs : Any
            Additional keyword arguments passed to :meth:`GoTo_TC`. The
            ``task_space`` option selects ``"World"``, ``"Robot"``, or
            ``"Object"`` coordinates and defaults to ``"World"``.

        Returns
        -------
        int
            A value from :class:`~robotblockset.robots.MotionResultCodes`.

        Raises
        ------
        ValueError
            If the provided task space is not supported.

        Notes
        -----
        Unlike the generic RBS implementation, the FRI bridge backend does not use
        ``GoTo_X`` for direct task-space commanding. Cartesian targets are routed
        through :meth:`GoTo_TC`, which performs the kinematic conversion before the
        command is sent through the FRI joint-command path. World- and object-frame
        targets are transformed into the robot base frame before that conversion.
        """
        self._require_control()
        x = x2x(x)
        v = np.zeros(6) if v is None else vector(v, dim=6)
        FT = np.zeros(6) if FT is None else vector(FT, dim=6)

        task_space = kwargs.get("task_space", "World")
        if check_option(task_space, "World"):
            x = self.WorldToBase(x)
            v = self.WorldToBase(v, typ="Twist")
            FT = self.WorldToBase(FT, typ="Wrench")
        elif check_option(task_space, "Robot"):
            pass
        elif check_option(task_space, "Object"):
            x = self.ObjectToWorld(x)
            v = self.ObjectToWorld(v)
            FT = self.ObjectToWorld(FT)
            x = self.WorldToBase(x)
            v = self.WorldToBase(v, typ="Twist")
            FT = self.WorldToBase(FT, typ="Wrench")
        else:
            raise ValueError(f"Task space '{task_space}' not supported")

        self._command.rx = x
        self._command.rv = v
        self._last_status = self.GoTo_TC(x, v=v, FT=FT, **kwargs)
        return self._last_status

    def GetJointCompliance(self) -> tuple[JointConfigurationType, JointConfigurationType]:
        """
        Return the stored joint stiffness and damping settings.

        Returns
        -------
        tuple[JointConfigurationType, JointConfigurationType]
            Joint stiffness in N m/rad and normalized damping, each shape
            ``(7,)``. The returned arrays are independent copies of the stored settings.
        """
        return self._joint_stiffness.copy(), self._joint_damping.copy()

    def SetJointCompliance(self, stiffness: Optional[Union[float, ArrayLike]] = None, damping: Optional[Union[float, ArrayLike]] = None, hold_pose: bool = True) -> None:
        """
        Set joint stiffness and/or damping for joint-impedance control.

        Parameters
        ----------
        stiffness : float or ArrayLike, optional
            Joint stiffness in N m/rad. A scalar applies to all joints; a
            length-7 vector sets each joint. None retains the stored values.
        damping : float or ArrayLike, optional
            Normalized joint damping. A scalar applies to all joints; a
            length-7 vector sets each joint. None retains the stored values.
        hold_pose : bool, optional
            Compatibility argument retained from the generic RobotBlockSet
            compliance API. The KUKA backend does not use this value.

        Returns
        -------
        None
            This method updates joint compliance in place.

        Raises
        ------
        ValueError
            If stiffness or damping cannot be converted to a length-7 vector.

        Notes
        -----
        If the requested values are already stored, no command is sent. When
        joint-impedance control is inactive, the values are cached for the
        next activation. A rejected FFS request leaves the stored values unchanged.
        """
        self._require_control()

        new_stiffness = self._joint_stiffness if stiffness is None else np.full(self.nj, stiffness) if isscalar(stiffness) else vector(stiffness, dim=self.nj)
        new_damping = self._joint_damping if damping is None else np.full(self.nj, damping) if isscalar(damping) else vector(damping, dim=self.nj)

        if np.array_equal(new_stiffness, self._joint_stiffness) and np.array_equal(new_damping, self._joint_damping):
            self.DebugMessage("Joint compliance already set to requested values.")
            return

        if self.isActive() and self._control_strategy == "JointImpedance":
            if not self._SetJointImpedance(stiffness=new_stiffness, damping=new_damping):
                self.DebugMessage("Joint compliance was not updated.")
                return
            self._joint_stiffness = new_stiffness.copy()
            self._joint_damping = new_damping.copy()
            self.DebugMessage("Joint compliance updated.")
        else:
            self._joint_stiffness = new_stiffness.copy()
            self._joint_damping = new_damping.copy()
            self.DebugMessage("Joint impedance controller is not active! Compliance has been stored and will be applied when controller is activated.")

    def GetJointStiffness(self) -> JointConfigurationType:
        """
        Return the stored joint stiffness vector.

        Returns
        -------
        JointConfigurationType
            Stored joint stiffness in N m/rad, shape ``(7,)``. Returns the
            independent copy of the internal array.
        """
        return self._joint_stiffness.copy()

    def SetJointStiffness(self, stiffness: Optional[Union[float, ArrayLike]] = None, hold_pose: bool = True) -> None:
        """
        Set joint stiffness while keeping the current joint damping.

        Parameters
        ----------
        stiffness : float or ArrayLike, optional
            Joint stiffness in N m/rad. A scalar applies to all joints; a
            length-7 vector sets each joint. None retains the stored values.
        hold_pose : bool, optional
            Compatibility argument retained from the generic RBS compliance API.
            The KUKA backend does not use this value.

        Returns
        -------
        None
            This method updates joint stiffness in place.

        Raises
        ------
        ValueError
            If stiffness cannot be converted to a length-7 vector.
        """
        self._require_control()
        self.SetJointCompliance(stiffness=stiffness, hold_pose=hold_pose)

    def GetJointDamping(self) -> JointConfigurationType:
        """
        Return the stored joint damping vector.

        Returns
        -------
        JointConfigurationType
            Stored normalized joint damping, shape ``(7,)``. Returns the
            independent copy of the internal array.
        """
        return self._joint_damping.copy()

    def SetJointDamping(self, damping: Optional[Union[float, ArrayLike]] = None, hold_pose: bool = True) -> None:
        """
        Set joint damping while keeping the current joint stiffness.

        Parameters
        ----------
        damping : float or ArrayLike, optional
            Normalized joint damping. A scalar applies to all joints; a
            length-7 vector sets each joint. None retains the stored values.
        hold_pose : bool, optional
            Compatibility argument retained from the generic RBS compliance API.
            The KUKA backend does not use this value.

        Returns
        -------
        None
            This method updates joint damping in place.

        Raises
        ------
        ValueError
            If damping cannot be converted to a length-7 vector.
        """
        self._require_control()
        self.SetJointCompliance(damping=damping, hold_pose=hold_pose)

    def SetJointSoft(self, stiffness_factor: Union[float, ArrayLike], hold_pose: bool = True) -> None:
        """
        Scale joint stiffness relative to the KUKA default values.

        Parameters
        ----------
        stiffness_factor : float or ArrayLike
            Relative stiffness factor. A scalar applies to every joint; otherwise
            a length-7 vector is expected.
        hold_pose : bool, optional
            Compatibility argument retained from the generic RBS compliance API.
            The KUKA backend does not use this value.

        Returns
        -------
        None
            This method updates joint stiffness in place.

        Raises
        ------
        ValueError
            If a non-scalar stiffness factor cannot be converted to a length-7 vector.

        Notes
        -----
        The stiffness factors are clipped to ``[0, 1]`` before being applied to the
        KUKA default joint stiffness. Joint damping is left unchanged.
        """
        self._require_control()
        if isscalar(stiffness_factor):
            fac = np.ones(7) * stiffness_factor
        else:
            fac = vector(stiffness_factor, dim=7)
        fac = np.clip(fac, 0.0, 1.0)
        self.SetJointStiffness(stiffness=self._kuka_default.JointStiffness * fac, hold_pose=hold_pose)

    def GetCartesianCompliance(self) -> tuple[Velocity3DType, Velocity3DType]:
        """
        Return the stored Cartesian stiffness and damping settings.

        Returns
        -------
        tuple[Velocity3DType, Velocity3DType]
            Cartesian stiffness and normalized damping, each shape ``(6,)``,
            translation followed by rotation. Stiffness units are N/m and
            N m/rad. The returned arrays are independent copies of the stored settings.
        """
        return self._cart_stiffness.copy(), self._cart_damping.copy()

    def SetCartesianCompliance(self, stiffness: Optional[Union[float, ArrayLike]] = None, damping: Optional[Union[float, ArrayLike]] = None, hold_pose: bool = True) -> None:
        """
        Set Cartesian stiffness and/or damping for impedance control.

        Parameters
        ----------
        stiffness : float or ArrayLike, optional
            Cartesian stiffness, translation followed by rotation, in N/m and
            N m/rad. A scalar applies to all six axes; a length-6 vector sets
            each axis. None retains the stored values.
        damping : float or ArrayLike, optional
            Normalized Cartesian damping, translation followed by rotation.
            A scalar applies to all six axes; a length-6 vector sets each axis.
            None retains the stored values.
        hold_pose : bool, optional
            Compatibility argument retained from the generic RobotBlockSet
            compliance API. The KUKA backend does not use this value.

        Returns
        -------
        None
            This method updates Cartesian compliance in place.

        Raises
        ------
        ValueError
            If stiffness or damping cannot be converted to a length-6 vector.

        Notes
        -----
        If the requested values are already stored, no command is sent. When
        Cartesian-impedance control is inactive, the values are cached for the
        next activation. A rejected FFS request leaves the stored values unchanged.
        """
        self._require_control()

        new_stiffness = self._cart_stiffness if stiffness is None else np.full(6, stiffness) if isscalar(stiffness) else vector(stiffness, dim=6)
        new_damping = self._cart_damping if damping is None else np.full(6, damping) if isscalar(damping) else vector(damping, dim=6)

        if np.array_equal(new_stiffness, self._cart_stiffness) and np.array_equal(new_damping, self._cart_damping):
            self.DebugMessage("Cartesian compliance already set to requested values.")
            return

        if self.isActive() and self._control_strategy == "CartesianImpedance":
            if not self._SetCartesianImpedance(stiffness=new_stiffness, damping=new_damping):
                self.DebugMessage("Cartesian compliance was not updated.")
                return
            self._cart_stiffness = new_stiffness.copy()
            self._cart_damping = new_damping.copy()
            self.DebugMessage("Cartesian compliance updated.")
        else:
            self._cart_stiffness = new_stiffness.copy()
            self._cart_damping = new_damping.copy()
            self.DebugMessage("Cartesian impedance controller is not active! Compliance has been stored and will be applied when controller is activated.")

    def GetCartesianStiffness(self) -> Velocity3DType:
        """
        Return the stored Cartesian stiffness vector.

        Returns
        -------
        Velocity3DType
            Stored Cartesian stiffness, shape ``(6,)``, translation in N/m
            followed by rotation in N m/rad. Returns an independent copy of the internal array.
        """
        return self._cart_stiffness.copy()

    def SetCartesianStiffness(self, stiffness: Optional[Union[float, ArrayLike]] = None, hold_pose: bool = True) -> None:
        """
        Set Cartesian stiffness while keeping the current damping.

        Parameters
        ----------
        stiffness : float or ArrayLike, optional
            Cartesian stiffness, translation followed by rotation, in N/m and
            N m/rad. A scalar applies to all six axes; a length-6 vector sets
            each axis. None retains the stored values.
        hold_pose : bool, optional
            Compatibility argument retained from the generic RBS compliance API.
            The KUKA backend does not use this value.

        Returns
        -------
        None
            This method updates Cartesian stiffness in place.

        Raises
        ------
        ValueError
            If stiffness cannot be converted to a length-6 vector.
        """
        self._require_control()
        self.SetCartesianCompliance(stiffness=stiffness, hold_pose=hold_pose)

    def GetCartesianDamping(self) -> Velocity3DType:
        """
        Return the stored Cartesian damping vector.

        Returns
        -------
        Velocity3DType
            Stored normalized Cartesian damping, shape ``(6,)``, translation
            followed by rotation. Returns an independent copy of the internal array.
        """
        return self._cart_damping.copy()

    def SetCartesianDamping(self, damping: Optional[Union[float, ArrayLike]] = None, hold_pose: bool = True) -> None:
        """
        Set Cartesian damping while keeping the current stiffness.

        Parameters
        ----------
        damping : float or ArrayLike, optional
            Normalized Cartesian damping, translation followed by rotation.
            A scalar applies to all six axes; a length-6 vector sets each axis.
            None retains the stored values.
        hold_pose : bool, optional
            Compatibility argument retained from the generic RBS compliance API.
            The KUKA backend does not use this value.

        Returns
        -------
        None
            This method updates Cartesian damping in place.

        Raises
        ------
        ValueError
            If damping cannot be converted to a length-6 vector.
        """
        self._require_control()
        self.SetCartesianCompliance(damping=damping, hold_pose=hold_pose)

    def SetCartesianSoft(self, stiffness: Union[float, ArrayLike], hold_pose: bool = True) -> None:
        """
        Scale Cartesian stiffness relative to the KUKA default values.

        Parameters
        ----------
        stiffness : float or ArrayLike
            Relative stiffness factor. A scalar, length-2, length-3, or length-6
            vector may be supplied.
        hold_pose : bool, optional
            Compatibility argument retained from the generic RBS compliance API.
            The KUKA backend does not use this value.

        Returns
        -------
        None
            This method updates Cartesian stiffness in place.

        Raises
        ------
        ValueError
            If the stiffness factor has an unsupported shape.

        Notes
        -----
        A scalar scales all Cartesian axes. A length-2 vector scales translation and
        rotation separately, a length-3 vector is applied to both translation and
        rotation, and a length-6 vector scales each axis independently. Factors are
        clipped to ``[0, 1]``. Cartesian damping is left unchanged.
        """
        self._require_control()
        if isscalar(stiffness):
            fac_p = np.ones(3) * stiffness
            fac_r = fac_p
        elif isvector(stiffness, dim=2):
            fac_p = np.ones(3) * stiffness[0]
            fac_r = np.ones(3) * stiffness[1]
        elif isvector(stiffness, dim=3):
            fac_p = stiffness
            fac_r = stiffness
        else:
            fac = vector(stiffness, dim=6)
            fac_p = fac[:3]
            fac_r = fac[3:]

        fac_p = np.clip(fac_p, 0.0, 1.0)
        fac_r = np.clip(fac_r, 0.0, 1.0)
        fac = np.hstack((fac_p, fac_r))
        self.SetCartesianStiffness(stiffness=self._kuka_default.CartesianStiffness * fac, hold_pose=hold_pose)

    def __del__(self) -> None:
        """Close bridge resources during garbage collection, if available."""
        try:
            self.StopFRIClient()
        except Exception:
            pass
