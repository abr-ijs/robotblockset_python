"""UR10 robot interface using the UR RTDE protocol.

This module provides a high-level `ur10` robot class built on RobotBlockSet,
wrapping Universal Robots' RTDE control, receive, IO, and dashboard interfaces.
It also defines status codes and helpers for interpreting robot and safety state.

Copyright (c) 2025- Jozef Stefan Institute

Authors: Leon Zlajpah.
"""

import numpy as np
from time import sleep
from enum import IntEnum
from typing import Optional, Iterable, Union, Any, Tuple, List
from threading import Thread, RLock
from copy import copy
import warnings

from robotblockset.transformations import map_pose, pa2x, x2pa, x2x, t2x, x2t, world2frame
from robotblockset.robots import robot, MotionResultCodes, CommandModeCodes
from robotblockset.robot_spec import ur10_spec, ur10e_spec
from robotblockset.tools import rbs_type, isscalar, vector, isvector, check_option, load_params
from robotblockset.robot_models import kinmodel_ur10, kinmodel_ur10e
from robotblockset.rbs_typing import (
    ArrayLike,
    HomogeneousMatrixType,
    JointConfigurationType,
    JointPathType,
    JointTorqueType,
    JointVelocityType,
    Pose3DType,
    QuaternionType,
    RotationMatrixType,
    TCPType,
    Vector3DType,
    Velocity3DType,
    WrenchType,
    JacobianType,
)

try:
    from rtde_control import RTDEControlInterface as RTDEControl
    from rtde_receive import RTDEReceiveInterface as RTDEReceive
    from rtde_io import RTDEIOInterface as RTDEIO
    from dashboard_client import DashboardClient
except Exception as e:
    raise ModuleNotFoundError(f"{e}\nPython interface for RTDE not installed. \nYou can install ur_rtde through pip:\n   pip install ur_rtde") from None


class URStatusCode(IntEnum):
    """Status and error codes used by the UR RTDE robot interface."""

    OK = 0
    # Connection layer
    NOT_CONNECTED = 10
    # Safety layer
    EMERGENCY_STOP = 20
    PROTECTIVE_STOP = 21
    SAFEGUARD_STOP = 22
    SAFETY_FAULT = 23
    SAFETY_VIOLATION = 24
    SAFETY_STOPPED = 25
    # Robot mode / state layer
    RECOVERY_MODE = 30
    POWER_OFF = 31
    POWER_ON_NO_MOTION = 32
    BACKDRIVE = 33
    DISCONNECTED = 34
    NO_CONTROLLER = 35
    BOOTING = 36
    UPDATING_FIRMWARE = 37
    CONFIRM_SAFETY = 38
    STATUS_UNAVAILABLE = 39
    # Advisory
    REDUCED_MODE = 90


UR_CODE_DESCRIPTIONS = {
    URStatusCode.OK: "OK",
    URStatusCode.NOT_CONNECTED: "One or more RTDE/Dashboard sockets not connected",
    URStatusCode.EMERGENCY_STOP: "Emergency stop active (system/robot E-stop)",
    URStatusCode.PROTECTIVE_STOP: "Protective stop active",
    URStatusCode.SAFEGUARD_STOP: "Safeguard stop active (safety device triggered)",
    URStatusCode.SAFETY_FAULT: "Safety fault",
    URStatusCode.SAFETY_VIOLATION: "Safety violation (limits exceeded)",
    URStatusCode.SAFETY_STOPPED: "Stopped due to safety (generic)",
    URStatusCode.RECOVERY_MODE: "Recovery mode",
    URStatusCode.POWER_OFF: "Controller powered off",
    URStatusCode.POWER_ON_NO_MOTION: "Powered/idle; drives not enabled",
    URStatusCode.BACKDRIVE: "Backdrive / hand-guiding active",
    URStatusCode.DISCONNECTED: "Robot disconnected",
    URStatusCode.NO_CONTROLLER: "No controller detected",
    URStatusCode.BOOTING: "Controller booting",
    URStatusCode.UPDATING_FIRMWARE: "Updating firmware",
    URStatusCode.CONFIRM_SAFETY: "Safety confirmation required",
    URStatusCode.STATUS_UNAVAILABLE: "Robot safety status unavailable",
    URStatusCode.REDUCED_MODE: "Reduced mode active",
}

_SAFETY_BIT_NAMES = {
    0: "normal_mode",
    1: "reduced_mode",
    2: "protective_stopped",
    3: "recovery_mode",
    4: "safeguard_stopped",
    5: "system_emergency_stopped",
    6: "robot_emergency_stopped",
    7: "emergency_stopped",
    8: "violation",
    9: "fault",
    10: "stopped_due_to_safety",
}


def _active_safety_flags(bits: int, *, include_bit0: bool = False) -> list[str]:
    flags = []
    for i, name in _SAFETY_BIT_NAMES.items():
        if not include_bit0 and i == 0:
            continue
        if (bits >> i) & 1:
            flags.append(name)
    return flags


def _decode_robot_mode(mode: int) -> str:
    names = {
        -1: "NO_CONTROLLER",
        0: "DISCONNECTED",
        1: "CONFIRM_SAFETY",
        2: "BOOTING",
        3: "POWER_OFF",
        4: "POWER_ON",
        5: "IDLE",
        6: "BACKDRIVE",
        7: "RUNNING",
        8: "UPDATING_FIRMWARE",
    }
    return names.get(mode, f"UNKNOWN({mode})")


def _sbit(bits: int, idx: int) -> bool:
    return ((bits >> idx) & 1) == 1


class robot_ur_rtde(robot):
    """
    High-level interface for UR robots using the RTDE protocol.

    This class integrates the Universal Robots RTDE (Real-Time Data Exchange)
    interfaces for control, monitoring, and IO with the RobotBlockSet framework.
    It enables commanding joint or Cartesian motion, monitoring robot status,
    performing force control, and interacting with the dashboard client.

    Parameters
    ----------
    robot_name : str
        Name of the robot instance, used for logging and identification.
    host : str, optional
        IP address of the UR robot controller. Default is ``"192.168.56.101"``.
    frequency : float, optional
        RTDE frequency in Hz. Defaults to 125 for UR10 and 500 for UR10e.

    Attributes
    ----------
    Name : str
        Name of the robot instance.
    tsamp : float
        Sampling period: 1/frequency (UR10: 125 Hz; UR10e: 500 Hz).
    velocity : float
        Compatibility argument for servo commands; currently unused by RTDE.
    acceleration : float
        Compatibility argument for servo commands; currently unused by RTDE.
    lookahead_time : float
        Lookahead time for RTDE servoing.
    gain : float
        Gain applied to RTDE servoing.
    rtde_c : RTDEControl
        RTDE control interface instance.
    rtde_r : RTDEReceive
        RTDE receive (state feedback) interface instance.
    rtde_i : RTDEIO
        RTDE IO interface instance.
    dash_c : DashboardClient
        Dashboard interface for higher-level controller actions.

    Notes
    -----
    - Control commands are sent using the RTDE protocol at real-time rates.
    - Cartesian pose commands are automatically mapped to the robot base frame.
    - Force mode allows compliant movement based on external wrench feedback.
    - The robot must be powered on with drives enabled before motion commands.
    - Safety states and error codes can be interpreted using `Check()`.
    """

    def __init__(self, robot_name: str, host: str = "192.168.56.101", frequency: Optional[float] = None, **kwargs: Any) -> None:
        """
        Create a UR robot interface using the RTDE protocol.

        Parameters
        ----------
        robot_name : str
            Name of the robot instance, used for logging and identification.
        host : str, optional
            IP address of the UR robot controller. Default is ``"192.168.56.101"``.

        Returns
        -------
        None
            This constructor initializes the RTDE robot interface in place.
        """
        robot.__init__(self, **kwargs)

        self.Name = robot_name
        self.frequency: float = float(frequency if frequency is not None else (500 if isinstance(self, ur10e_spec) else 125))
        if not np.isfinite(self.frequency) or self.frequency <= 0:
            raise ValueError("frequency must be finite and positive")
        self.tsamp = 1.0 / self.frequency
        self._rtde_control_lock = RLock()
        self._state_lock = RLock()
        self._command_q_pending: bool = False
        self.velocity = 0.5
        self.acceleration = 0.5
        self.lookahead_time = 0.1
        self.gain = 300
        self._robottime = 0

        self._connected = False

        self._control_strategy = "JointPosition"

        try:
            self.rtde_c: RTDEControl = RTDEControl(host, self.frequency)
            self.rtde_r: RTDEReceive = RTDEReceive(host, self.frequency)
            self.rtde_i: RTDEIO = RTDEIO(host)
            self.dash_c: DashboardClient = DashboardClient(host)
            self.dash_c.connect()
        except Exception:
            self.Disconnect()
            raise
        self._internal_kinematics = False
        self.Message("Robot connected", 1)
        self.Init()

        self._connected = self.isConnected()
        self.DebugMessage("Initialized")

    def __del__(self) -> None:
        try:
            self.Disconnect()
        except Exception:
            # Construction may have failed before all interfaces were created.
            pass

    # States
    def GetState(self) -> None:
        """Read and cache the current robot state.

        Returns
        -------
        None
            This method refreshes the internal joint, Cartesian, and wrench state.
        """
        # Publish a complete object so readers retaining _actual see one cycle.
        with self._state_lock:
            actual = copy(self._actual)
            timestamp = self.rtde_r.getTimestamp()
            actual.q = rbs_type(self.rtde_r.getActualQ())
            actual.qdot = rbs_type(self.rtde_r.getActualQd())
            if self._default.Kinematics == "Robot":
                actual.x = pa2x(self.rtde_r.getActualTCPPose())
                actual.v = rbs_type(self.rtde_r.getActualTCPSpeed())
            else:
                actual.x, J = self.Kinmodel(actual.q, internal_kinematics=False)
                actual.v = J @ actual.qdot
            torque_reader = getattr(self.rtde_r, "getActualCurrentAsTorque", None)
            actual.trq = rbs_type(torque_reader()) if torque_reader else np.full(self.nj, np.nan)
            # RTDE provides no external joint torque measurement.
            actual.trqExt = np.full(self.nj, np.nan)
            # RTDE wrench is at TCP, with axes aligned to the robot base.
            tcp_pose = x2t(pa2x(self.rtde_r.getActualTCPPose()))
            tcp_wrench = world2frame(self.rtde_r.getActualTCPForce(), tcp_pose[:3, :3])
            actual.FT = world2frame(tcp_wrench, np.linalg.inv(self.TCP) @ self.FTFrame, typ="Wrench")
            self._robottime = timestamp
            self._actual = actual
            self._tt = self.simtime()
            self._last_update = self._tt

    # Strategies
    def AvailableStrategies(self) -> List[str]:
        """
        Get the available control strategies for the robot.

        Returns
        -------
        List[str]
            Names of the supported control strategies.
        """
        return ["JointPosition", "CartesianPosition", "JointPositionForced"]

    def SetStrategy(self, new_strategy: str, **kwargs) -> None:
        """
        Set the control strategy for the robot.

        Parameters
        ----------
        new_strategy : str
            Control strategy to activate.

        Returns
        -------
        None
            This method updates the active control strategy.
        """
        if new_strategy.lower() == "jointposition":
            self._control_strategy = "JointPosition"
        elif new_strategy.lower() == "jointpositionforced":
            self._control_strategy = "JointPositionForced"
        elif new_strategy.lower() == "cartesianposition":
            self._control_strategy = "CartesianPosition"
        else:
            raise ValueError(f"Strategy {new_strategy} is not supported")
        self.DebugMessage(f"Selected control strategy: {self._control_strategy}")

    def SetTeachMode(self) -> None:
        """
        Enable teach mode on the robot.

        Returns
        -------
        None
            This method enables hand-guiding mode through RTDE.
        """
        self._control_call("teachMode")
        self.DebugMessage("Robot is entering Teach mode.")

    def EndTeachMode(self) -> None:
        """
        Disable teach mode on the robot.

        Returns
        -------
        None
            This method restores the standard robot control mode.
        """
        self.ResetCurrentTarget()
        self._control_call("endTeachMode")
        self.DebugMessage("Robot is ending Teach mode.")

    # Status
    def isConnected(self) -> bool:
        """
        Checks if the robot is connected.

        Returns
        -------
        bool
            True if the robot is connected, False otherwise.
        """
        try:
            with self._rtde_control_lock:
                self._connected = all(getattr(self, name).isConnected() for name in ("rtde_c", "rtde_r", "dash_c"))
        except Exception:
            self._connected = False
        return self._connected

    def Connect(self) -> bool:
        """
        Attempt to reconnect all robot interfaces.

        Returns
        -------
        bool
            ``True`` if the reconnection was successful,
            ``False`` if it failed.

        Notes
        -----
        Each disconnected RTDE or Dashboard interface is reconnected before the
        aggregate connection state is refreshed.
        """
        with self._rtde_control_lock:
            for name in ("rtde_c", "rtde_r", "rtde_i", "dash_c"):
                interface = getattr(self, name, None)
                if interface is not None and not interface.isConnected():
                    if name == "dash_c":
                        interface.connect()
                    else:
                        interface.reconnect()
        return self.isConnected()

    def Disconnect(self) -> None:
        """Disconnect all active RTDE and dashboard interfaces.

        This method attempts to close the RTDE control, RTDE receive,
        RTDE I/O, and dashboard connections.

        Returns
        -------
        None

        Notes
        -----
        After calling this method, no robot commands can be executed until
        the robot is reconnected.
        """
        with getattr(self, "_rtde_control_lock", RLock()):
            for name in ("rtde_c", "rtde_r", "rtde_i", "dash_c"):
                interface = getattr(self, name, None)
                if interface is not None:
                    try:
                        interface.disconnect()
                    except Exception as exc:
                        warnings.warn(f"Failed to disconnect {name}: {exc}", RuntimeWarning)
            self._connected = False

    def isReady(self) -> bool:
        """
        Read live connection, robot mode and safety status.

        Returns
        -------
        bool
            `True` if the robot is ready, `False` otherwise.
        """
        return self.CheckStatus(silent=True)[0] in (URStatusCode.OK, URStatusCode.REDUCED_MODE)

    def isActive(self) -> bool:
        """
        Return current readiness, including connection and safety state.

        Returns
        -------
        bool
            `True` if the robot is active, `False` otherwise.
        """
        return self.isReady()

    def inMotion(self) -> bool:
        """
        Check if the robot is in motion.

        Returns
        -------
        bool
            `True` if the robot is in motion.

        Notes
        -----
        This function will always return `True` in modes other than the standard position mode, e.g. in force and teach mode.
        """
        return not self._control_call("isSteady")

    def isAsynchronousMotionRunning(self) -> bool:
        """
        Check if the robot is currently executing an asynchronous operation.

        Returns
        -------
        bool
            `True` if an asynchronous operation is running, `False` otherwise.
        Notes
        -----
        - Asynchronous operations include non-blocking movements or actions initiated through the RTDE interface.
        - This method relies on the RTDE control interface's ability to report the status of asynchronous operations.
        """
        return self._control_call("getAsyncOperationProgressEx").isAsyncOperationRunning()

    def PowerOn(self) -> None:
        """
        Power on the robot arm.

        Sends a command to the robot controller to enable power to the actuators.
        The robot remains stationary until brakes are released or motion is commanded.

        Returns
        -------
        None

        Notes
        -----
        - This does *not* automatically release the brakes.
        - To enable motion, call :meth:`BreakRelease()` afterward.
        """
        self.dash_c.powerOn()

    def PowerOff(self) -> None:
        """
        Power off the robot arm.

        Disables actuator power and stops any ongoing motion immediately.

        Returns
        -------
        None

        Notes
        -----
        - Should only be used when the robot is in a safe state.
        - The brakes will engage automatically to hold position.
        """
        self.dash_c.powerOff()

    def BrakeRelease(self) -> None:
        """
        Release the robot arm brakes.

        Enables movement of the robot after powering on. This allows motion
        commands to be executed. Required after calling :meth:`PowerOn()`.

        Returns
        -------
        None

        Notes
        -----
        - The robot must be powered on first via :meth:`PowerOn()`.
        - Use with caution—ensure the robot is in a safe environment.
        """
        self.dash_c.brakeRelease()

    def CheckStatus(self, silent: bool = False) -> tuple:
        """
        Check the current status of the robot.

        Parameters
        ----------
        silent : bool, optional
            If `True`, suppress status messages.

        Returns
        -------
        tuple[URStatusCode, list[str]]
            Status code and a list of short human-readable status descriptions.

        Note
        ----
        When not silent it prints detailed multi-line status & recovery hints.
        """
        lines = []
        code = URStatusCode.OK

        if not self.isConnected():
            return URStatusCode.NOT_CONNECTED, [UR_CODE_DESCRIPTIONS[URStatusCode.NOT_CONNECTED]]
        try:
            mode = self.rtde_r.getRobotMode()
            sbits = self.rtde_r.getSafetyStatusBits()
        except Exception as exc:
            if not silent:
                self.WarningMessage(f"Unable to read robot status: {exc}")
            return URStatusCode.STATUS_UNAVAILABLE, [UR_CODE_DESCRIPTIONS[URStatusCode.STATUS_UNAVAILABLE]]

        mode_name = _decode_robot_mode(mode)
        lines.append(f"RobotMode: {mode_name}")
        # lines.append(f"SafetyBits: 0b{sbits:11b}")
        active = _active_safety_flags(sbits, include_bit0=False)
        lines.append("Active safety flags: " + (", ".join(active) if active else "none"))

        # Decode bits
        is_reduced = _sbit(sbits, 1)
        is_protective = _sbit(sbits, 2)
        is_recovery = _sbit(sbits, 3)
        is_safeguard = _sbit(sbits, 4)
        is_sys_estop = _sbit(sbits, 5)
        is_robot_estop = _sbit(sbits, 6)
        is_estop = _sbit(sbits, 7)
        is_violation = _sbit(sbits, 8)
        is_fault = _sbit(sbits, 9)
        is_stopped_saf = _sbit(sbits, 10)

        # 3) Prioritized diagnosis
        if is_sys_estop or is_robot_estop or is_estop:
            code = URStatusCode.EMERGENCY_STOP
            lines.append("Recovery: Release all E-stops; reset on pendant/Dashboard.")
        elif is_protective:
            code = URStatusCode.PROTECTIVE_STOP
            lines.append("Recovery: Resolve cause; then 'Unlock protective stop'.")
        elif is_safeguard:
            code = URStatusCode.SAFEGUARD_STOP
            lines.append("Recovery: Restore safety device; reset safeguard stop.")
        elif is_fault:
            code = URStatusCode.SAFETY_FAULT
            lines.append("Recovery: Clear safety fault; check safety I/O; power cycle if needed.")
        elif is_violation:
            code = URStatusCode.SAFETY_VIOLATION
            lines.append("Recovery: Move back within safety limits; reset violation.")
        elif is_stopped_saf:
            code = URStatusCode.SAFETY_STOPPED
            lines.append("Recovery: Clear safety stop; reset on pendant/Dashboard.")

        if is_recovery and code == URStatusCode.OK:
            code = URStatusCode.RECOVERY_MODE
            lines.append("Hint: Robot in recovery mode; perform recovery on pendant.")

        # Robot modes are lower priority than connection and safety failures.
        if code == URStatusCode.OK:
            if mode == -1:
                code = URStatusCode.NO_CONTROLLER
                lines.append("Recovery: Check controller power/cabling.")
            elif mode == 0:
                code = URStatusCode.DISCONNECTED
                lines.append("Recovery: Check network and controller power.")
            elif mode == 1:
                code = URStatusCode.CONFIRM_SAFETY
            elif mode == 2:
                code = URStatusCode.BOOTING
                lines.append("Info: Booting; wait until idle.")
            elif mode == 3:
                code = URStatusCode.POWER_OFF
                lines.append("Recovery: Power on the robot.")
            elif mode in (4, 5):  # POWER_ON / IDLE
                code = URStatusCode.POWER_ON_NO_MOTION
                lines.append("Hint: Powered but idle; enable drives to start motion.")
            elif mode == 6:
                code = URStatusCode.BACKDRIVE
                lines.append("Hint: Exit backdrive/hand-guiding to enable motion.")
            elif mode == 8:
                code = URStatusCode.UPDATING_FIRMWARE
                lines.append("Info: Firmware update in progress.")
            elif mode != 7:
                code = URStatusCode.STATUS_UNAVAILABLE

        if is_reduced and code == URStatusCode.OK:
            code = URStatusCode.REDUCED_MODE
            lines.append("Advisory: Reduced mode active.")

        if mode == 7 and code == URStatusCode.OK:
            lines.append("OK: Robot RUNNING without safety stops.")

        msg = "\n".join(lines)
        code_int = int(code)
        if code_int == URStatusCode.OK:
            code_desc = []
        else:
            code_desc = [UR_CODE_DESCRIPTIONS.get(code, f"Unknown code {code_int}")]
        if not silent:
            self.Message(f"Robot status:\n{msg}", 1)
        return code, code_desc

    def Check(self, silent: bool = False) -> list:
        """
        Return human-readable robot status messages.

        Parameters
        ----------
        silent : bool, optional
            If `True`, suppress status messages.

        Returns
        -------
        list[str]
            Short human-readable status descriptions.

        Note
        ----
        When not silent it prints detailed multi-line status & recovery hints.
        """
        code, descriptions = self.CheckStatus(silent=silent)
        return [] if code == URStatusCode.REDUCED_MODE else descriptions

    def ErrorRecovery(self) -> bool:
        """Attempt to recover the robot from common recoverable errors.

        Returns
        -------
        bool
            `True` if recovery succeeded or no recovery was required, else `False`.
        """
        code, code_desc = self.CheckStatus(silent=True)
        if code in (URStatusCode.OK, URStatusCode.REDUCED_MODE):
            self.Message("No errors", 1)
            return True
        elif code == URStatusCode.PROTECTIVE_STOP:
            self.Message("Unlocking Protective Stop", 1)
            self.dash_c.unlockProtectiveStop()
            self._control_call("reuploadScript")
            return True
        else:
            self.ErrorMessage(f"Error: {code_desc}")
            return False

    # Movements
    def _control_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """
        Serialize access to the non-thread-safe control interface.

        Parameters
        ----------
        method : str
            Name of the control method to call.
        *args : Any
            Positional arguments for the control method.
        **kwargs : Any
            Keyword arguments for the control method.

        Returns
        -------
        Any
            The result of the control method call.
        """
        with self._rtde_control_lock:
            return getattr(self.rtde_c, method)(*args, **kwargs)

    def _require_control_success(self, method: str, *args: Any) -> None:
        """
        Ensure that a control method call succeeds.

        Parameters
        ----------
        method : str
            Name of the control method to call.
        *args : Any
            Positional arguments for the control method.

        Raises
        ------
        RuntimeError
            If the control method call fails.
        """
        if not self._control_call(method, *args):
            raise RuntimeError(f"RTDE {method} failed")

    def _servo(self, method: str, target: ArrayLike, wait: float) -> bool:
        """Run one RTDE period; time, lookahead and gain tune servo response.

        Velocity and acceleration are retained for API compatibility but are
        currently unused by RTDE servoJ/servoL. A period is always completed;
        wait can request an additional delay beyond that period.

        Parameters
        ----------
        method : str
            Name of the RTDE servo method to call (e.g., "servoJ" or "servoL").
        target : ArrayLike
            Target joint positions or Cartesian pose.
        wait : float
            Additional delay beyond the RTDE period.

        Returns
        -------
        bool
            `True` if the servo command was successful, `False` otherwise.
        """
        with self._rtde_control_lock:
            # start = self.rtde_c.initPeriod()
            result = getattr(self.rtde_c, method)(target, self.velocity, self.acceleration, self.tsamp, self.lookahead_time, self.gain)
            # self.rtde_c.waitPeriod(start)
        if wait > self.tsamp:
            sleep(wait - self.tsamp)
        return result

    def reset_threads(self) -> None:
        """
        Reset internal threads if no internal motion is active.

        This method ensures that the internal motion semaphore is not replaced
        while an internal worker still owns it.
        """
        # Stop must not replace a semaphore still owned by an internal worker.
        if not getattr(self, "_internal_motion_active", False):
            robot.reset_threads(self)

    def StopMotion(self) -> None:
        """
        Stop any ongoing motion through the internal stop mechanism.
        """
        self.InternalStopMotion()

    def Stop(self) -> None:
        """Finalize motion and refresh joint references deferred by servoL.

        Cartesian motion helpers (including CMoveFor and path moves) finish
        through Stop. Resolve IK here, before releasing the motion semaphore,
        rather than adding a controller round trip to every servo cycle.

        Raises
        ------
        RuntimeError
            If refreshing the commanded joint position fails after Cartesian motion.
        """
        try:
            if getattr(self, "_command_q_pending", False):
                q, status = self.IKinRTDE(self._command.x, self._actual.q, task_space="Robot")
                q = np.asarray(q)
                if status != 0 or q.shape != (self.nj,) or not np.all(np.isfinite(q)):
                    raise RuntimeError("Unable to refresh commanded joint position after Cartesian motion")
                self._command.q = q.copy()
                self._command.qdot = np.zeros(self.nj)
                self._command_q_pending = False
        finally:
            robot.Stop(self)

    def _internal_move(
        self,
        kind: str,
        target: ArrayLike,
        *,
        t: Optional[float],
        vel: Optional[float],
        acc: Optional[float],
        wait: Optional[float],
        vel_fac: Optional[float],
        task_space: Optional[str] = None,
        state: str = "Commanded",
    ) -> int:
        """
        Own the RBS motion semaphore while monitoring an async RTDE move.

        Parameters
        ----------
        kind : str
            The type of motion, e.g., "JMove" for joint move or "CMove" for Cartesian move.
        target : ArrayLike
            The target position for the motion.
        t : Optional[float]
            The desired time for the motion.
        vel : Optional[float]
            The desired velocity for the motion.
        acc : Optional[float]
            The desired acceleration for the motion.
        wait : Optional[float]
            The time to wait for the motion to complete.
        vel_fac : Optional[float]
            The velocity factor for the motion.
        task_space : Optional[str], default=None
            The task space for the motion, e.g., "Robot", "Tool", "World", or "Object".
        state : str, default="Commanded"
            The state of the robot to consider for the motion.

        Raises
        ------
        RuntimeError
            If acquiring the motion semaphore or starting the motion fails.
        """
        if t is not None and (not isscalar(t) or not np.isfinite(t) or t <= self.tsamp):
            raise ValueError("Time must be a finite scalar greater than the sampling time")
        semaphore = self._semaphore
        if not semaphore.acquire(blocking=False):
            return MotionResultCodes.ACTIVE_THREADS.value
        self._internal_motion_active = True
        launched = False
        try:
            if not self.Start():
                return MotionResultCodes.NOT_READY.value
            joint_control = self._control_strategy.startswith("Joint")
            if kind == "JMove":
                q = self.jointvar(target)
                x = self.Kinmodel(q, internal_kinematics=False)[0]
                method = "moveJ" if joint_control else "moveL_FK"
                command = q
                mode = CommandModeCodes.INTERNAL_JOINT if joint_control else CommandModeCodes.INTERNAL_JOINT_CARTESIAN
            else:
                x = x2x(target)
                task_space = task_space or self._default.TaskSpace
                if check_option(task_space, "Tool"):
                    x = t2x(self.GetPose(out="T", task_space="Robot", state=state) @ x2t(x))
                elif check_option(task_space, "World"):
                    x = self.WorldToBase(x)
                elif check_option(task_space, "Object"):
                    x = self.WorldToBase(self.ObjectToWorld(x))
                elif not check_option(task_space, "Robot"):
                    raise ValueError(f"Task space '{task_space}' not supported")
                q, status = self.IKinRTDE(x, self._actual.q, task_space="Robot")
                if status:
                    return MotionResultCodes.NOT_FEASIBLE.value
                method = "moveJ_IK" if joint_control else "moveL"
                command = x2pa(x)
                mode = CommandModeCodes.INTERNAL_CARTESIAN_JOINT if joint_control else CommandModeCodes.INTERNAL_CARTESIAN
            if vel is None:
                if t is not None:
                    distance = np.max(np.abs(q - self._actual.q)) if joint_control else np.linalg.norm(x[:3] - self._actual.x[:3])
                    vel = distance / t
                if vel is None or vel == 0:
                    vel = self._default.JointVelocity if joint_control else self._default.TaskVelocity
            if vel_fac is not None:
                vel = np.asarray(vel) * vel_fac
            vel = float(np.min(vel))
            acc = float(np.min(acc if acc is not None else (self._default.JointAcceleration if joint_control else self._default.TaskAcceleration)))
            if not np.isfinite(vel) or not np.isfinite(acc) or vel <= 0 or acc <= 0:
                raise ValueError("Velocity and acceleration must be finite and positive")
            self._require_control_success("servoStop")
            self._command.mode = mode.value
            # A transport exception can occur after the controller accepted the
            # command, so cleanup must attempt a stop in that case too.
            launched = True
            launched = bool(self._control_call(method, command, vel, acc, True))
            if not launched:
                return MotionResultCodes.RTDE_ERROR.value
            self._command.q, self._command.x = q, x
            self._command.qdot, self._command.v = np.zeros(self.nj), np.zeros(6)
            self._command_q_pending = False
            while True:
                if self._abort_motion:
                    return MotionResultCodes.MOTION_ABORTED.value
                if not self.isReady():
                    return MotionResultCodes.NOT_READY.value
                if self._do_motion_check and self._motion_check_callback is not None:
                    status = self._motion_check_callback(self)
                    if status > 0:
                        return status
                if not self.isAsynchronousMotionRunning():
                    break
                self.Update()
                sleep(self.tsamp)
            launched = False
            end = self.simtime() + (self._default.Wait if wait is None else wait)
            while self.simtime() < end:
                if self._abort_motion:
                    return MotionResultCodes.MOTION_ABORTED.value
                self.Update()
                sleep(self.tsamp)
            return MotionResultCodes.MOTION_SUCCESS.value
        finally:
            try:
                if launched:
                    self.InternalStopMotion()
            finally:
                try:
                    self.Stop()
                finally:
                    self._internal_motion_active = False
                    semaphore.release()

    def InternalStopMotion(self) -> None:
        """
        Internal method to stop the robot motion immediately.

        This method sends a stop command to the robot controller to halt all
        ongoing movements. It is intended for use within motion monitoring loops
        when an abort condition is detected.

        Returns
        -------
        None

        Notes
        -----
        - Use with caution; ensure the robot is in a safe state before stopping.
        - This does not perform any additional safety checks or state updates.
        """
        if self._control_strategy.startswith("Cartesian"):
            self._control_call("stopL", self._default.TaskDeceleration)
        else:
            self._control_call("stopJ", self._default.JointDeceleration)
        if getattr(self, "_internal_motion_active", False):
            self._abort_motion = True
        else:
            self.Stop()

    def GoTo_q(self, q: JointConfigurationType, qdot: Optional[JointVelocityType] = None, trq: Optional[JointTorqueType] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """Update joint positions and wait.

        Parameters
        ----------
        q : JointConfigurationType
            desired joint positions (nj)
        qdot : JointVelocityType, optional
            desired joint velocities (nj)
        trq : JointTorqueType, optional
            additional joint torques (nj), optional
        wait : float, optional
            Maximal wait time since last update. Defaults to 0.

        Returns
        -------
        int
            Status of the move (0 for success, non-zero for error).
        """
        q = self.jointvar(q)
        qdot = np.zeros(self.nj) if qdot is None else vector(qdot, dim=self.nj)
        trq = np.zeros(self.nj) if trq is None else vector(trq, dim=self.nj)
        wait = self.tsamp if wait is None else wait

        self._synchro_control(wait)
        _res = self._servo("servoJ", q, wait)
        if not _res:
            return MotionResultCodes.RTDE_ERROR.value
        self._command.q = q
        self._command.qdot = qdot
        self._command_q_pending = False
        self._command.trq = trq
        x, J = self.Kinmodel(q, internal_kinematics=False)
        self._command.x = x
        self._command.v = J @ qdot
        self.Update()
        if _res:
            return MotionResultCodes.MOTION_SUCCESS.value
        else:
            return MotionResultCodes.RTDE_ERROR.value

    def JMove(
        self,
        q: JointConfigurationType,
        t: Optional[float] = None,
        vel: Optional[float] = None,
        acc: Optional[float] = None,
        vel_fac: Optional[JointConfigurationType] = None,
        wait: Optional[float] = None,
        traj: Optional[str] = None,
        added_trq: Optional[JointTorqueType] = None,
        min_joint_dist: Optional[float] = None,
        asynchronous: Optional[bool] = None,
        use_internal: Optional[bool] = None,
        **kwargs: Any,
    ) -> Union[Thread, int]:
        """
        Moves the robot to a specified joint position with specified velocity and trajectory.

        Parameters
        ----------
        q : JointConfigurationType
            Desired joint positions (nj,).
        t : float, optional
            Time for the movement. When ``use_internal=True``, it must be greater
            than ``self.tsamp``, by default None.
        vel : float, optional
            Desired velocity for the movement, by default None.
        acc = : float, optional
            Acceleration for the movement, by default None (uses default acceleration).
        vel_fac : JointConfigurationType, optional
            Velocity scaling factor for each joint, by default None.
        wait : float, optional
            Time to wait after movement is completed, by default None.
        traj : str, optional
            Trajectory type, by default None.
        added_trq : JointTorqueType, optional
            Additional joint torques, by default None.
        min_joint_dist : float, optional
            Minimum distance to target joint positions for movement execution, by default None.
        asynchronous : bool, optional
            If True, executes the movement asynchronously, by default False.
        use_internal : bool, optional
            If True, uses internal methods for movement execution, by default False.
        **kwargs : dict
            Additional keyword arguments passed to internal methods.

        Returns
        -------
        Union[Thread, int]
            The thread executing the asynchronous movement, or the status code if `asynchronous` is False.

        Raises
        ------
        ValueError
            If internal control is requested and ``t`` is not a scalar greater
            than ``self.tsamp``.

        Notes
        -----
        - If `asynchronous` is set to True, the movement will be executed in a separate thread.
        - The control strategy should be set to "Joint" for this function to work.
        """
        if use_internal is None:
            use_internal = self._default.UseInternal
        if not use_internal:
            return robot.JMove(self, q, t=t, vel=vel, vel_fac=vel_fac, wait=wait, traj=traj, added_trq=added_trq, min_joint_dist=min_joint_dist, asynchronous=asynchronous, **kwargs)
        options = dict(t=t, vel=vel, acc=acc, wait=wait, vel_fac=vel_fac)
        if asynchronous:
            thread = Thread(target=self._internal_move, args=("JMove", q), kwargs=options, daemon=True)
            thread.start()
            return thread
        return self._internal_move("JMove", q, **options)

    def GoTo_T(self, x: Union[Pose3DType, HomogeneousMatrixType], v: Optional[Velocity3DType] = None, FT: Optional[WrenchType] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """
        Move the robot to the target pose and velocity in Cartesian space.

        Parameters
        ----------
        x : Union[Pose3DType, HomogeneousMatrixType]
            Target end-effector pose in Cartesian space. Can be in different forms (e.g., Pose, Transformation matrix).
        v : Velocity3DType, optional
            Target end-effector velocity in Cartesian space. Default is a zero velocity vector (6,).
            Stored in the command state; servoL uses the pose target.
        FT : WrenchType, optional
            Target force/torque in Cartesian space. Default is a zero wrench vector (6,).
            Stored in the command state; not applied by servoL.
        wait : float, optional
            The time to wait after the movement, by default the sample time (`self.tsamp`).
        **kwargs : dict
            Additional keyword arguments passed to other methods, including `task_space`.

        Returns
        -------
        int
            The status of the move (0 for success, non-zero for error).

        Raises
        ------
        ValueError
            If the provided task space is not supported.

        Notes
        -----
        The method first converts the input `x`, `v`, and `FT` based on the specified task space.
        The robot will be moved using Cartesian control.
        """
        x = x2x(x)
        v = np.zeros(6) if v is None else vector(v, dim=6)
        FT = np.zeros(6) if FT is None else vector(FT, dim=6)
        task_space = kwargs.get("task_space") or self._default.TaskSpace
        if check_option(task_space, "Object"):
            x = self.ObjectToWorld(x)
            v = self.ObjectToWorld(v, typ="Twist")
            FT = self.ObjectToWorld(FT, typ="Wrench")
            task_space = "World"
        if check_option(task_space, "World"):
            x = self.WorldToBase(x)
            v = self.WorldToBase(v, typ="Twist")
            FT = self.WorldToBase(FT, typ="Wrench")
        elif not check_option(task_space, "Robot"):
            raise ValueError(f"Task space '{task_space}' not supported")
        self._command.rx, self._command.rv = x, v
        if self._control_strategy == "JointPositionForced":
            controller = self.GoTo_TC_bounded if "max_path_deviations" in kwargs else self.GoTo_TC
            self._last_status = controller(x, v=v, FT=FT, **kwargs)
        else:
            self._last_status = self.GoTo_X(x, v, FT, wait=wait, **kwargs)
        return self._last_status

    def GoTo_X(self, x: Union[Pose3DType, HomogeneousMatrixType], v: Optional[Velocity3DType] = None, FT: Optional[WrenchType] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """Update task pose and wait

        Parameters
        ----------
        x : Union[Pose3DType, HomogeneousMatrixType]
            Target end-effector pose in Cartesian space. Can be in different forms (e.g., Pose, Transformation matrix).
        v : Velocity3DType, optional
            Target end-effector velocity in Cartesian space. Default is a zero velocity vector (6,).
        FT : WrenchType, optional
            Target force/torque in Cartesian space. Default is a zero wrench vector (6,).
        wait : float, optional
            The time to wait after the movement, by default the sample time (`self.tsamp`).

        The robot will be moved using Cartesian control.

        Returns
        -------
        int
            Status of the move (0 for success, non-zero for error).
        """
        x = x2x(x)
        _x = map_pose(x=x, out="pa")
        v = np.zeros(6) if v is None else vector(v, dim=6)
        FT = np.zeros(6) if FT is None else vector(FT, dim=6)
        wait = self.tsamp if wait is None else wait

        self._synchro_control(wait)
        _res = self._servo("servoL", _x, wait)
        if not _res:
            return MotionResultCodes.RTDE_ERROR.value
        self._command.x = x.copy()
        self._command.v = v.copy()
        # Resolve the final joint reference once, when the motion finishes.
        self._command_q_pending = True
        self._command.FT = FT.copy()

        self.Update()
        if _res:
            return MotionResultCodes.MOTION_SUCCESS.value
        else:
            return MotionResultCodes.RTDE_ERROR.value

    def CMove(
        self,
        x: Union[Pose3DType, HomogeneousMatrixType, RotationMatrixType],
        t: Optional[float] = None,
        vel: Optional[float] = None,
        acc: Optional[float] = None,
        vel_fac: Optional[float] = None,
        traj: Optional[str] = None,
        short: Optional[bool] = None,
        wait: Optional[float] = None,
        task_space: Optional[str] = None,
        added_FT: Optional[WrenchType] = None,
        state: str = "Commanded",
        min_pos_dist: Optional[float] = None,
        min_ori_dist: Optional[float] = None,
        asynchronous: Optional[bool] = None,
        use_internal: Optional[bool] = None,
        **kwargs: Any,
    ) -> Union[Thread, int]:
        """
        Executes a Cartesian move with specified target position, velocity, and trajectory.

        The robot moves its end-effector to a target position with optional velocity, trajectory type,
        and additional force/torque settings.

        Parameters
        ----------
        x : Union[Pose3DType, HomogeneousMatrixType, RotationMatrixType]
            The target Cartesian position (7,) or (4,4) or (3,3), where 7 represents position and orientation,
            and (4,4) is a homogeneous transformation matrix.
        t : float, optional
            Duration of the movement. When ``use_internal=True``, it must be
            greater than ``self.tsamp``, by default None.
        vel : float, optional
            The velocity at which the end-effector moves, by default None.
        acc = : float, optional
            Acceleration for the movement, by default None (uses default acceleration).
        vel_fac : float, optional
            A factor to scale the velocity, by default None.
        traj : str, optional
            The trajectory type, by default None.
        short : bool, optional
            Whether to shorten the path, by default None.
        wait : float, optional
            The wait time after the movement, by default None.
        task_space : str, optional
            The task space reference frame, by default None.
        added_FT : WrenchType, optional
            Additional force/torque to be applied, by default None.
        state : str, optional
            The state of the robot (e.g., "Commanded" or "Actual"), by default "Commanded".
        min_pos_dist : float, optional
            The minimum position distance for stopping, by default None.
        min_ori_dist : float, optional
            The minimum orientation distance for stopping, by default None.
        asynchronous : bool, optional
            Whether the motion should be performed asynchronously, by default False.
        use_internal : bool, optional
            If True, uses internal methods for movement execution, by default False.
        **kwargs : dict
            Additional keyword arguments passed to internal methods.

        Returns
        -------
        Union[Thread, int]
            The thread executing the asynchronous movement, or the status code if synchronous.

        Raises
        ------
        ValueError
            If an unsupported task space or parameter shape is provided, or if
            internal control is requested and ``t`` is not a scalar greater than
            ``self.tsamp``.
        """
        if use_internal is None:
            use_internal = self._default.UseInternal
        if not use_internal:
            return robot.CMove(self, x, t=t, vel=vel, vel_fac=vel_fac, traj=traj, short=short, wait=wait, task_space=task_space, added_FT=added_FT, state=state, min_pos_dist=min_pos_dist, min_ori_dist=min_ori_dist, asynchronous=asynchronous, **kwargs)
        options = dict(t=t, vel=vel, acc=acc, wait=wait, vel_fac=vel_fac, task_space=task_space, state=state)
        if asynchronous:
            thread = Thread(target=self._internal_move, args=("CMove", x), kwargs=options, daemon=True)
            thread.start()
            return thread
        return self._internal_move("CMove", x, **options)

    def ForceMode(
        self,
        task_frame: Union[Pose3DType, HomogeneousMatrixType, RotationMatrixType, Vector3DType, QuaternionType, ArrayLike],
        selection: Iterable[int],
        FT: WrenchType,
        type: int = 2,
        limits: ArrayLike = (1, 1, 1, 1, 1, 1),
        task_space: Optional[str] = None,
    ) -> None:
        """
        Activate Cartesian force control mode.

        Parameters
        ----------
        task_frame : Union[Pose3DType, HomogeneousMatrixType, RotationMatrixType, Vector3DType, QuaternionType, ArrayLike]
            or as a homogeneous transformation matrix.
        selection : Iterable[int]
            ``1`` enables control along the corresponding axis.
        FT : WrenchType
            Desired force and torque values in the task frame.
        type : int, optional
            An integer [1;3] specifying how the robot interprets the force frame.
            1: The force frame is transformed in a way such that its y-axis is
                aligned with a vector pointing from the robot tcp towards the
                origin of the force frame.
            2: The force frame is not transformed.
            3: The force frame is transformed in a way such that its x-axis
               is the projection of the robot tcp velocity vector onto the
               x-y plane of the force frame.
        limits : ArrayLike, optional
            along/about the axis. Default is ``[1, 1, 1, 1, 1, 1]``.
        task_space : str, optional
            Specifies the space of `task_frame`. Supported values: ``"World"``,
            ``"Robot"``, ``"Object"``, ``"Tool"``. If ``None``, the robot's
            default task space is used.

        Raises
        ------
        ValueError
            If input has invalid dimension, type, or unsupported options.

        Notes
        -----
        Force control is executed in compliance mode, allowing interaction with
        the environment. Use ``ForceModeStop()`` to exit force mode safely.

        """
        if not isvector(selection, dim=6):
            raise ValueError("Selection must be 6d vector")
        if not all((a == 1 or a == 0) for a in selection):
            raise ValueError("Selection vector elements must be 0 or 1")

        if not isvector(FT, dim=6):
            raise ValueError("Force/torque must be 6d vector")

        if task_space is None:
            task_space = self._default.TaskSpace
        _x = x2x(task_frame)
        if check_option(task_space, "World"):
            _x = self.WorldToBase(_x)
        elif check_option(task_space, "Object"):
            _x = self.ObjectToWorld(_x)
            _x = self.WorldToBase(_x)
        elif check_option(task_space, "Tool"):
            _x = t2x(self.T * x2t(_x))
        elif check_option(task_space, "Robot"):
            pass
        else:
            raise ValueError(f"Task space '{task_space}' not supported in GetPose")
        _frame = map_pose(x=_x, out="pa")

        if not (isscalar(type) and type in [1, 2, 3]):
            raise ValueError("Type parameter mut be integer [1;3]")

        if not isvector(limits, dim=6):
            raise ValueError("Limits must be 6d vector")

        self.DebugMessage(f"Force mode activated in direction {selection}")
        self._require_control_success("forceMode", _frame, selection, FT, type, limits)

    def ForceModeDamping(self, damping: float = 0.005) -> None:
        """
        Set damping for force mode.

        Parameters
        ----------
        damping : float, optional
            responsiveness but may reduce stability. Default is ``0.005``.

        Raises
        ------
        ValueError
            If damping is outside allowed range [0, 1].
        """
        if damping < 0 or damping > 1:
            raise ValueError("Damping must be between 0 and 1")
        self._control_call("forceModeSetDamping", damping)

    def ForceModeScaling(self, scaling: float = 1.0) -> None:
        """
        Set gain scaling for force mode.

        Parameters
        ----------
        scaling : float, optional
            aggressive force application. Default is ``1.0``.

        Raises
        ------
        ValueError
            If scaling is outside allowed range [0, 2].
        """
        if scaling < 0 or scaling > 2:
            raise ValueError("Force gain scaling must be between 0 and 2")
        self._control_call("forceModeSetGainScaling", scaling)

    def ForceModeStop(self) -> None:
        """
        Exit Cartesian force control mode.

        Stops force mode execution and
        resets current motion target.

        Notes
        -----
        - Recommended to call after force interaction is complete.
        - Robot may return to non-compliant mode, ensure stability post-contact.
        """
        self.DebugMessage("Force mode deactivated")
        self._control_call("forceModeStop")
        self.ResetCurrentTarget()

    def GetContacts(self, direction: Iterable[float] = (0, 0, 0, 0, 0, 0)) -> Optional[JointConfigurationType]:
        """
        Detect contact between the robot tool and an external object.

        Parameters
        ----------
        direction : Iterable[float], optional
            of contact detection in the robot base coordinate system.
            - If the first three elements are all zeros (default), contact is detected
            from all directions.
            - Elements 4–6 are reserved but must still be provided for compatibility.

            Defaults to ``(0, 0, 0, 0, 0, 0)``.

        Returns
        -------
        JointConfigurationType or None
            One joint configuration immediately before contact was detected.
            - Returns a position history if contact occurred (i.e., result > 0).
            - Returns ``None`` if **no contact** is detected.

        Notes
        -----
        - Based on RTDE `toolContact()` detection. A positive return value indicates
        the number of cycles back to where the contact started.
        - The returned joint positions represent the robot pose immediately before impact.
        - Only works in real robot mode with enabled force sensing.
        - May require tuned safety settings to trigger detection.
        """
        _res = self._control_call("toolContact", direction)
        if _res > 0:
            return self._control_call("getActualJointPositionsHistory", _res)
        else:
            return None

    def MoveUntilContact(self, speed: Iterable[float], direction: Iterable[float] = (0, 0, 0, 0, 0, 0), acceleration: float = 0.5) -> bool:
        """
        Move the robot until physical contact is detected.

        The robot moves using Cartesian speed control until a collision is detected
        along a specified direction. After contact, it automatically retracts to
        the initial point of impact.

        Parameters
        ----------
        speed : Iterable[float]
            Desired tool (TCP) spatial velocity `[vx, vy, vz, wx, wy, wz]` in meters per
            second and radians per second. Must be a 6D vector.

        direction : Iterable[float], optional
            Contact detection direction. The first three elements define a 3D vector in
            the robot base frame for detecting contact forces.
            - If all three are **zero** (default), contact is detected from **all directions**.
            - You may also pass `get_target_tcp_speed()` to detect contact in the current
            movement direction.

        acceleration : float, optional
            TCP Cartesian acceleration in m/s². Default is ``0.5``.

        Returns
        -------
        bool
            ``True`` if contact was detected and motion stopped successfully.
            ``False`` only if an internal RTDE failure occurs.

        Raises
        ------
        ValueError
            If `speed` is not a valid 6D vector.

        Notes
        -----
        - The robot automatically retracts slightly upon detection.
        - This method blocks until contact is detected.
        - For asynchronous monitoring, use `startContactDetection()` instead.
        - Contact detection sensitivity depends on robot configuration and safety settings.
        """
        speed = vector(speed, dim=6)
        direction = vector(direction, dim=6)
        return self._control_call("moveUntilContact", speed, direction, acceleration)

    def FreeDrive(self, free_axes: Iterable[int] = (1, 1, 1, 1, 1, 1), feature: Iterable[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)) -> bool:
        """
        Enable robot freedrive mode (hand-guiding).

        In freedrive mode, the robot can be physically guided by hand, similar to
        pressing the robot’s *Freedrive* button on the teach pendant. This can be
        useful for manual positioning, demonstration-based programming, or
        fine-tuning poses.

        Parameters
        ----------
        free_axes : Iterable[int], optional
            A 6-element list specifying which axes are free to move:
            - ``1`` → Axis enabled for hand-guiding
            - ``0`` → Axis locked
            The default ``(1, 1, 1, 1, 1, 1)`` enables full 6-DoF movement.

        feature : Iterable[float], optional
            frame for freedrive constraints. Normally `[0, 0, 0, 0, 0, 0]`.
            Only relevant when using constrained freedrive behavior.

        Returns
        -------
        bool
            ``True`` if freedrive mode was successfully activated,
            ``False`` if activation failed.

        Notes
        -----
        - While in freedrive mode, the robot **cannot execute motion commands**
        (e.g., ``moveJ`` or ``moveL``).
        - To exit freedrive mode, call :meth:`EndFreeDrive()`.
        - Axis constraints allow partial hand-guiding (e.g., only in X/Y plane).
        """
        return self._control_call("freedriveMode", free_axes, feature)

    def EndFreeDrive(self) -> bool:
        """
        Exit robot freedrive (hand-guiding) mode.

        Restores normal position control mode after freedrive mode was active.
        Once called, the robot will resume standard motion behavior and will
        no longer be compliant to manual manipulation.

        Returns
        -------
        bool
            ``True`` if the robot successfully exited freedrive mode,
            ``False`` if the transition failed.

        Notes
        -----
        - This method should be called after :meth:`FreeDrive()` has been used.
        - Motion commands (e.g., ``moveJ`` or ``moveL``) are only permitted once
        freedrive mode has been disabled.
        - Ensure the robot is in a stable pose before exiting freedrive.
        """
        return self._control_call("endFreedriveMode")

    def SetTCP(self, tcp: Optional[TCPType] = None, frame: str = "Gripper") -> None:
        """
        Set the TCP for the robot, i.e. the transformation from the output
        flange coordinate system to the TCP as a pose.

        Parameters
        ----------
        tcp : TCPType, optional
            The transformation matrix or pose of the TCP. If omitted, the active
            TCP is reset to the gripper TCP.
        frame : str, optional
            Frame in which ``tcp`` is expressed: ``"Gripper"`` or ``"Flange"``.

        Returns
        -------
        None
        """
        robot.SetTCP(self, tcp, frame=frame)
        _tcp = map_pose(x2x(self.TCP), out="pa")
        self._require_control_success("setTcp", _tcp)

    def GetTCP(self, out: str = "T", source: Optional[str] = None) -> Union[Pose3DType, HomogeneousMatrixType, Vector3DType, QuaternionType, RotationMatrixType]:
        """
        Get the Tool Center Point (TCP) of the robot.

        The TCP can be read either from the local RobotBlockSet model or directly
        from the robot controller. Reading from the controller does not modify the
        locally stored TCP.

        Parameters
        ----------
        out : str, optional
            Output representation of the TCP, by default ``"T"``.
        source : str, optional
            TCP source. If set to ``"Robot"``, the controller TCP offset returned
            by ``self._control_call("getTCPOffset")`` is used. For ``None`` or any other
            value, the locally stored ``self.TCP`` is used. By default None.

        Returns
        -------
        Union[Pose3DType, HomogeneousMatrixType, Vector3DType, QuaternionType, RotationMatrixType]
            Selected TCP in the requested output representation.
        """
        if source is not None and check_option(source, "Robot"):
            tcp = map_pose(pa=self._control_call("getTCPOffset"), out="T")
        else:
            tcp = self.TCP
        return map_pose(T=tcp, out=out)

    def ZeroFTSensor(self) -> None:
        """
        Zeroes the TCP force/torque measurement from the builtin force/torque
        sensor by subtracting the current measurement from the subsequent.
        """
        self._require_control_success("zeroFtSensor")

    def SetLoad(self, load: Optional[load_params] = None, mass: Optional[float] = None, COM: Optional[Vector3DType] = None, inertia: Optional[np.ndarray] = None) -> None:
        """
        Set the load properties of the robot.

        Parameters
        ----------
        load : load_params, optional
            The load object to be assigned, by default None.
        mass : float, optional
            The mass of the load, by default None.
        COM : Vector3DType, optional
            The center of mass of the load, by default None.
        """
        robot.SetLoad(self, load=load, mass=mass, COM=COM, inertia=inertia)
        self._require_control_success("setPayload", self.Load.mass, self.Load.COM)

    def IKinRTDE(
        self,
        x: Union[Pose3DType, HomogeneousMatrixType, RotationMatrixType, Vector3DType, QuaternionType, ArrayLike],
        q0: Optional[JointConfigurationType] = None,
        task_space: Optional[str] = None,
        max_position_error: Optional[float] = None,
        max_orientation_error: Optional[float] = None,
    ) -> Tuple[JointConfigurationType, int]:
        """
        Compute inverse kinematics to obtain joint positions for a desired pose.

        This method computes the inverse kinematic solution using the RTDE interface.
        The pose is first transformed according to the specified task space, before
        passing it to the IK solver. The solution closest to the provided joint
        reference `q0` is selected.

        Parameters
        ----------
        x : Union[Pose3DType, HomogeneousMatrixType, RotationMatrixType, Vector3DType, QuaternionType, ArrayLike]
            Desired TCP pose. Can be a 4×4 transformation matrix, position/orientation
            vector (size 6 or 7), or other format supported by `x2x`.
        q0 : JointConfigurationType, optional
            Joint position reference. The current joint position is used when omitted.
        task_space : str, optional
            Coordinate system interpretation for `x`. Supported:
            ``"World"``, ``"Robot"``, ``"Object"``.
            If ``None``, uses the robot's default task space.
        max_position_error : float, optional
            Maximum permitted Cartesian position error passed to RTDE.
        max_orientation_error : float, optional
            Maximum permitted orientation error passed to RTDE.

        Returns
        -------
        JointConfigurationType
            Computed joint values (typically of size 6).
        int
            Status code:
            - ``0`` → IK solution valid
            - ``1`` → IK solution invalid

        Raises
        ------
        ValueError
            If `task_space` is unsupported.

        Notes
        -----
        - If no TCP is provided to the RTDE interface, the active TCP is used.
        - Invalid or non-finite joint vectors return status ``1``.
        - The inherited IKin method retains the full local RBS solver API.
        - Returned joint values are not guaranteed to be collision-free or optimal.
        """
        if task_space is None:
            task_space = self._default.TaskSpace

        rx = x2x(x)
        if q0 is None:
            q0 = self._actual.q
        q0 = self.jointvar(q0)

        if check_option(task_space, "World"):
            rx = self.WorldToBase(rx)
        elif check_option(task_space, "Robot"):
            pass
        elif check_option(task_space, "Object"):
            rx = self.ObjectToWorld(rx)
            rx = self.WorldToBase(rx)
        else:
            raise ValueError(f"Task space '{task_space}' not supported")

        ik_args = [x2pa(rx), q0]
        if max_position_error is not None or max_orientation_error is not None:
            ik_args.extend(
                (
                    1e-10 if max_position_error is None else max_position_error,
                    1e-10 if max_orientation_error is None else max_orientation_error,
                )
            )
        _q = rbs_type(self._control_call("getInverseKinematics", *ik_args))
        if _q.shape == (self.nj,) and np.all(np.isfinite(_q)):
            return _q, 0
        else:
            return _q, 1

    def ClosePopup(self) -> None:
        """
        Close an active informational popup on the robot controller.

        This method dismisses a non-critical popup dialog on the robot’s teach pendant,
        such as messages requiring user confirmation. It does not handle safety-related
        popups.

        Returns
        -------
        None

        Notes
        -----
        - Use this when non-safety robot messages block program execution.
        - For safety-related dialogs, use :meth:`CloseSafetyPopup()` instead.
        """
        self.dash_c.closePopup()

    def CloseSafetyPopup(self) -> None:
        """
        Close a safety-related popup on the robot controller.

        This method clears critical safety popups—such as protective stops or safety
        alerts—that may require operator acknowledgment before motion resumes.

        Returns
        -------
        None

        Notes
        -----
        - Only call this if you have verified that the robot is in a safe state.
        - May require additional recovery actions depending on the safety condition.
        """
        self.dash_c.closeSafetyPopup()


class ur10(robot_ur_rtde, ur10_spec):
    """RTDE-backed wrapper for the Universal Robots UR10 manipulator."""

    def __init__(self, robot_name: str = "ur10", host: str = "192.168.56.101", **kwargs: Any) -> None:
        """
        Create a UR10 robot.

        Parameters
        ----------
        robot_name : str, optional
            The name of the robot, by default "ur10".
        host : str, optional
            The IP address of the robot controller, by default "192.168.56.101".
        **kwargs : Any
            Additional keyword arguments passed to the base class initializer.

        Returns
        -------
        None
        """
        ur10_spec.__init__(self)
        robot_ur_rtde.__init__(self, robot_name, host=host, **kwargs)

    def Kinmodel(self, q: Optional[JointConfigurationType] = None, tcp: Optional[TCPType] = None, out: str = "x", internal_kinematics: Optional[bool] = None) -> Union[Tuple[Pose3DType, JacobianType], Tuple[HomogeneousMatrixType, JacobianType], Tuple[Vector3DType, RotationMatrixType, JacobianType]]:
        """
        Compute the forward kinematics of the robot.

        Parameters
        ----------
        q : JointConfigurationType, optional
            Joint angles as input to the kinematic model.
        tcp : TCPType, optional
            Tool Center Point (TCP) pose or transformation, by default None.
        out : str, optional
            Output format for the result (pose, position, etc.), by default "x".
        internal_kinematics : bool, optional
            If `None` default is used

        Returns
        -------
        tuple
            Pose (or position/rotation) and JacobianType.
        """
        if q is None:
            q = np.copy(self._actual.q)
        if tcp is None:
            tcp = self.TCP
        if internal_kinematics is None:
            _ik = self._internal_kinematics
        else:
            _ik = internal_kinematics
        if _ik:
            if tcp.shape == (4, 4):
                _tcp = map_pose(T=tcp, out="pa")
            elif tcp.shape[0] == 3:
                _tcp = map_pose(p=tcp, out="pa")
            elif tcp.shape[0] == 7:
                _tcp = map_pose(x=tcp, out="pa")
            elif tcp.shape[0] == 6:
                _tcp = map_pose(pRPY=tcp, out="pa")
            else:
                raise ValueError("kinmodel: tcp is not SE3")
            _J = kinmodel_ur10(q, tcp=tcp, out=out)[-1]
            if out == "pR":
                _p, _R = map_pose(pa=self._control_call("getForwardKinematics", q, _tcp), out=out)
                return _p, _R, _J
            else:
                _x = map_pose(pa=self._control_call("getForwardKinematics", q, _tcp), out=out)
                return _x, _J
        else:
            return kinmodel_ur10(q, tcp=tcp, out=out)


class ur10e(robot_ur_rtde, ur10e_spec):
    """RTDE-backed wrapper for the Universal Robots UR10e manipulator."""

    def __init__(self, robot_name: str = "ur10e", host: str = "192.168.56.101", **kwargs: Any) -> None:
        """
        Create a UR10e robot.

        Parameters
        ----------
        robot_name : str, optional
            The name of the robot, by default "ur10e".
        host : str, optional
            The IP address of the robot controller, by default "192.168.56.101".
        **kwargs : Any
            Additional keyword arguments passed to the base class initializer.

        Returns
        -------
        None
        """
        ur10e_spec.__init__(self)
        robot_ur_rtde.__init__(self, robot_name, host=host, **kwargs)

    def Kinmodel(self, q: Optional[JointConfigurationType] = None, tcp: Optional[TCPType] = None, out: str = "x", internal_kinematics: Optional[bool] = None) -> Union[Tuple[Pose3DType, JacobianType], Tuple[HomogeneousMatrixType, JacobianType], Tuple[Vector3DType, RotationMatrixType, JacobianType]]:
        """
        Compute the forward kinematics of the robot.

        Parameters
        ----------
        q : JointConfigurationType, optional
            Joint angles as input to the kinematic model.
        tcp : TCPType, optional
            Tool Center Point (TCP) pose or transformation, by default None.
        out : str, optional
            Output format for the result (pose, position, etc.), by default "x".
        internal_kinematics : bool, optional
            If `None` default is used

        Returns
        -------
        tuple
            Pose (or position/rotation) and JacobianType.
        """
        if q is None:
            q = np.copy(self._actual.q)
        if tcp is None:
            tcp = self.TCP
        if internal_kinematics is None:
            _ik = self._internal_kinematics
        else:
            _ik = internal_kinematics
        if _ik:
            if tcp.shape == (4, 4):
                _tcp = map_pose(T=tcp, out="pa")
            elif tcp.shape[0] == 3:
                _tcp = map_pose(p=tcp, out="pa")
            elif tcp.shape[0] == 7:
                _tcp = map_pose(x=tcp, out="pa")
            elif tcp.shape[0] == 6:
                _tcp = map_pose(pRPY=tcp, out="pa")
            else:
                raise ValueError("kinmodel: tcp is not SE3")
            _J = kinmodel_ur10e(q, tcp=tcp, out=out)[-1]
            if out == "pR":
                _p, _R = map_pose(pa=self._control_call("getForwardKinematics", q, _tcp), out=out)
                return _p, _R, _J
            else:
                _x = map_pose(pa=self._control_call("getForwardKinematics", q, _tcp), out=out)
                return _x, _J
        else:
            return kinmodel_ur10e(q, tcp=tcp, out=out)
