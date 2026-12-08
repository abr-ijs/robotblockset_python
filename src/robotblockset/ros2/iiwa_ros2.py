"""KUKA LBR iiwa ROS 2 interfaces using LBR-Stack and FRI mode feedback.

``iiwa_ros2`` supplies seven-joint controller mappings and checks strategy
compatibility against live FRI control and client command modes. ``iiwa14`` adds
the iiwa 14 kinematic and dynamic specification. State handling, controller
switching, and executor cleanup are inherited from robot_ros2.

Strategies cover joint trajectories, direct joint positions, joint torque,
joint-position-plus-wrench commands, and Cartesian twist. FRI checking subscribes
to both ``state`` and ``lbr_state`` in the robot namespace. The mode tables use
KUKA FRI 1.x enum values. Initialize rclpy before constructing a robot and call
``Shutdown`` when finished. ROS 2, LBR-Stack, and lbr_fri_idl are required.

Copyright (c) 2026- Jozef Stefan Institute

Authors: Leon Zlajpah."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, TypedDict
from time import monotonic, sleep

from rclpy.qos import qos_profile_sensor_data

from robotblockset.ros2.robots_ros2 import robot_ros2
from robotblockset.ros2.controllers_ros2 import JointTrajectoryControllerInterface, LBRCommandControllerInterface, LBRWrenchControllerInterface, LBRTwistControllerInterface
from robotblockset.robot_spec import iiwa14_spec

if TYPE_CHECKING:
    try:
        from lbr_fri_idl.msg import LBRState
    except Exception as e:
        raise ModuleNotFoundError(f"{e}\nPython bindings for the KUKA LBR iiwa not installed. \nYou have to install lbr-stack (see: https://github.com/lbr-stack/lbr_fri_ros2_stack)") from None


class FRIModeStatus(TypedDict):
    """Observed FRI enum values, readable names, message age, and source topic."""

    control_mode: int
    control_mode_name: str
    client_command_mode: int
    client_command_mode_name: str
    session_state: int
    age_sec: float
    topic: str


# KUKA FRI 1.x enums: EControlMode and EClientCommandMode.
# Each entry holds (allowed control modes, required client command mode).
FRI_CONTROL_MODE: dict[int, str] = {0: "POSITION_CONTROL", 1: "CARTESIAN_IMPEDANCE_CONTROL", 2: "JOINT_IMPEDANCE_CONTROL", 3: "NO_CONTROL"}
FRI_CLIENT_COMMAND_MODE: dict[int, str] = {0: "NO_COMMAND_MODE", 1: "POSITION", 2: "WRENCH", 3: "TORQUE"}
FRI_STRATEGY_MODES: dict[str, tuple[frozenset[int], int]] = {
    "JointPositionTrajectory": (frozenset((0,)), 1),
    "JointPosition": (frozenset((0,)), 1),
    "LBRJointPosition": (frozenset((0, 1, 2)), 1),
    "JointTorque": (frozenset((2,)), 3),
    "JointWrench": (frozenset((1,)), 2),
    "CartesianTwist": (frozenset((0,)), 1),
}


class iiwa_ros2(robot_ros2):
    """ROS 2 / LBR-Stack wrapper for a seven-axis KUKA LBR iiwa.

    Parameters
    ----------
    name : str, optional
        ROS 2 node name. This is NOT the LBR-Stack hardware robot name.
    namespace : str, optional
        LBR-Stack namespace (default ``"lbr"``).
    control_strategy : str | None, optional
        Initial strategy, or None to leave it unset. See :meth:`AvailableStrategies`.
    check_fri_mode : bool, optional
        Validate the selected strategy against the latest live FRI state (default True).
        Use False only in mock tests with no real FRI mode feedback.
    fri_state_timeout : float, optional
        Maximum permitted age of an FRI state message in seconds.
    fri_state_wait_timeout : float, optional
        Maximum time to wait for initial FRI state when switching controllers.
    """

    def __init__(self, name: str = "iiwa", namespace: str = "lbr", control_strategy: Optional[str] = "JointPositionTrajectory", *, check_fri_mode: bool = True, fri_state_timeout: float = 1.0, fri_state_wait_timeout: float = 2.0) -> None:
        """Create controller mappings, subscribe to feedback, and initialize the robot.

        Parameters and FRI timeout behavior are described on :class:`iiwa_ros2`.
        The rclpy context must already be initialized.

        Raises
        ------
        ValueError
            If fri_state_timeout is nonpositive or fri_state_wait_timeout negative.
        RuntimeError
            If joint-state feedback is unavailable during initialization, or
            controller initialization or FRI mode validation fails.
        """
        if fri_state_timeout <= 0 or fri_state_wait_timeout < 0:
            raise ValueError("fri_state_timeout must be positive and fri_state_wait_timeout nonnegative")
        self.check_fri_mode = bool(check_fri_mode)
        self.fri_state_timeout = float(fri_state_timeout)
        self.fri_state_wait_timeout = float(fri_state_wait_timeout)
        self._fri_state_snapshot: Optional[tuple[int, int, int, float, str]] = None  # Atomic tuple: (control_mode, client_command_mode, session_state, monotonic time, topic)
        self._fri_state_subscriptions = []
        self.joint_names = [f"lbr_A{i}" for i in range(1, 8)]
        namespace = str(namespace).strip("/")
        mapping = {
            "JointPositionTrajectory": JointTrajectoryControllerInterface(namespace=namespace, ros_plugin_name="joint_trajectory_controller", topic="joint_trajectory", action="follow_joint_trajectory"),
            "JointPosition": LBRCommandControllerInterface(namespace=namespace, ros_plugin_name="forward_position_controller", command_type="forward_position"),
            "LBRJointPosition": LBRCommandControllerInterface(namespace=namespace, ros_plugin_name="lbr_joint_position_command_controller", command_type="lbr_position"),
            "JointTorque": LBRCommandControllerInterface(namespace=namespace, ros_plugin_name="lbr_torque_command_controller", command_type="lbr_torque"),
            "JointWrench": LBRWrenchControllerInterface(namespace=namespace),
            "CartesianTwist": LBRTwistControllerInterface(namespace=namespace),
        }
        robot_ros2.__init__(self, name=name, namespace=namespace, joint_states_topic="joint_states", control_strategy=control_strategy, strategy_to_controller_interface_mapping=mapping)
        if self.check_fri_mode:
            from lbr_fri_idl.msg import LBRState

            # Humble builds typically use /lbr/state; newer releases can use /lbr/lbr_state.
            # Both are subscribed to avoid depending on a specific stack revision.
            for topic in (f"{self._namespace}/state", f"{self._namespace}/lbr_state"):
                self._fri_state_subscriptions.append(self._node.create_subscription(LBRState, topic, lambda msg, source=topic: self._fri_state_callback(msg, source), qos_profile_sensor_data))
        self._start_spinning(wait_for_state=True)
        if self.joint_state is None:
            raise RuntimeError("No /lbr/joint_states feedback received")
        self._default.AllowJointMotion = True
        self.Init()
        self.DebugMessage("Initialized")

    def _fri_state_callback(self, msg: LBRState, topic: str) -> None:
        """Cache the last received FRI mode snapshot without blocking the ROS executor."""
        self._fri_state_snapshot = (int(msg.control_mode), int(msg.client_command_mode), int(msg.session_state), monotonic(), topic)

    def GetFRIModes(self) -> FRIModeStatus:
        """Return a new dictionary describing the latest received FRI state.

        Returns
        -------
        FRIModeStatus
            Raw control_mode, client_command_mode, and session_state enum values;
            readable control/command names; age_sec measured with the monotonic
            clock; and the source topic. Unknown modes use UNKNOWN(value).
            Stale snapshots are returned without validation.

        Raises
        ------
        RuntimeError
            If no FRI state has been received.
        """
        snapshot = self._fri_state_snapshot
        if snapshot is None:
            raise RuntimeError("No FRI state has been received")
        control, command, session, timestamp, topic = snapshot
        return {"control_mode": control, "control_mode_name": FRI_CONTROL_MODE.get(control, f"UNKNOWN({control})"), "client_command_mode": command, "client_command_mode_name": FRI_CLIENT_COMMAND_MODE.get(command, f"UNKNOWN({command})"), "session_state": session, "age_sec": max(0.0, monotonic() - timestamp), "topic": topic}

    def AvailableStrategies(self) -> list[str]:
        """Return strategies compatible with the current, fresh FRI modes.

        When FRI checking is disabled (e.g., for a GenericSystem mock), all
        configured strategies are returned. With checking enabled, missing or
        stale FRI feedback yields an empty list rather than suggesting an
        unverified strategy.

        Returns
        -------
        list[str]
            Available strategies in the configured controller mapping order.
        """
        strategies = list(self._strategy_to_controller_interface_mapping)
        if not self.check_fri_mode:
            return strategies
        snapshot = self._fri_state_snapshot
        if snapshot is None:
            return []
        control, command, _, timestamp, _ = snapshot
        if monotonic() - timestamp > self.fri_state_timeout:
            return []
        return [strategy for strategy in strategies if strategy in FRI_STRATEGY_MODES and control in FRI_STRATEGY_MODES[strategy][0] and command == FRI_STRATEGY_MODES[strategy][1]]

    def CheckFRIStrategy(self, strategy: str) -> None:
        """Validate FRI compatibility without switching controllers.

        Parameters
        ----------
        strategy : str
            Strategy name present in FRI_STRATEGY_MODES.

        Raises
        ------
        ValueError
            If the strategy is unknown, even when FRI checking is disabled.
        RuntimeError
            If feedback is missing after fri_state_wait_timeout seconds, older
            than fri_state_timeout seconds, or incompatible with the strategy.

        Notes
        -----
        Waiting occurs only until the first snapshot arrives. An existing stale
        or incompatible snapshot is rejected immediately. Known strategies pass
        without feedback checks when check_fri_mode is False.
        """
        if strategy not in FRI_STRATEGY_MODES:
            raise ValueError(f"Unsupported iiwa strategy: {strategy!r}")
        if not self.check_fri_mode:
            return
        deadline = monotonic() + self.fri_state_wait_timeout
        while self._fri_state_snapshot is None and monotonic() < deadline:
            sleep(0.02)
        if self._fri_state_snapshot is None:
            raise RuntimeError(f"Cannot select '{strategy}': no FRI state on {self._namespace}/state or {self._namespace}/lbr_state")
        status = self.GetFRIModes()
        if status["age_sec"] > self.fri_state_timeout:
            raise RuntimeError(f"Cannot select '{strategy}': FRI state is stale ({status['age_sec']:.3f} s, limit {self.fri_state_timeout:.3f} s)")
        allowed_control, required_command = FRI_STRATEGY_MODES[strategy]
        if status["control_mode"] not in allowed_control or status["client_command_mode"] != required_command:
            allowed_names = ", ".join(FRI_CONTROL_MODE[mode] for mode in sorted(allowed_control))
            raise RuntimeError(f"Cannot select '{strategy}': FRI control_mode={status['control_mode_name']}, client_command_mode={status['client_command_mode_name']}; required control_mode in ({allowed_names}), client_command_mode={FRI_CLIENT_COMMAND_MODE[required_command]}")

    def SetStrategy(self, new_strategy: str, **kwargs: Any) -> None:
        """Validate FRI modes, then switch the active ROS 2 controller.

        Parameters
        ----------
        new_strategy : str
            Requested strategy; see AvailableStrategies.
        **kwargs : Any
            Compatibility keywords forwarded to robot_ros2.SetStrategy.

        Raises
        ------
        ValueError
            If the strategy is unsupported.
        RuntimeError
            If FRI validation or the controller transition fails.
        """
        self.CheckFRIStrategy(new_strategy)
        super().SetStrategy(new_strategy, **kwargs)

    def Check(self, silent: bool = False) -> list[str]:
        """Report joint-state connection and active RBS interface problems.

        Parameters
        ----------
        silent : bool, optional
            Suppress error logging when True.

        Returns
        -------
        list[str]
            Diagnostic messages, or an empty list when these checks pass.
            This does not check FRI freshness or Sunrise safety status.
        """
        errors = []
        if not self.isConnected():
            errors.append("No joint state feedback")
        if self.controller is None:
            errors.append("No active RBS controller")
        if not silent and errors:
            self.ErrorMessage("; ".join(errors))
        return errors

    def shutdown(self) -> None:
        """Stop RBS ROS 2 executor and destroy its owned node."""
        self.Shutdown()


class iiwa14(iiwa_ros2, iiwa14_spec):
    """
    ROS 2 interface for the KUKA LBR iiwa 14.

    Attributes
    ----------
    All attributes from :class:`iiwa_ros2` and the selected robot specification.
    """

    def __init__(self, name: str = "iiwa14", namespace: str = "lbr", control_strategy: Optional[str] = "JointPositionTrajectory", *, check_fri_mode: bool = True, fri_state_timeout: float = 1.0, fri_state_wait_timeout: float = 2.0) -> None:
        """
        Initialize the ROS 2 KUKA LBR iiwa 14 robot wrapper.

        Parameters
        ----------
        name : str, optional
            Name of the robot node.
        namespace : str, optional
            Namespace for the robot topics, services, and actions.
        control_strategy : str | None, optional
            Initial RobotBlockSet control strategy, or None to leave it unset.
        check_fri_mode : bool, optional
            Check strategy compatibility against live FRI feedback (default True).
        fri_state_timeout : float, optional
            Maximum feedback age in seconds; must be positive (default 1.0).
        fri_state_wait_timeout : float, optional
            Initial-feedback wait in seconds; must be nonnegative (default 2.0).
        """
        iiwa14_spec.__init__(self)
        # Initialize robot base class
        iiwa_ros2.__init__(self, name=name, namespace=namespace, control_strategy=control_strategy, check_fri_mode=check_fri_mode, fri_state_timeout=fri_state_timeout, fri_state_wait_timeout=fri_state_wait_timeout)
