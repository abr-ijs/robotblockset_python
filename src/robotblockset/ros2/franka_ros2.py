"""ROS 2 Franka robot interfaces.

This module defines ROS 2-backed interfaces for Franka robots. It provides
support for joint-trajectory control, Cartesian impedance control, wrench
feedback, load configuration, and TCP updates for real or simulated systems.

Copyright (c) 2024- Jozef Stefan Institute

Authors: Mihael Simonic.
"""

from __future__ import annotations

import numpy as np
from time import sleep
from typing import Any

from robotblockset.tools import check_option, isscalar, isvector, vector, matrix
import rclpy
from robotblockset.robot_spec import fr3_spec
from robotblockset.rbs_typing import ArrayLike
from robotblockset.transformations import map_pose
from geometry_msgs.msg import WrenchStamped, TransformStamped
from tf2_ros import StaticTransformBroadcaster
from robotblockset.ros2.controllers_ros2 import CsfCartesianImpedanceControllerInterface, JointPositionControllerInterface, JointTrajectoryControllerInterface
from robotblockset.ros2.robots_ros2 import robot_ros2
from franka_msgs.srv import SetLoad, SetTCPFrame, SetFullCollisionBehavior

from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from rclpy.qos import qos_profile_sensor_data
from franka_msgs.action import ErrorRecovery as ErrorRecoveryAction
import time


class fr3(robot_ros2, fr3_spec):
    def __init__(self, name: str = "fr3", ns: str = "", control_strategy: str = "CartesianImpedance", SIM: bool = False, *, target_frame: str | None = None) -> None:
        """Initialize FR3 with Cartesian commands in robot-base coordinates.

        If target_frame is omitted, a dedicated TF frame tracks the local TCP
        relative to fr3_link8, including subsequent SetTCP updates. An explicit
        target_frame uses an externally supplied tool frame instead; its offset
        must agree with the local TCP used for RobotBlockSet kinematics.
        """
        namespace = "" if ns is None or ns == "" else "/" + str(ns).strip("/")

        # Initialize specification (kinematics, joint names, etc.)
        fr3_spec.__init__(self)
        self.joint_names = [f"{name}_joint{i+1}" for i in range(self.nj)]

        # Keep command reference coordinates separate from the commanded tool.
        self._tcp_parent_frame = f"{name}_link8"
        self._tcp_target_frame = (
            f"{namespace.strip('/') + '/' if namespace else ''}{name}_rbs_tcp"
            if target_frame is None else None
        )
        cartesian_target_frame = self._tcp_target_frame if target_frame is None else str(target_frame).strip('/')
        if not cartesian_target_frame:
            raise ValueError("target_frame must be a nonempty TF frame")
        self._tcp_tf_broadcaster = None

        # Initialize interfaces for available control strategies
        cartesian_impedance_controller = CsfCartesianImpedanceControllerInterface(
            ros_plugin_name="cartesian_impedance_controller",
            topic="cartesian_command",
            namespace=namespace,
            Kp=np.array([2000.0, 2000.0, 2000.0]),
            Kr=np.array([30.0, 30.0, 30.0]),
            R=np.eye(3),
            D=2.0,
            reference_frame=f"{name}_link0",
            target_frame=cartesian_target_frame,
        )

        joint_position_trajectory_controller = JointTrajectoryControllerInterface(ros_plugin_name="fr3_arm_controller", topic="joint_trajectory", action="follow_joint_trajectory", namespace=namespace)
        joint_position_controller = JointPositionControllerInterface(ros_plugin_name="fr3_arm_controller", topic="joint_trajectory", namespace=namespace)

        # Initialize robot base class
        robot_ros2.__init__(
            self,
            name=name,
            namespace=namespace,
            strategy_to_controller_interface_mapping={
                "CartesianImpedance": cartesian_impedance_controller,
                "JointPositionTrajectory": joint_position_trajectory_controller,
                "JointPosition": joint_position_controller,
            },
            joint_states_topic="joint_states",
            control_strategy=control_strategy,
        )

        if self._tcp_target_frame is not None:
            self._tcp_tf_broadcaster = StaticTransformBroadcaster(self._node)
            self._publish_tcp_transform()

        self.SIM = SIM
        
        # Initialize collision behavior tracking
        self._collision_behavior = None

        if not self.SIM:
            # Add wrench state subscription
            self.force_state_subscription = self._node.create_subscription(msg_type=WrenchStamped, topic=f"{self._namespace}/franka_robot_state_broadcaster/external_wrench_in_base_frame", callback=self._force_state_callback, qos_profile=qos_profile_sensor_data)
            # Create EE load service client
            self._set_load_client = self._node.create_client(SetLoad, f"{self._namespace}/service_server/set_load")
            while not self._set_load_client.wait_for_service(timeout_sec=1.0):
                self.Message(f"Service {self._namespace}/service_server/set_load not available, waiting...", 1)

            # Set TCP frame service client
            self._set_tcp_frame_client = self._node.create_client(SetTCPFrame, f"{self._namespace}/service_server/set_tcp_frame")
            while not self._set_tcp_frame_client.wait_for_service(timeout_sec=1.0):
                self.Message(f"Service {self._namespace}/service_server/set_tcp_frame not available, waiting...", 1)

            # Collision behavior service client
            self._set_collision_behavior_client = self._node.create_client(SetFullCollisionBehavior, f"{self._namespace}/service_server/set_full_collision_behavior")
            while not self._set_collision_behavior_client.wait_for_service(timeout_sec=1.0):
                self.Message(f"Service {self._namespace}/service_server/set_full_collision_behavior not available, waiting...", 1)

            # Error recovery action client
            self._error_recovery_client = ActionClient(self._node, ErrorRecoveryAction, f"{self._namespace}/action_server/error_recovery")
            while not self._error_recovery_client.wait_for_server(timeout_sec=1.0):
                self.Message(f"Action server {self._namespace}/action_server/error_recovery not available, waiting...", 1)

        # Start spinning only after all publishers/subscribers/clients are created
        self._start_spinning(wait_for_state=True)

        # Control strategy (if provided) is applied by _start_spinning via _desired_strategy

        # Finalize robot state
        self.Init()
        self.DebugMessage("Initialized")

    def Check(self, silent: bool = False) -> list:
        """Return the current list of detected robot issues."""
        return []

    def shutdown(self) -> None:
        """Shut down the ROS 2 robot wrapper and its background spinner."""
        self.Shutdown()

    def GetFullCollisionBehavior(self) -> dict | None:
        """Get the current collision behavior thresholds tracked internally.

        Returns the collision behavior that was set via ``SetFullCollisionBehavior``.
        Does not query the robot, so only returns values that have been set through
        this interface. If collision behavior has not been set internally, returns ``None``.

        Returns
        -------
        dict or None
            Dictionary with keys:
            - ``'lower_torque_acc'``: Contact torque thresholds during acceleration (list of 7 floats)
            - ``'upper_torque_acc'``: Collision torque thresholds during acceleration (list of 7 floats)
            - ``'lower_torque_nom'``: Contact torque thresholds during constant-velocity (list of 7 floats)
            - ``'upper_torque_nom'``: Collision torque thresholds during constant-velocity (list of 7 floats)
            - ``'lower_force_acc'``: Contact force/torque thresholds during acceleration (list of 6 floats)
            - ``'upper_force_acc'``: Collision force/torque thresholds during acceleration (list of 6 floats)
            - ``'lower_force_nom'``: Contact force/torque thresholds during constant-velocity (list of 6 floats)
            - ``'upper_force_nom'``: Collision force/torque thresholds during constant-velocity (list of 6 floats)
            
            Returns ``None`` if collision behavior has not been set via ``SetFullCollisionBehavior``.
            Note: This only tracks values set through this interface; values set externally via ROS
            are not reflected here.
        """
        if self._collision_behavior is None:
            self.ErrorMessage("GetFullCollisionBehavior: No collision behavior set internally")
            return None
        return self._collision_behavior

    def SetFullCollisionBehavior(
        self,
        *,
        lower_torque_acc: ArrayLike = (25.0, 25.0, 22.0, 20.0, 19.0, 17.0, 14.0),
        upper_torque_acc: ArrayLike = (35.0, 35.0, 32.0, 30.0, 29.0, 27.0, 24.0),
        lower_torque_nom: ArrayLike = (25.0, 25.0, 22.0, 20.0, 19.0, 17.0, 14.0),
        upper_torque_nom: ArrayLike = (35.0, 35.0, 32.0, 30.0, 29.0, 27.0, 24.0),
        lower_force_acc: ArrayLike = (30.0, 30.0, 30.0, 25.0, 25.0, 25.0),
        upper_force_acc: ArrayLike = (40.0, 40.0, 40.0, 35.0, 35.0, 35.0),
        lower_force_nom: ArrayLike = (30.0, 30.0, 30.0, 25.0, 25.0, 25.0),
        upper_force_nom: ArrayLike = (40.0, 40.0, 40.0, 35.0, 35.0, 35.0),
    ) -> int:
        """Set separate torque and force collision thresholds for acceleration and nominal phases.

        Wraps ``franka::Robot::setCollisionBehavior`` (8-argument overload) via the
        ROS 2 service ``/service_server/set_full_collision_behavior``.

        Forces or torques between the *lower* and *upper* threshold are reported as
        **contacts** in ``RobotState``.  Values that exceed the *upper* threshold are
        registered as a **collision** and cause the robot to stop moving.
        Call ``automaticErrorRecovery`` (or the equivalent ROS 2 service) to resume
        after a collision.

        Parameters
        ----------
        lower_torque_acc : ArrayLike, length 7
            Contact torque thresholds during acceleration/deceleration for each
            joint in Nm.  Default: ``(25, 25, 22, 20, 19, 17, 14)``.
        upper_torque_acc : ArrayLike, length 7
            Collision torque thresholds during acceleration/deceleration for each
            joint in Nm.  Default: ``(35, 35, 32, 30, 29, 27, 24)``.
        lower_torque_nom : ArrayLike, length 7
            Contact torque thresholds during constant-velocity motion for each
            joint in Nm.  Default: ``(25, 25, 22, 20, 19, 17, 14)``.
        upper_torque_nom : ArrayLike, length 7
            Collision torque thresholds during constant-velocity motion for each
            joint in Nm.  Default: ``(35, 35, 32, 30, 29, 27, 24)``.
        lower_force_acc : ArrayLike, length 6
            Contact force/torque thresholds during acceleration/deceleration for
            ``(x, y, z)`` in N and ``(R, P, Y)`` in Nm.
            Default: ``(30, 30, 30, 25, 25, 25)``.
        upper_force_acc : ArrayLike, length 6
            Collision force/torque thresholds during acceleration/deceleration for
            ``(x, y, z)`` in N and ``(R, P, Y)`` in Nm.
            Default: ``(40, 40, 40, 35, 35, 35)``.
        lower_force_nom : ArrayLike, length 6
            Contact force/torque thresholds during constant-velocity motion for
            ``(x, y, z)`` in N and ``(R, P, Y)`` in Nm.
            Default: ``(30, 30, 30, 25, 25, 25)``.
        upper_force_nom : ArrayLike, length 6
            Collision force/torque thresholds during constant-velocity motion for
            ``(x, y, z)`` in N and ``(R, P, Y)`` in Nm.
            Default: ``(40, 40, 40, 35, 35, 35)``.

        Returns
        -------
        int
            ``0`` on success, ``-1`` on failure.

        Raises
        ------
        RuntimeError
            If called in simulation mode.
        ValueError
            If a threshold array does not have the required length.

        See Also
        --------
        https://frankarobotics.github.io/libfranka/latest/classfranka_1_1Robot.html
        """

        if self.SIM:
            self.ErrorMessage("SetFullCollisionBehavior: Not available in SIM mode")
            return 0

        def _AsFloatList(x: ArrayLike, n: int, name: str) -> list[float]:
            vals = list(x)
            if len(vals) != n:
                raise ValueError(f"{name} must have length {n}, got {len(vals)}")
            return [float(v) for v in vals]

        request = SetFullCollisionBehavior.Request()
        request.lower_torque_thresholds_acceleration = _AsFloatList(lower_torque_acc, 7, "lower_torque_acc")
        request.upper_torque_thresholds_acceleration = _AsFloatList(upper_torque_acc, 7, "upper_torque_acc")
        request.lower_torque_thresholds_nominal = _AsFloatList(lower_torque_nom, 7, "lower_torque_nom")
        request.upper_torque_thresholds_nominal = _AsFloatList(upper_torque_nom, 7, "upper_torque_nom")
        request.lower_force_thresholds_acceleration = _AsFloatList(lower_force_acc, 6, "lower_force_acc")
        request.upper_force_thresholds_acceleration = _AsFloatList(upper_force_acc, 6, "upper_force_acc")
        request.lower_force_thresholds_nominal = _AsFloatList(lower_force_nom, 6, "lower_force_nom")
        request.upper_force_thresholds_nominal = _AsFloatList(upper_force_nom, 6, "upper_force_nom")

        self._control_helper.deactivate(self.controller._ros_plugin_name)
        future = self._set_collision_behavior_client.call_async(request)
        while rclpy.ok() and not future.done():
            sleep(0.01)
        self._control_helper.activate(self.controller._ros_plugin_name)
        if future.done() and future.result() is not None:
            # Store the collision behavior state internally
            self._collision_behavior = {
                'lower_torque_acc': request.lower_torque_thresholds_acceleration,
                'upper_torque_acc': request.upper_torque_thresholds_acceleration,
                'lower_torque_nom': request.lower_torque_thresholds_nominal,
                'upper_torque_nom': request.upper_torque_thresholds_nominal,
                'lower_force_acc': request.lower_force_thresholds_acceleration,
                'upper_force_acc': request.upper_force_thresholds_acceleration,
                'lower_force_nom': request.lower_force_thresholds_nominal,
                'upper_force_nom': request.upper_force_thresholds_nominal,
            }
            self.DebugMessage("SetFullCollisionBehavior: Collision behavior updated")
            return 0
        else:
            self.ErrorMessage(f"SetFullCollisionBehavior: Service call failed {future.exception()}")
            return -1

    def ErrorRecovery(self) -> int:
        """Trigger automatic error recovery on the robot.

        Sends an ``ErrorRecovery`` goal to ``/action_server/error_recovery``
        to reset the robot after a collision or error has been detected.
        Equivalent to ``franka::Robot::automaticErrorRecovery``.

        Returns
        -------
        int
            ``0`` on success, ``-1`` on failure.
        """
        if self.SIM:
            self.WarningMessage("ErrorRecovery: Not available in SIM mode")
            return -1
        
        goal_handle_future = self._error_recovery_client.send_goal_async(ErrorRecoveryAction.Goal())
        while rclpy.ok() and not goal_handle_future.done():
            sleep(0.01)
        if not goal_handle_future.done() or goal_handle_future.result() is None:
            self.ErrorMessage("ErrorRecovery: Goal rejected or server unavailable")
            return -1
        goal_handle = goal_handle_future.result()
        if not goal_handle.accepted:
            self.ErrorMessage("ErrorRecovery: Goal rejected by action server")
            return -1
        result_future = goal_handle.get_result_async()
        while rclpy.ok() and not result_future.done():
            sleep(0.01)
        if result_future.done() and result_future.result() is not None:
            if result_future.result().status != GoalStatus.STATUS_SUCCEEDED:
                self.ErrorMessage("ErrorRecovery: Recovery action did not succeed")
                return -1
            self.DebugMessage("ErrorRecovery: Robot error recovered")
            
            # Hardware may be in unconfigured state after error recovery.
            # Properly configure and activate the hardware interface.
            if not self._control_helper.configure_hardware("FrankaHardwareInterface"):
                self.ErrorMessage("ErrorRecovery: Failed to configure hardware")
                return -1
            self.DebugMessage("ErrorRecovery: Hardware configured")
            
            if not self._control_helper.activate_hardware("FrankaHardwareInterface"):
                self.ErrorMessage("ErrorRecovery: Failed to activate hardware")
                return -1
            self.DebugMessage("ErrorRecovery: Hardware activated")

            # Ensure controller is operational after hardware reactivation.
            ctrl_name = self.controller._ros_plugin_name
            ctrl_state = self._control_helper.get_state(ctrl_name)
            if ctrl_state == "active":
                # Force a restart cycle now that command interfaces are available.
                if not self._control_helper.deactivate(ctrl_name):
                    self.ErrorMessage("ErrorRecovery: Failed to deactivate controller after hardware activation")
                    return -1
                if not self._control_helper.activate(ctrl_name):
                    self.ErrorMessage("ErrorRecovery: Failed to reactivate controller after restart")
                    return -1
            else:
                if not self._control_helper.activate(ctrl_name):
                    self.ErrorMessage("ErrorRecovery: Failed to activate controller")
                    return -1
            self.DebugMessage("ErrorRecovery: Controller ready")

            previous = self.joint_state
            previous_stamp = (
                (previous.header.stamp.sec, previous.header.stamp.nanosec)
                if previous is not None else None
            )
            deadline = time.monotonic() + 5.0
            while rclpy.ok() and time.monotonic() < deadline:
                state = self.joint_state
                if state is not None and state is not previous:
                    stamp = (state.header.stamp.sec, state.header.stamp.nanosec)
                    if previous_stamp is None or stamp > previous_stamp:
                        if (all(name in state.name for name in self.joint_names)
                                and len(state.position) == len(state.name)
                                and np.isfinite(state.position).all()):
                            self.ResetCurrentTarget(do_move=False)
                            self.DebugMessage("ErrorRecovery: Target reset to fresh measured state")
                            break
                sleep(0.01)
            else:
                self.ErrorMessage("ErrorRecovery: No fresh joint state; target was not reset")
                return -1
            
            self.DebugMessage("ErrorRecovery: Recovery complete")
            return 0
        else:
            self.ErrorMessage(f"ErrorRecovery: Failed {result_future.exception()}")
            return -1

    def SetPayload(self, mass: float, COM: ArrayLike = (0, 0, 0),
                   inertia: ArrayLike | None = None, frame_id: str | None = None,
                   *, stop_start: bool = False, apply_on_activation: bool = False,
                   timeout: float = 5.0) -> int:
        """Set additional Cartesian-controller payload, independently of SetLoad.

        Use frame_id="fr3_hand_tcp" for properties in the stock hand TCP.
        Otherwise the current Cartesian interface target_frame is used. Inertia
        defaults to zero. stop_start=True uses ROS controller-manager switching
        and bypasses payload smoothing on restart. Never also pass this same
        additional mass to the hardware SetLoad service. Works in real and SIM
        modes when the Cartesian controller has payload compensation enabled.
        """
        if not isinstance(self.controller, CsfCartesianImpedanceControllerInterface):
            self.ErrorMessage("SetPayload: requires the Cartesian impedance controller interface")
            return -1
        return self.controller.SetPayload(
            mass, COM=COM, inertia=inertia, frame_id=frame_id,
            stop_start=stop_start, apply_on_activation=apply_on_activation, timeout=timeout)

    def SetLoad(self, mass: float, COM: tuple = [0, 0, 0], inertia: tuple = None) -> int:
        """Update the load configuration on the physical robot."""

        if self.SIM:
            self.ErrorMessage("SetLoad: Not available in SIM mode")
            return 0

        if (not isscalar(mass)) and (mass <= 0):
            raise ValueError("Mass must be scalar > 0")
        COM = vector(COM, dim=3)
        inertia = matrix(inertia, shape=(3, 3))

        request = SetLoad.Request()
        request.mass = mass
        request.center_of_mass = COM
        # request.load_inertia = inertia.flatten(order='F').tolist()  # column-major flatten

        self._control_helper.deactivate(self.controller._ros_plugin_name)
        future = self._set_load_client.call_async(request)
        while rclpy.ok() and not future.done():
            sleep(0.01)
        self._control_helper.activate(self.controller._ros_plugin_name)
        if future.done() and future.result() is not None:
            self.DebugMessage(f"SetLoad: Load set to mass={mass}, COM={COM}, inertia={inertia}")
            return 0
        else:
            self.ErrorMessage(f"SetLoad: Service call failed {future.exception()}")
            return -1

    def _publish_tcp_transform(self) -> None:
        """Publish the local TCP used by kinematics as the Cartesian target frame."""
        broadcaster = getattr(self, "_tcp_tf_broadcaster", None)
        if broadcaster is None:
            return
        pose = map_pose(T=self.TCP, out="x")
        transform = TransformStamped()
        transform.header.stamp = self._node.get_clock().now().to_msg()
        transform.header.frame_id = self._tcp_parent_frame
        transform.child_frame_id = self._tcp_target_frame
        transform.transform.translation.x = float(pose[0])
        transform.transform.translation.y = float(pose[1])
        transform.transform.translation.z = float(pose[2])
        transform.transform.rotation.w = float(pose[3])
        transform.transform.rotation.x = float(pose[4])
        transform.transform.rotation.y = float(pose[5])
        transform.transform.rotation.z = float(pose[6])
        broadcaster.sendTransform(transform)

    def SetTCP(self, *tcp: np.ndarray, frame: str = "Gripper", send_to_robot: bool = True, EE_frame: str = "Flage") -> int:
        """Set the TCP locally and optionally forward it to the robot service."""
        if len(tcp) > 0 and tcp[0] is not None:
            x = self.spatial(tcp[0])
            if x.shape == (4, 4):
                _tcp = x
            elif x.shape == (3, 3):
                _tcp = map_pose(R=x, out="T")
            elif isvector(x, dim=7):
                _tcp = map_pose(x=x, out="T")
            elif isvector(x, dim=3):
                _tcp = map_pose(p=x, out="T")
            elif isvector(x, dim=4):
                _tcp = map_pose(Q=x, out="T")
            else:
                raise ValueError(f"TCP shape {x.shape} not supported")
        else:
            _tcp = np.eye(4)
        if check_option(frame, "Flange"):
            newTCP = _tcp
        elif check_option(frame, "Gripper"):
            newTCP = self.TCPGripper @ _tcp
        else:
            raise ValueError(f"Frame '{frame}' not supported")
        self.TCP = newTCP
        self._publish_tcp_transform()
        rx, rJ = self.Kinmodel(self._command.q)
        self._command.x = rx
        self._command.v = rJ @ self._command.qdot

        if send_to_robot:
            return self._set_tcp_frame(newTCP)

        self.GetState()
        self.Update()
        return 0

    def _set_tcp_frame(self, transformation: np.ndarray = np.eye(4)) -> int:
        """Send a TCP frame update request to the physical robot."""

        if self.SIM:
            self.ErrorMessage("SetTCPFrame: Not available in SIM mode")
            return 0

        transformation = matrix(transformation, shape=(4, 4))

        request = SetTCPFrame.Request()
        request.tcp_frame = transformation.flatten(order="F").tolist()  # column-major flatten

        self._control_helper.deactivate(self.controller._ros_plugin_name)
        future = self._set_tcp_frame_client.call_async(request)
        while rclpy.ok() and not future.done():
            sleep(0.01)
        self._control_helper.activate(self.controller._ros_plugin_name)
        if future.done() and future.result() is not None:
            self.DebugMessage(f"SetTCPFrame: TCP frame set to \n{transformation}")
            return 0
        else:
            self.ErrorMessage(f"SetTCPFrame: Service call failed {future.exception()}")
            return 1


if __name__ == "__main__":

    # Example usage of the fr3 robot class with ROS2 Cartesian controller and joint trajectory controller.
    rclpy.init()

    r = fr3(SIM=True)

    print("Robot:", r.Name)
    print("q: ", r.q)
    print("x: ", r.x)

    print("Change to joint-space control")
    r.SetStrategy("JointPositionTrajectory")
    r.JMove(r.q_home)

    start_time = time.time()
    r.CMove(r.x, 2)
    print("command duration: {:.2f} seconds".format(time.time() - start_time))
    print("q: ", r.q)
    print("x: ", r.x)

    start_time = time.time()
    r.CMoveFor([0, 0, -0.05], 2)
    print("command duration: {:.2f} seconds".format(time.time() - start_time))

    r.SetStrategy("CartesianImpedance")
    start_time = time.time()
    r.CMoveFor([0, 0, 0.05], 2)
    print("command duration: {:.2f} seconds".format(time.time() - start_time))

    print("Returned to original position.")

    r.shutdown()
    rclpy.shutdown()