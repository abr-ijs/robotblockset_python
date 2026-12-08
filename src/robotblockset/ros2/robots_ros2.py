"""ROS 2 robot state, controller selection, and motion command integration.

``robot_ros2`` connects RobotBlockSet robots to joint-state and wrench feedback,
controller-manager services, and controller interfaces from controllers_ros2.
It owns a background executor and optionally owns the ROS node. Subclasses
provide robot specifications and controller mappings, then start the executor
before selecting a strategy. The caller must initialize the rclpy context.

Joint commands, trajectories, and Cartesian commands are delegated to the active
interface. Supported commands and completion semantics depend on that interface;
publishing a setpoint does not confirm that the robot has reached it.

Copyright (c) 2024- Jozef Stefan Institute

Authors: Leon Zlajpah, Mihael Simonic."""

from __future__ import annotations

# pyright: reportMissingImports=false

from typing import Optional, Any, Dict, List
import numpy as np
from time import sleep, time
from copy import deepcopy
from threading import Thread

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
except Exception as e:
    raise RuntimeError("ROS2 rclpy not installed.\nYou can install rclpy with commands:\n   sudo apt update\nsudo apt install ros-<ros-distro>-rclpy") from None

try:
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import WrenchStamped
except Exception as e:
    raise RuntimeError("Problems with importing ROS2 messages. Check if all are installed.") from None

from robotblockset.robots import robot, MotionResultCodes
from robotblockset.tools import rbs_type, isvector, vector, check_option
from robotblockset.transformations import frame2world, map_pose
from robotblockset.ros2.controllers_ros2 import controller_manager_helper
from robotblockset.ros2.controllers_ros2 import JointTrajectoryControllerInterface, RosControllerInterface
from robotblockset.rbs_typing import ArrayLike, JointConfigurationType, JointVelocityType, JointTorqueType, Pose3DType, Velocity3DType, WrenchType, JointPathType, TimesType


class robot_ros2(robot):
    """
    Base class for ROS 2-backed robot interfaces.

    Attributes
    ----------
    Name : str
        Name of the ROS 2 node and RobotBlockSet robot instance.
    _namespace : str
        Normalized ROS namespace prefix used for topics, actions, and services.
    controller : RosControllerInterface | None
        Active controller interface bound to the robot.
    joint_state : JointState | None
        Last received joint-state message.
    force_state : WrenchStamped | None
        Last received force/torque message.
    """

    def __init__(self, name: str, namespace: str = "", joint_states_topic: Optional[str] = "joint_states", control_strategy: Optional[str] = None, strategy_to_controller_interface_mapping: Optional[Dict[str, RosControllerInterface]] = None, node: Optional[Node] = None, control_manager_name: Optional[str] = "controller_manager") -> None:
        """
        Initialize a ROS 2 robot interface.

        Parameters
        ----------
        name : str
            Name of the robot node.
        namespace : str, optional
            Namespace for the robot topics, actions, and services.
        joint_states_topic : str | None, optional
            Relative topic used to subscribe to joint states. If ``None``, no
            joint-state subscription is created.
        control_strategy : str | None, optional
            Initial RobotBlockSet control strategy.
        strategy_to_controller_interface_mapping : dict[str, RosControllerInterface] | None, optional
            Mapping from strategy names to controller interface instances.
        node : Node | None, optional
            Optional externally created ROS 2 node to use. If ``None``, a new node is created with the given name.
        control_manager_name : str, optional
            Name of the ROS 2 controller manager.

        Notes
        -----
        Subclasses may create additional subscriptions, clients, and publishers
        before calling :meth:`_start_spinning`.
        """
        robot.__init__(self)
        if node is None:
            self._node = Node(name)
            self._owns_node = True
        else:
            self._node = node
            self._owns_node = False
        if namespace is None or namespace == "":
            self._namespace = ""
        else:
            self._namespace = "/" + str(namespace).strip("/")

        # Robot name for logging
        self.Name = name

        # Mapping of RBS strategies to ros_control controller interfaces
        self._strategy_to_controller_interface_mapping = strategy_to_controller_interface_mapping or {}
        self._control_strategy = control_strategy
        self.controller: Optional[RosControllerInterface] = None

        # Create the executor
        self._executor = MultiThreadedExecutor()
        self._executor.add_node(self._node)

        # Initialize the control helper
        if self._strategy_to_controller_interface_mapping == {}:
            self._node.get_logger().info("No Strategy<->Control_interface mapping  and control manager is not used")
            self._control_helper = None
        else:
            self._control_helper = controller_manager_helper(self._node, namespace=namespace, controller_manager_name=control_manager_name)

        # Lifecycle flags: Shutdown() and __del__ must share one cleanup path.
        self._shutdown_started = False
        self._shutdown_complete = False

        # Spin control
        self._spinning = False
        self._spin_thread = None

        # Connection and state variables
        self._connected = False

        self.joint_state: Optional[JointState] = None
        self._last_joint_state_callback_time = 0
        self.force_state: Optional[WrenchStamped] = None
        self._last_force_state_callback_time = 0

        self._reorder = None
        self._wait_for_action_server = True  # Motion command wait to get Action server response

        # Initialize ROS2 subscription to joint states
        if joint_states_topic is not None:
            topic_full_name = f"{self._namespace}/{joint_states_topic.strip('/')}"
            self._node.get_logger().info(f"Subscribing to joint states topic: {topic_full_name}")
            self._joint_states_sub = self._node.create_subscription(msg_type=JointState, topic=topic_full_name, callback=self._joint_state_callback, qos_profile=qos_profile_sensor_data)

        # We don't start spinning here yet. Subclasses may add more subs/clients first to avoid
        # concurrent entity mutations during wait set building. They should call
        # self._start_spinning(wait_for_state=True) when ready.

        # Subclasses should also SetStrategy after spinning starts.

    def __del__(self) -> None:
        """Release ROS resources on garbage collection unless already shut down.

        Explicit ``Shutdown()`` is preferred. Repeated destruction is a no-op,
        including during interpreter teardown or partial construction.
        """
        try:
            if not getattr(self, "_shutdown_started", False):
                self._shutdown()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Spinning
    # ------------------------------------------------------------------
    def _run(self) -> None:
        """
        Execute the background ROS 2 spin loop.

        Notes
        -----
        The loop repeatedly calls ``spin_once`` on the shared executor so that
        callback processing remains responsive to shutdown requests.
        Transient errors from entity destruction (e.g. when switching controllers)
        are caught per-iteration so the loop continues rather than exiting.
        """
        while rclpy.ok() and getattr(self, "_spinning", False):
            self._executor.spin_once(timeout_sec=0.1)

    def _start_spinning(self, wait_for_state: bool = True, timeout_sec: float = 10.0) -> None:
        """
        Start the executor thread and optionally wait for initial state feedback.

        Parameters
        ----------
        wait_for_state : bool, optional
            Whether to wait for the first joint state message to arrive.
        timeout_sec : float, optional
            Timeout in seconds when waiting for the first joint state.
        Returns
        -------
        None

        Notes
        -----
        If ``wait_for_state`` is enabled and no joint state arrives within the
        timeout, the robot remains marked as disconnected.
        """
        if self._spinning:
            return
        self._spinning = True
        self._spin_thread = Thread(target=self._run, args=(), kwargs={}, daemon=True)
        self._spin_thread.start()

        # Optionally wait for first state message to arrive
        if wait_for_state:
            waited = 0.0
            step = 0.05
            while self.joint_state is None and waited < timeout_sec:
                sleep(step)
                waited += step
            if self.joint_state is None:
                self._node.get_logger().warning("No joint state received within timeout; continuing without connection confirmation.")
                self._connected = False
            else:
                self._connected = True
                self._node.get_logger().info("Connected")

        # Apply desired strategy now that spinning is active
        if self._control_strategy is not None:
            self.SetStrategy(self._control_strategy)
        else:
            self.controller = None
            self._control_strategy = None
            self._node.get_logger().warning("Initializing robot object without a controller.")

    def _shutdown(self, join_timeout: float = 2.0) -> None:
        """Stop the ROS 2 executor and release owned resources once.

        Parameters
        ----------
        join_timeout : float, optional
            Maximum time in seconds to join the background spin thread.

        Notes
        -----
        This method is idempotent. An explicit ``Shutdown()`` prevents a second
        cleanup from ``__del__``. The supplied ROS node is never destroyed.
        """
        if getattr(self, "_shutdown_started", False):
            return
        self._shutdown_started = True

        node = getattr(self, "_node", None)
        executor = getattr(self, "_executor", None)
        helper = getattr(self, "_control_helper", None)
        spin_thread = getattr(self, "_spin_thread", None)

        def log(level: str, message: str) -> None:
            """Log cleanup diagnostics while tolerating an unavailable ROS logger."""
            try:
                if node is not None:
                    getattr(node.get_logger(), level)(message)
            except Exception:
                pass

        self._spinning = False
        try:
            if spin_thread is not None and spin_thread.is_alive():
                log("info", "Waiting for ROS2 spin thread to finish...")
                spin_thread.join(timeout=join_timeout)
                if spin_thread.is_alive():
                    log("warning", "ROS2 spin thread did not exit within timeout")
        except Exception as exc:
            log("error", f"Error while stopping spin thread: {exc}")

        try:
            if helper is not None:
                log("info", "Shutting down control helper...")
                helper._shutdown()
        except Exception as exc:
            log("error", f"Error while shutting down control helper: {exc}")

        try:
            if executor is not None:
                if node is not None:
                    log("info", "Removing node from executor...")
                    executor.remove_node(node)
                log("info", "Shutting down executor...")
                executor.shutdown()
        except Exception as exc:
            log("error", f"Error while shutting down executor: {exc}")

        try:
            if node is not None and getattr(self, "_owns_node", False):
                log("info", "Destroying node...")
                node.destroy_node()
        except Exception as exc:
            log("error", f"Error while destroying node: {exc}")
        finally:
            self._spin_thread = None
            self._executor = None
            self._control_helper = None
            self._node = None
            self._shutdown_complete = True

    # States
    def _joint_state_callback(self, data: JointState) -> None:
        """
        Store the latest joint-state message.

        Parameters
        ----------
        data : JointState
            Joint-state message received from ROS 2.
        """
        self.joint_state = deepcopy(data)
        self._last_joint_state_callback_time = self.simtime()

    def _force_state_callback(self, data: WrenchStamped) -> None:
        """
        Store the latest force/torque message.

        Parameters
        ----------
        data : WrenchStamped
            Force/torque message received from ROS 2.
        """
        self.force_state = data
        self._last_force_state_callback_time = self.simtime()

    def GetState(self) -> None:
        """
        Update the RobotBlockSet state from the latest ROS 2 messages.

        Notes
        -----
        Joint positions, velocities, efforts, and force/torque data update
        ``_actual``. Pose and twist are computed from the kinematic model.
        This method does not modify ``_command``.
        """
        if self.joint_state is not None:
            if self._reorder is None:
                self._reorder = [self.joint_state.name.index(a) for a in self.joint_names if a in self.joint_state.name]

            pos = [self.joint_state.position[i] for i in self._reorder]
            vel = [self.joint_state.velocity[i] for i in self._reorder]
            trq = [self.joint_state.effort[i] for i in self._reorder]

            self._tt = self.simtime()
            self._actual.q = rbs_type(pos)
            self._actual.qdot = rbs_type(vel)
            self._actual.trq = rbs_type(trq)

            x, J = self.Kinmodel()
            self._actual.x = x
            self._actual.v = J @ self._actual.qdot

        if self.force_state:
            _f = self.force_state.wrench.force
            _t = self.force_state.wrench.torque
            self._actual.FT = rbs_type([_f.x, _f.y, _f.z, _t.x, _t.y, _t.z])

        self._last_update = self.simtime()  # Do not change !

    # Strategies
    def AvailableStrategies(self) -> List[str]:
        """
        Return the available control strategies for the robot.

        Returns
        -------
        List[str]
            A list of available control strategies.
        """
        return list(self._strategy_to_controller_interface_mapping.keys())

    def SetStrategy(self, new_strategy: str, **kwargs: Any) -> None:
        """Switch ROS 2 controllers, preserving the actual active strategy on failure.

        Parameters
        ----------
        new_strategy : str
            RBS strategy to activate.

        Raises
        ------
        ValueError
            If the requested strategy is not supported.
        RuntimeError
            If controller loading, switching, or RBS interface activation fails.
            An attempted recovery is performed when switching succeeded but the
            Python interface could not be activated. The actual controller-manager
            state is used to reconcile RBS bookkeeping.

        Notes
        -----
        The currently registered interface is not destroyed before the ROS 2
        switch succeeds. This avoids losing the previous controller on a rejected
        switch. A separate controller_manager read is used to confirm success.
        """
        if new_strategy not in self.AvailableStrategies():
            raise ValueError(f"Strategy '{new_strategy}' not supported")

        ci = self._strategy_to_controller_interface_mapping
        target = ci[new_strategy]
        target_name = target._ros_plugin_name
        known = {iface._ros_plugin_name for iface in ci.values()}
        states = {c.name: c for c in self._control_helper.list_controllers()}
        active = [name for name, c in states.items() if name in known and c.state == "active" and len(c.claimed_interfaces) > 0]
        if len(active) > 1:
            raise RuntimeError(f"Multiple active motion controllers: {active}")

        old_name = active[0] if active else None
        old_iface = self.controller
        old_strategy = self._control_strategy

        def reconcile() -> None:
            """Keep RBS interface information consistent with controller_manager."""
            current = {c.name: c.state for c in self._control_helper.list_controllers()}
            if old_name is not None and current.get(old_name) == "active" and old_iface is not None and getattr(old_iface, "_registered", False):
                self.controller = old_iface
                self._control_strategy = old_strategy if old_iface is ci.get(old_strategy) else next((key for key, value in ci.items() if value is old_iface), None)
            else:
                # Do not advertise a working RBS controller when no matching
                # registered Python interface is available.
                self.controller = None
                self._control_strategy = None

        if old_name == target_name and old_iface is target and getattr(target, "_registered", False):
            self.DebugMessage(f"Not switching; already using '{new_strategy}'")
            return

        if target_name not in states and not self._control_helper.load_controller(target_name):
            reconcile()
            raise RuntimeError(f"Cannot load ROS 2 controller '{target_name}' for '{new_strategy}'")

        # Only stop motion after confirming the new controller is loadable.
        if old_name is not None and old_iface is ci.get(old_strategy) and getattr(old_iface, "_registered", False):
            try:
                self.Abort()
                self.Stop()
            except Exception as exc:
                self._node.get_logger().warning(f"Pre-switch motion stop failed: {exc}")

        if old_name != target_name:
            ok = self._control_helper.switch_controllers(stop_list=[old_name] if old_name else [], start_list=[target_name])
            actual = {c.name: c.state for c in self._control_helper.list_controllers()}
            if not ok or actual.get(target_name) != "active" or (old_name and actual.get(old_name) == "active"):
                reconcile()
                raise RuntimeError(f"Cannot activate '{new_strategy}' ({target_name}); controller states: {actual}. Check controller_manager logs")

        try:
            # Snapshot target before binding the new interface, as in the
            # original implementation.
            self.ResetCurrentTarget(do_move=False)
            if old_iface is not None and getattr(old_iface, "_registered", False) and old_iface is not target:
                old_iface._unregister_interface()
            if not getattr(target, "_registered", False):
                target.Activate(robot=self, node=self._node)
        except Exception as exc:
            if old_name and old_name != target_name:
                try:
                    self._control_helper.switch_controllers(stop_list=[target_name], start_list=[old_name])
                    if old_iface is not None and not getattr(old_iface, "_registered", False):
                        old_iface.Activate(robot=self, node=self._node)
                except Exception as rollback_exc:
                    self._node.get_logger().error(f"Controller rollback failed: {rollback_exc}")
            reconcile()
            raise RuntimeError(f"RBS interface activation failed for '{new_strategy}': {exc}") from exc

        self.controller = target
        self._control_strategy = new_strategy
        self.DebugMessage(f"Strategy set to '{new_strategy}'")
        return

    # Status
    def isConnected(self) -> bool:
        """
        Check whether the robot has received initial state feedback.

        Returns
        -------
        bool
            ``True`` if the robot is connected, otherwise ``False``.
        """
        return self._connected

    def Shutdown(self, join_timeout: float = 2.0) -> None:
        """
        Shut down the robot node and its background executor.

        Parameters
        ----------
        join_timeout : float, optional
            Seconds to wait for the background spin thread to stop.
        """
        self._shutdown(join_timeout=join_timeout)

    # Movements
    def StopMotion(self) -> Optional[int]:
        """
        Stop the current motion and reset the local target state.

        Returns
        -------
        int | None
            Result code from the controller's abort call, if available.

        Notes
        -----
        The robot state is switched to stop mode and the current RobotBlockSet
        target is reset even when the controller does not provide an explicit
        abort method.
        """
        _res = None
        if hasattr(self.controller, "abort_motion"):
            _res = self.controller.abort_motion()
        self.Stop()
        self.ResetCurrentTarget()
        return _res

    def EnableWaitForActionServer(self, check: bool = True) -> None:
        """
        Enable waiting for action completion callbacks.

        Parameters
        ----------
        check : bool, optional
            Whether to enable check. Default is True.

        Returns
        -------
        None
        """
        self._wait_for_action_server = check

    def DisableWaitForActionServer(self) -> None:
        """
        Disable waiting for action completion callbacks.
        """
        self._wait_for_action_server = False

    def WaitUntilDone(self, timeout: Optional[float] = None) -> int:
        """
        Wait until the controller reports motion completion.

        Parameters
        ----------
        timeout : float, optional
            Maximum time to wait in seconds. If ``None``, wait indefinitely.

        Returns
        -------
        int
            Controller result code, or NO_RESPONSE when the timeout expires.
            Returns MOTION_SUCCESS if the controller has no completion state.

        Notes
        -----
        This method polls ``self.controller.motion_done`` and updates the robot
        state while waiting. It is a blocking helper and should not be used from
        real-time or callback threads.
        """
        # If no motion_done attribute, assume completed
        if not hasattr(self.controller, "motion_done") or self.controller.motion_done is None:
            return MotionResultCodes.MOTION_SUCCESS.value
        elif self.controller.motion_done:
            return self.controller.motion_result

        start_time = time()

        # Loop until motion completes or timeout expires
        while not self.controller.motion_done:
            if timeout is not None and (time() - start_time) >= timeout:
                return MotionResultCodes.NO_RESPONSE.value  # Timed out
            sleep(self.tsamp)
            self.Update()

        return self.controller.motion_result  # Completed

    def GoTo_q(self, q: JointConfigurationType, qdot: Optional[JointVelocityType] = None, trq: Optional[JointTorqueType] = None, wait: Optional[float] = None, *, FT: Optional[WrenchType] = None, **kwargs: Any) -> int:
        """
        Command the robot to move to a joint configuration.

        Parameters
        ----------
        q : JointConfigurationType
            Desired joint positions (nj,) in radians.
        qdot : JointVelocityType, optional
            Desired joint velocities (nj,) in rad/s. None uses zeros.
        trq : JointTorqueType, optional
            Desired joint torques (nj,) in N m. None uses zeros.
        wait : float, optional
            Synchronization period in seconds. None uses ``self.tsamp``.
        FT : WrenchType, optional
            Cartesian wrench (6,) in robot-base axes, only supported by
            controllers with a joint-position-plus-wrench command. None sends
            zero wrench through such controllers.
        **kwargs : Any
            Extra options forwarded to joint-position-plus-wrench controllers.

        Returns
        -------
        int
            Motion result code.

        Notes
        -----
        If the active controller does not implement direct joint commands, the
        method falls back to a two-point joint trajectory.

        Raises
        ------
        NotImplementedError
            If the active controller does not implement the requested command.
        """
        qdot = np.zeros(self.nj) if qdot is None else vector(qdot, dim=self.nj)
        trq = np.zeros(self.nj) if trq is None else vector(trq, dim=self.nj)
        supports_ft = bool(getattr(self.controller, "_supports_wrench_joint_command", False))
        if FT is not None:
            FT = np.asarray(vector(FT, dim=6), dtype=float)
            if not np.all(np.isfinite(FT)):
                raise ValueError("FT must contain six finite values")
            if not supports_ft:
                raise ValueError("FT is supported only by a joint-position-plus-wrench controller")
        wait = self.tsamp if wait is None else wait

        self._synchro_control(wait)
        if hasattr(self.controller, "GoTo_q"):
            if supports_ft:
                res = self.controller.GoTo_q(q, qdot, trq, wait, FT=FT, **kwargs)
            else:
                res = self.controller.GoTo_q(q, qdot, trq, wait)
        elif hasattr(self.controller, "GoTo_qtraj"):
            if FT is not None:
                raise ValueError("Joint trajectory controller cannot accept FT")
            # Two points are needed. We use last commanded q ar first point
            qq = np.vstack((self._actual.q, q))
            qqdot = np.vstack((qdot, 0 * qdot))
            time = np.hstack((0, wait))
            res = self.controller.GoTo_qtraj(qq, qqdot, np.zeros(q.shape), time)
        else:
            raise NotImplementedError("GoTo_q method not implemented for the current controller")
        if res == 0:
            self._command.q = q
            self._command.qdot = qdot if qdot is not None else np.zeros(self.nj)
            x, J = self.Kinmodel(q)
            self._command.x = x
            self._command.v = J @ self._command.qdot
            if supports_ft:
                self._command.FT = np.zeros(6) if FT is None else FT.copy()
        self.Update()
        return res

    def GoTo_qtraj(self, q: JointPathType, qdot: JointPathType, qddot: JointPathType, time: TimesType) -> int:
        """
        Command the robot to follow a joint trajectory.

        Parameters
        ----------
        q : JointPathType
            Desired joint positions for the trajectory (n, nj), where n is the number of trajectory points.
        qdot : JointPathType
            Desired joint velocities for the trajectory (n, nj), where n is the number of trajectory points.
        qddot : JointPathType
            Desired joint accelerations for the trajectory (n, nj), in rad/s^2;
            handling depends on the active controller.
        time : TimesType
            Times from trajectory start in seconds, shape (n,).

        Returns
        -------
        int
            Controller status code (0 for success).

        Notes
        -----
        On success, the final trajectory point is copied into the RobotBlockSet
        command state.

        Raises
        ------
        NotImplementedError
            If the active controller does not implement the requested command.
        """
        if hasattr(self.controller, "GoTo_qtraj"):
            _stat = self.controller.GoTo_qtraj(q, qdot, qddot, time)
            if _stat == 0:
                self._command.q = q[-1]
                self._command.qdot = np.zeros(self.nj)
                x = self.Kinmodel(self._command.q)[0]
                self._command.x = x
                self._command.v = np.zeros(6)

            return _stat
        else:
            raise NotImplementedError("GoTo_qtraj_pub method not implemented for the current controller")

    def ApplyFT(self, FT: WrenchType, task_space: Optional[str] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """Apply a wrench at the current TCP pose with zero commanded velocity.

        task_space selects World, Robot, or TCP/Tool axes; omitted uses the
        robot's default task space. The wrench acts at the controlled origin.
        TCP orientation is sampled once per call. wait defaults to tsamp;
        it is not a force duration. kwargs (e.g. Kp/Kr) are passed to GoTo_X.
        """
        FT = np.asarray(vector(FT, dim=6), dtype=float)
        if not np.all(np.isfinite(FT)):
            raise ValueError("FT must contain 6 finite values")
        task_space = self._default.TaskSpace if task_space is None else task_space
        if not any(check_option(task_space, frame) for frame in ("World", "Robot", "TCP", "Tool")):
            raise ValueError("task_space must be 'World', 'Robot', or 'TCP'/'Tool'")
        x = self.GetPose(out="x", task_space="Robot", kinematics="Robot", state="Actual", refresh=True)
        if check_option(task_space, "World"):
            FT = self.WorldToBase(FT, typ="Wrench")
        elif check_option(task_space, "TCP") or check_option(task_space, "Tool"):
            FT = frame2world(FT, map_pose(x=x, out="R"), typ="Wrench")
        if bool(getattr(self.controller, "_supports_wrench_joint_command", False)):
            return self.GoTo_q(self.q_ref, wait=wait, FT=FT, **kwargs)
        return self.GoTo_X(x, np.zeros(6), FT, self.tsamp if wait is None else wait, **kwargs)

    def GoTo_X(self, x: Pose3DType, v: Optional[Velocity3DType] = None, FT: Optional[WrenchType] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """
        Command the robot in Cartesian space.

        Parameters
        ----------
        x : Pose3DType
            Desired end-effector pose.
        v : Velocity3DType, optional
            Cartesian twist (6,). Defaults to a zero velocity vector.
        FT : WrenchType, optional
            Cartesian force/torque (6,). Defaults to a zero wrench vector.
        wait : float, optional
            Synchronization interval; defaults to self.tsamp.
        **kwargs : Any
            Additional controller-specific keyword arguments.

        Returns
        -------
        int
            Motion result code.

        Notes
        -----
        Successful commands update the RobotBlockSet Cartesian command state.

        Raises
        ------
        NotImplementedError
            If the active controller does not implement the requested command.
        """
        v = np.zeros(6) if v is None else vector(v, dim=6)
        FT = np.zeros(6) if FT is None else vector(FT, dim=6)
        wait = self.tsamp if wait is None else wait

        if hasattr(self.controller, "GoTo_X"):
            if not isvector(x, dim=7):
                raise Exception("%s: GoTo_x: NAN x value" % self.Name)

            res = self.controller.GoTo_X(x, v, FT, wait, **kwargs)
            if res == MotionResultCodes.MOTION_SUCCESS.value:
                self._command.x = x.copy()
                self._command.v = v.copy()
                self._command.FT = FT.copy()
            
            self.Update()
            #self._command.q = self._actual.q  # Keep current joint state as target
            #self._command.qdot = np.zeros(self.nj)  # Clear joint velocity command
            self._synchro_control(wait)
            return res
        else:
            raise NotImplementedError("GoTo_X method not implemented for the current controller")

    def GetCartesianCompliance(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (Kp, Kr, R, D) from the active controller.

        Raises NotImplementedError if the controller has no compliance getter.
        """
        if hasattr(self.controller, "GetCartesianCompliance"):
            return self.controller.GetCartesianCompliance()
        raise NotImplementedError("Cartesian compliance not implemented for the current controller")

    def SetCartesianCompliance(
        self,
        Kp: Optional[ArrayLike] = None,
        Kr: Optional[ArrayLike] = None,
        R: Optional[ArrayLike] = None,
        D: Optional[float] = None,
        hold_pose: bool = True,
    ) -> int:
        """Update impedance parameters through the active controller.

        Parameters
        ----------
        Kp, Kr : ArrayLike, optional
            Three translational (N/m) and rotational (N m/rad) stiffness gains.
            None leaves the corresponding controller setting unchanged.
        R : ArrayLike, optional
            Stiffness-frame rotation matrix, shape (3, 3).
        D : float, optional
            Controller damping scaling factor.
        hold_pose : bool, optional
            Request a hold command at the current pose after the update.

        Returns
        -------
        int
            Controller motion result code.

        Raises
        ------
        NotImplementedError
            If the active controller has no SetCartesianCompliance method.
        """
        if hasattr(self.controller, "SetCartesianCompliance"):
            return self.controller.SetCartesianCompliance(Kp=Kp, Kr=Kr, R=R, D=D, hold_pose=hold_pose)
        raise NotImplementedError("Cartesian compliance not implemented for the current controller")

    def GetCartesianStiffness(self) -> tuple[np.ndarray, np.ndarray]:
        """Return translational and rotational stiffness vectors in N/m and N m/rad.

        Raises NotImplementedError if the controller has no stiffness getter.
        """
        if hasattr(self.controller, "GetCartesianStiffness"):
            return self.controller.GetCartesianStiffness()
        raise NotImplementedError("Cartesian stiffness not implemented for the current controller")

    def SetCartesianStiffness(self, stiffness: float | ArrayLike | None, hold_pose: bool = True, **kwargs: Any) -> int:
        """Update Cartesian stiffness through the active controller.

        Additional keyword arguments are forwarded to the controller
        (for example ``R`` and ``D`` for Cartesian impedance controllers).
        """
        if hasattr(self.controller, "SetCartesianStiffness"):
            return self.controller.SetCartesianStiffness(stiffness=stiffness, hold_pose=hold_pose, **kwargs)
        raise NotImplementedError("Cartesian stiffness not implemented for the current controller")

    def GetCartesianDamping(self) -> float:
        """Return the controller damping scaling factor.

        Raises NotImplementedError if the controller has no damping getter.
        """
        if hasattr(self.controller, "GetCartesianDamping"):
            return self.controller.GetCartesianDamping()
        raise NotImplementedError("Cartesian damping not implemented for the current controller")

    def SetCartesianDamping(self, D: Optional[float] = None, hold_pose: bool = True) -> int:
        """Update Cartesian damping through the active controller."""
        if hasattr(self.controller, "SetCartesianDamping"):
            return self.controller.SetCartesianDamping(D=D, hold_pose=hold_pose)
        raise NotImplementedError("Cartesian damping not implemented for the current controller")

    def SetCartesianSoft(self, stiffness: float | ArrayLike, hold_pose: bool = True) -> int:
        """Scale Cartesian compliance through the active controller."""
        if hasattr(self.controller, "SetCartesianSoft"):
            return self.controller.SetCartesianSoft(stiffness, hold_pose=hold_pose)
        raise NotImplementedError("Cartesian softness not implemented for the current controller")

    def SetCartesianStiff(self, hold_pose: bool = True) -> int:
        """Set Cartesian stiffness to the active controller's stiff defaults."""
        if hasattr(self.controller, "SetCartesianStiff"):
            return self.controller.SetCartesianStiff(hold_pose=hold_pose)
        return self.SetCartesianSoft(1.0, hold_pose=hold_pose)

    def SetCartesianCompliant(self, hold_pose: bool = True) -> int:
        """Set Cartesian stiffness to compliant mode on the active controller."""
        if hasattr(self.controller, "SetCartesianCompliant"):
            return self.controller.SetCartesianCompliant(hold_pose=hold_pose)
        return self.SetCartesianSoft(0.0, hold_pose=hold_pose)

    @staticmethod
    def MotionResultStr(code: int) -> str:
        """
        Convert a motion result code to a human-readable description.

        Parameters
        ----------
        code : int
            The  `result code` value.

        Returns
        -------
        str
            A human-readable result code string.
        """
        # Handle success case
        if code == 0:
            return "Trajectory execution successful"

        if code < 0:
            _msg = JointTrajectoryControllerInterface.FollowJointTrajectory_error_str(code)
        else:
            _msg = robot.MotionResultStr(code)

        return _msg