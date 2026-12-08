"""ROS 2 controller lifecycle, trajectory, impedance, and LBR command interfaces.

``controller_manager_helper`` manages controller and hardware lifecycle services.
``RosControllerInterface`` binds command interfaces to a robot and its ROS node.
Concrete interfaces publish joint positions, trajectories, Cartesian impedance,
or LBR position, torque, wrench, and twist commands. Trajectories also support
FollowJointTrajectory actions with asynchronous feedback and cancellation.

Requires rclpy and the standard ROS 2 control messages. Cartesian impedance
requires compliant_controllers_msgs; LBR command messages are imported when the
corresponding interface is activated. Blocking service operations require a
spinning node and must be called outside its executor callbacks.

Copyright (c) 2024- Jozef Stefan Institute

Authors: Leon Zlajpah, Mihael Simonic."""

from __future__ import annotations

# pyright: reportMissingImports=false

from abc import abstractmethod
import os
from typing import Optional, Iterable, List, Any

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.task import Future
    from rclpy.action import ActionClient
except Exception as e:
    raise RuntimeError("ROS2 rclpy not installed.\nYou can install rclpy with commands:\n   sudo apt update\nsudo apt install ros-<ros-distro>-rclpy") from None

try:
    from builtin_interfaces.msg import Duration
    from controller_manager_msgs.srv import ListControllers, SwitchController, LoadController, UnloadController, ConfigureController, SetHardwareComponentState, ListHardwareComponents
    from controller_manager_msgs.msg import ControllerState, HardwareComponentState
    from control_msgs.action import FollowJointTrajectory
    from action_msgs.msg import GoalStatus
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from lifecycle_msgs.msg import State
except Exception as e:
    raise RuntimeError("Problems with importin ROS2 messages. Check if all are installed.") from None

from robotblockset.tools import rbs_object, matrix, vector, isvector, ismatrix, isscalar, rbs_type
from robotblockset.robots import robot, MotionResultCodes, CommandModeCodes
from robotblockset.rbs_typing import ArrayLike, JointConfigurationType, JointPathType, JointVelocityType, Pose3DType, TimesType, Velocity3DType, WrenchType, JointTorqueType

import numpy as np
from time import monotonic, sleep

try:
    from compliant_controllers_msgs.msg import CartesianCommand
except ImportError:
    CartesianCommand = None


try:
    from compliant_controllers_msgs.srv import SetPayload as CompliantSetPayload
except ImportError:
    CompliantSetPayload = None


class controller_manager_helper:
    """
    Helper for ROS 2 controller-manager lifecycle operations.

    High-level lifecycle transitions:
        load(name)       -> ensure controller plugin instance exists (UNCONFIGURED)
        configure(name)  -> UNCONFIGURED -> INACTIVE
        activate(name)   -> INACTIVE -> ACTIVE (via switch_controllers)
        deactivate(name) -> ACTIVE -> INACTIVE
        unload(name)     -> remove controller instance (must not be ACTIVE)

    Legacy wrappers:
      load_controller(name) -> load + configure
      start_controller(name) -> activate
      stop_controller(name) -> deactivate
      switch_controllers(start, stop) -> activate/deactivate

    Utilities:
        list_controllers(), get_state(name), is_active(name)

    Attributes
    ----------
    cm_name : str
        Name of the controller-manager namespace.
    list_client : Any
        Service client for listing controllers.
    switch_client : Any
        Service client for switching controllers.
    load_client : Any
        Service client for loading controllers.
    unload_client : Any
        Service client for unloading controllers.
    configure_client : Any
        Service client for configuring controllers.
    """

    def __init__(self, node: Node, namespace: str = "", controller_manager_name: Optional[str] = "controller_manager") -> None:
        """
        Initialize the controller-manager helper.

        Parameters
        ----------
        node : Node
            The ROS 2 node used to create service clients. The caller is
            responsible for spinning this node.
        namespace : str, optional
            Namespace for the controller manager.
        controller_manager_name : str, optional
            Name of the ROS 2 controller manager.
        """
        self._node = node
        if namespace is None or namespace == "":
            self._namespace = ""
        else:
            self._namespace = "/" + str(namespace).strip("/")

        self.cm_name = f"{self._namespace}/{str(controller_manager_name).strip('/')}"
        self._ros_distro = os.environ.get("ROS_DISTRO", "unknown")
        # Core service clients
        self.list_client = self._node.create_client(ListControllers, f"{self.cm_name}/list_controllers")
        self.switch_client = self._node.create_client(SwitchController, f"{self.cm_name}/switch_controller")
        self.load_client = self._node.create_client(LoadController, f"{self.cm_name}/load_controller")
        self.unload_client = self._node.create_client(UnloadController, f"{self.cm_name}/unload_controller")
        self.configure_client = self._node.create_client(ConfigureController, f"{self.cm_name}/configure_controller")
        self.list_hardware_client = self._node.create_client(ListHardwareComponents, f"{self.cm_name}/list_hardware_components")
        self.set_hardware_state_client = self._node.create_client(SetHardwareComponentState, f"{self.cm_name}/set_hardware_component_state")

        self._node.get_logger().info("Waiting for controller_manager lifecycle services ...")
        for c in [self.list_client, self.switch_client, self.load_client, self.unload_client, self.configure_client, self.list_hardware_client, self.set_hardware_state_client]:
            c.wait_for_service()
        self._node.get_logger().info("Lifecycle helper connected.")

    def _set_switch_controller_lists(self, req: SwitchController.Request, start_list: Iterable[str], stop_list: Iterable[str]) -> None:
        """
        Set switch request controller lists with ROS distro API compatibility.

        Newer distros (e.g. Humble+) use activate/deactivate fields, while
        legacy distros use start/stop fields.
        """
        start_list = list(start_list)
        stop_list = list(stop_list)

        has_new = hasattr(req, "activate_controllers") and hasattr(req, "deactivate_controllers")
        has_old = hasattr(req, "start_controllers") and hasattr(req, "stop_controllers")

        if has_new:
            req.activate_controllers = start_list
            req.deactivate_controllers = stop_list
            return
        if has_old:
            req.start_controllers = start_list
            req.stop_controllers = stop_list
            return

        raise AttributeError(f"SwitchController request has no supported controller-list fields for ROS distro '{self._ros_distro}'")

    # ----------------------------- Query utilities -----------------------------
    def list_controllers(self) -> List[ControllerState]:
        """
        Query the controller_manager for all available controllers.

        Returns
        -------
        list of controller_manager_msgs.msg.ControllerState
            A list of controller state objects. If the service call fails,
            an empty list is returned and an error is logged.
        """
        req = ListControllers.Request()
        result = self.list_client.call(req)
        if result is not None:
            return result.controller
        self._node.get_logger().error("Failed to list controllers")
        return []

    def get_state(self, name: str) -> Optional[str]:
        """
        Get the lifecycle state of a specific controller.

        Parameters
        ----------
        name : str
            Name of the controller.

        Returns
        -------
        str or None
            The controller state string (e.g. ``"active"``, ``"inactive"``),
            or ``None`` if the controller is not found.
        """
        for c in self.list_controllers():
            if c.name == name:
                return c.state
        return None

    def is_active(self, name: str) -> bool:
        """
        Check whether a controller is in the ``"active"`` state.

        Parameters
        ----------
        name : str
            Name of the controller.

        Returns
        -------
        bool
            ``True`` if the controller exists and is active, otherwise ``False``.
        """
        return self.get_state(name) == "active"

    def _wait_for_state(self, name: str, states: Iterable[Optional[str]], timeout: float = 2.0, period: float = 0.05) -> Optional[str]:
        """
        Wait briefly for controller-manager state to match one of ``states``.

        ROS 2 controller-manager lifecycle service replies can be visible before
        ``list_controllers`` has settled, and some managers may complete the
        requested transition even when the immediate response is not successful
        from the client's point of view.  The helper methods are intentionally
        idempotent, so confirming the eventual state avoids spurious first-call
        failures during strategy switches.
        """
        states = set(states)
        deadline = monotonic() + timeout
        while True:
            state = self.get_state(name)
            if state in states:
                return state
            if monotonic() >= deadline:
                return state
            sleep(period)

    # ----------------------------- Lifecycle ops -----------------------------
    def load(self, name: str) -> bool:
        """
        Load a controller by name.

        This requests that the controller_manager loads the specified controller
        plugin so that it can be configured and activated later.

        Parameters
        ----------
        name : str
            Name of the controller to load.

        Returns
        -------
        bool
            ``True`` if the controller is already loaded or was loaded successfully,
            ``False`` if the load request failed.
        """
        state = self.get_state(name)
        if state is not None:
            return True  # already loaded

        req = LoadController.Request()
        req.name = name
        result = self.load_client.call(req)
        ok = bool(result and result.ok)
        state = self._wait_for_state(name, states=["unconfigured", "inactive", "active"])
        if state is not None:
            return True
        if not ok:
            self._node.get_logger().error(f"Load failed: {name}")
        return ok

    def configure(self, name: str) -> bool:
        """
        Configure a controller, loading it first if necessary.

        Parameters
        ----------
        name : str
            Name of the controller to configure.

        Returns
        -------
        bool
            ``True`` if the controller is already configured (``"inactive"`` or
            ``"active"``) or was configured successfully, otherwise ``False``.
        """
        state = self.get_state(name)
        if state is None:
            if not self.load(name):
                return False
            state = self.get_state(name)
        if state in ["inactive", "active"]:
            return True  # already configured
        req = ConfigureController.Request()
        req.name = name
        result = self.configure_client.call(req)
        ok = bool(result and result.ok)
        state = self._wait_for_state(name, states=["inactive", "active"])
        if state in ["inactive", "active"]:
            return True
        if not ok:
            self._node.get_logger().error(f"Configure failed: {name}")
        return False

    def activate(self, name: str) -> bool:
        """
        Activate a controller.

        Ensures the controller is loaded and configured, then requests the
        controller_manager to start (activate) it.

        Parameters
        ----------
        name : str
            Name of the controller to activate.

        Returns
        -------
        bool
            ``True`` if the controller is already active or was activated successfully,
            ``False`` otherwise.
        """
        if self.is_active(name):
            return True
        if not self.configure(name):
            return False
        req = SwitchController.Request()
        self._set_switch_controller_lists(req, start_list=[name], stop_list=[])
        req.strictness = SwitchController.Request.STRICT
        req.start_asap = False
        req.activate_asap = True
        req.timeout = Duration(sec=5)
        result = self.switch_client.call(req)
        ok = bool(result and result.ok)
        if self._wait_for_state(name, states=["active"]) == "active":
            return True
        if not ok:
            self._node.get_logger().error(f"Activate failed: {name}")
        return False

    def deactivate(self, name: str) -> bool:
        """
        Deactivate (stop) a controller.

        Parameters
        ----------
        name : str
            Name of the controller to deactivate.

        Returns
        -------
        bool
            ``True`` if the controller is already not active or was deactivated successfully,
            ``False`` otherwise.
        """
        if self.get_state(name) != "active":
            return True  # already not active
        req = SwitchController.Request()
        self._set_switch_controller_lists(req, start_list=[], stop_list=[name])
        req.strictness = SwitchController.Request.STRICT
        req.start_asap = False
        req.activate_asap = False
        req.timeout = Duration(sec=5)
        result = self.switch_client.call(req)
        ok = bool(result and result.ok)
        if self._wait_for_state(name, states=["inactive", "unconfigured", None]) in ["inactive", "unconfigured", None]:
            return True
        if not ok:
            self._node.get_logger().error(f"Deactivate failed: {name}")
        return False

    def unload(self, name: str) -> bool:
        """
        Unload a controller.

        The controller must not be active when unloading. If it is active,
        this function first attempts to deactivate it.

        Parameters
        ----------
        name : str
            Name of the controller to unload.

        Returns
        -------
        bool
            ``True`` if the controller is already absent or was unloaded successfully,
            ``False`` if deactivation or unload failed.
        """
        # Must be inactive to unload
        state = self.get_state(name)
        if state is None:
            return True  # already gone
        if state == "active" and not self.deactivate(name):
            return False
        req = UnloadController.Request()
        req.name = name
        result = self.unload_client.call(req)
        ok = bool(result and result.ok)
        if not ok:
            self._node.get_logger().error(f"Unload failed: {name}")
        return ok

    # Backward compatibility wrappers
    def start_controller(self, name: str) -> bool:
        """
        Backwards-compatible wrapper to start (activate) a controller.

        Parameters
        ----------
        name : str
            Name of the controller to start.

        Returns
        -------
        bool
            ``True`` if activation succeeded or the controller is already active,
            ``False`` otherwise.
        """
        return self.activate(name)

    def load_controller(self, name: str) -> bool:
        """
        Backwards-compatible wrapper to load and configure a controller.

        Parameters
        ----------
        name : str
            Name of the controller to load and configure.

        Returns
        -------
        bool
            ``True`` if the controller is loaded and configured, ``False`` otherwise.
        """
        return self.load(name) and self.configure(name)

    def stop_controller(self, name: str) -> bool:
        """
        Backwards-compatible wrapper to stop (deactivate) a controller.

        Parameters
        ----------
        name : str
            Name of the controller to stop.

        Returns
        -------
        bool
            ``True`` if the controller is not active or was deactivated successfully,
            ``False`` otherwise.
        """
        return self.deactivate(name)

    def switch_controllers(self, start_list: Iterable[str], stop_list: Iterable[str]) -> bool:
        """
        Switch sets of controllers in a single operation.

        Parameters
        ----------
        start_list : Iterable[str]
            Names of controllers to activate.
        stop_list : Iterable[str]
            Names of controllers to deactivate.

        Returns
        -------
        bool
            ``True`` if the switch request succeeded, ``False`` otherwise.
        """
        start_list = list(start_list)
        stop_list = list(stop_list)
        req = SwitchController.Request()
        self._set_switch_controller_lists(req, start_list=start_list, stop_list=stop_list)
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.start_asap = False
        req.activate_asap = True
        req.timeout = Duration(sec=5)
        result = self.switch_client.call(req)
        ok = bool(result and result.ok)
        if start_list or stop_list:
            deadline = monotonic() + 2.0
            while True:
                controllers = {c.name: c.state for c in self.list_controllers()}
                started = all(controllers.get(name) == "active" for name in start_list)
                stopped = all(controllers.get(name) != "active" for name in stop_list)
                if started and stopped:
                    return True
                if monotonic() >= deadline:
                    break
                sleep(0.05)
        return ok

    def get_active_controller(self, controller_names: Optional[Iterable[str]] = None) -> Optional[str]:
        """
        Get the name of the first active controller from a candidate list.

        Parameters
        ----------
        controller_names : Iterable[str], optional
            Iterable of controller names to check. If ``None``, all known controllers
            are considered.

        Returns
        -------
        str or None
            Name of the first active controller from the list, or ``None`` if none
            of them are active.
        """
        # Use provided list of controller names or call list_controllers() to get all controllers
        if controller_names is None:
            controller_names = [c.name for c in self.list_controllers()]

        # Get the full list of controllers
        controllers = self.list_controllers()

        # Check for active controller in the provided list of names
        for c in controllers:
            if c.name in controller_names and c.state == "active":
                return c.name  # Return the name of the first active controller

        # If no active controller is found in the provided list, return None
        return None

    # ----------------------------- Hardware lifecycle ops ----

    def list_hardware_components(self) -> List[HardwareComponentState]:
        """
        Query the controller_manager for all hardware components.

        Returns
        -------
        list of HardwareComponentState
            A list of hardware component state objects. If the service call fails,
            an empty list is returned and an error is logged.
        """
        req = ListHardwareComponents.Request()
        result = self.list_hardware_client.call(req)
        if result is not None:
            return result.component
        self._node.get_logger().error("Failed to list hardware components")
        return []

    def get_hardware_state(self, name: str) -> Optional[str]:
        """
        Get the lifecycle state of a specific hardware component.

        Parameters
        ----------
        name : str
            Name of the hardware component.

        Returns
        -------
        str or None
            The hardware component state string (e.g. ``"unconfigured"``, ``"inactive"``, ``"active"``),
            or ``None`` if the hardware component is not found.
        """
        for h in self.list_hardware_components():
            if h.name == name:
                # In ROS 2 Humble this is a lifecycle State message; normalize to label.
                state = h.state
                if hasattr(state, "label"):
                    return state.label
                if isinstance(state, str):
                    return state
                return str(state)
        return None

    def configure_hardware(self, name: str) -> bool:
        """
        Configure a hardware component (unconfigured -> inactive).

        Parameters
        ----------
        name : str
            Name of the hardware component to configure.

        Returns
        -------
        bool
            ``True`` if the hardware component is already configured or was configured successfully,
            ``False`` otherwise.
        """
        state = self.get_hardware_state(name)
        if state in ["inactive", "active"]:
            return True  # already configured

        req = SetHardwareComponentState.Request()
        req.name = name
        req.target_state.id = State.PRIMARY_STATE_INACTIVE  # transition from unconfigured to inactive
        result = self.set_hardware_state_client.call(req)
        ok = bool(result and result.ok)

        # Wait for state to settle
        state = self._wait_for_hardware_state(name, states=["inactive", "active"], timeout=2.0)
        if state in ["inactive", "active"]:
            return True
        if not ok:
            self._node.get_logger().error(f"Configure hardware failed: {name}")
        return False

    def activate_hardware(self, name: str) -> bool:
        """
        Activate a hardware component (inactive -> active).

        Parameters
        ----------
        name : str
            Name of the hardware component to activate.

        Returns
        -------
        bool
            ``True`` if the hardware component is already active or was activated successfully,
            ``False`` otherwise.
        """
        state = self.get_hardware_state(name)
        if state == "active":
            return True  # already active

        if state == "unconfigured":
            if not self.configure_hardware(name):
                return False

        req = SetHardwareComponentState.Request()
        req.name = name
        req.target_state.id = State.PRIMARY_STATE_ACTIVE
        result = self.set_hardware_state_client.call(req)
        ok = bool(result and result.ok)

        # Wait for state to settle
        state = self._wait_for_hardware_state(name, states=["active"], timeout=2.0)
        if state == "active":
            return True
        if not ok:
            self._node.get_logger().error(f"Activate hardware failed: {name}")
        return False

    def deactivate_hardware(self, name: str) -> bool:
        """
        Deactivate a hardware component (active -> inactive).

        Parameters
        ----------
        name : str
            Name of the hardware component to deactivate.

        Returns
        -------
        bool
            ``True`` if the hardware component is already not active or was deactivated successfully,
            ``False`` otherwise.
        """
        state = self.get_hardware_state(name)
        if state != "active":
            return True  # already not active

        req = SetHardwareComponentState.Request()
        req.name = name
        req.target_state.id = State.PRIMARY_STATE_INACTIVE
        result = self.set_hardware_state_client.call(req)
        ok = bool(result and result.ok)
        if not ok:
            self._node.get_logger().error(f"Deactivate hardware failed: {name}")
        return ok

    def _wait_for_hardware_state(self, name: str, states: Iterable[Optional[str]], timeout: float = 2.0, period: float = 0.05) -> Optional[str]:
        """
        Wait briefly for hardware component state to match one of ``states``.
        """
        states = set(states)
        deadline = monotonic() + timeout
        while True:
            state = self.get_hardware_state(name)
            if state in states:
                return state
            if monotonic() >= deadline:
                return state
            sleep(period)

    def _shutdown(self) -> None:
        """
        Gracefully destroy the service clients owned by this helper.

        The underlying node is owned by the caller and is not destroyed here.

        Returns
        -------
        None
        """
        # Destroy service clients only; the node is owned by the caller.
        for attr in [
            "list_client",
            "switch_client",
            "load_client",
            "unload_client",
            "configure_client",
        ]:
            if hasattr(self, attr):
                try:
                    client = getattr(self, attr)
                    if client is not None:
                        client.destroy()
                except Exception:
                    pass


# Controllers
class RosControllerInterface(rbs_object):
    """
    Generic interface for a ROS2-based controller.

    This class defines a skeleton for ROS2 controller interfaces used within
    Robotics Behavior Specification (RBS) systems. Derived classes must implement
    the `_init_ros_interfaces` method to create all ROS-specific communication
    elements such as publishers, subscribers, actions, or services.

    Attributes
    ----------
    motion_result : int | None
        Last motion result code reported by the controller interface.
    motion_done : bool | None
        Completion flag for the active motion command.
    _robot : robot
        RobotBlockSet robot instance bound during activation.
    _node : Node
        ROS 2 node used to create communication entities.
    """

    def __init__(self, **kwargs: Any) -> None:
        """
        Initialize a `RosControllerInterface` instance.

        Notes
        -----
        - This method only initializes the `rbs_object` base class.
        - ROS interfaces are initialized later via `Activate()`.
        """
        rbs_object.__init__(self)
        self.motion_result = None
        self.motion_done = None

    def Activate(self, robot: robot, node: Node) -> None:
        """
        Activate the controller using the specified robot and ROS node.

        This method initializes the controller with data from the robot, registers
        ROS interfaces, and marks the controller as active.

        Parameters
        ----------
        robot : robot
            The robot instance providing joint and state data.
        node : Node
            The ROS2 node used to create publishers, subscribers, or action clients.

        Returns
        -------
        None

        Notes
        -----
        - This method should be called before issuing any control commands.
        - Derived classes typically call `_init_ros_interfaces()` to build ROS2 entities.
        """
        self._robot = robot
        self._node = node
        self.nj = robot.nj
        self._init_ros_interfaces()
        self._registered = True
        self._last_control_time = robot._last_control_time
        self._node.get_logger().info(f"Activated {self.__class__.__name__} ('{self._ros_plugin_name}')")

    # Verbosity level is proxied to the robot so changes propagate automatically after Activate()
    # integers are immutable so setting self._verbose = robot._verbose won't keep them in sync
    @property
    def _verbose(self) -> int:
        """Return the effective verbosity level, proxied from the active robot when available."""
        if hasattr(self, "_robot") and self._robot is not None:
            return getattr(self._robot, "_verbose", 1)
        return getattr(self, "__local_verbose", 1)

    @_verbose.setter
    def _verbose(self, value: int) -> None:
        """Set the effective verbosity level on the robot or locally before activation."""
        if hasattr(self, "_robot") and self._robot is not None:
            self._robot._verbose = value
        else:
            self.__local_verbose = value

    @abstractmethod
    def _init_ros_interfaces(self) -> None:
        """
        Initialize ROS2 communication interfaces.

        This method must be implemented by derived classes to set up all ROS
        interfaces needed by the controller, such as:
        - publishers
        - subscribers
        - action clients
        - service clients

        Returns
        -------
        None

        Raises
        ------
        NotImplementedError
            If not implemented by the subclass.
        """
        pass


class CsfCartesianImpedanceControllerInterface(RosControllerInterface):
    """
    Interface for a Cartesian impedance controller.

    Attributes
    ----------
    Kp : np.ndarray
        Cartesian translational stiffness vector.
    Kr : np.ndarray
        Cartesian rotational stiffness vector.
    R : np.ndarray
        Rotation matrix used to orient the translational stiffness frame.
    D : float
        Rotational damping scaling factor in [0, 2].
    """

    def __init__(
        self,
        robot: Optional[robot] = None,
        ros_plugin_name: str = "cartesian_impedance_controller",
        namespace: str = "",
        topic: str = "cartesian_command",
        Kp: ArrayLike = np.array([2000.0, 2000.0, 2000.0]),
        Kr: ArrayLike = np.array([30.0, 30.0, 30.0]),
        R: ArrayLike = np.eye(3),
        D: float = 2.0,
        reference_frame: str = "",
        target_frame: str = "",
    ) -> None:
        """
        Initialize the Cartesian impedance controller interface.

        Parameters
        ----------
        robot : robot, optional
            Reserved robot argument kept for compatibility.
        ros_plugin_name : str, optional
            Name of the ROS 2 controller plugin.
        namespace : str, optional
            Namespace used for the controller topics.
        topic : str, optional
            Cartesian command topic name.
        Kp : ArrayLike, optional
            Translational stiffness gains.
        Kr : ArrayLike, optional
            Rotational stiffness gains.
        R : ArrayLike, optional
            Rotation matrix of the translational stiffness frame.
        D : float, optional
            Rotational damping scaling factor in [0, 2].
        reference_frame : str, optional
            Coordinates used by pose, absolute twist, and feedforward wrench;
            written to header.frame_id (normally the robot base).
        target_frame : str, optional
            Frame whose desired pose/twist and applied wrench are specified.
            The wrapper converts it to its configured control_frame.
        """
        RosControllerInterface.__init__(self)

        if CartesianCommand is None:
            raise ImportError("compliant_controllers_msgs package not found. CsfCartesianImpedanceControllerInterface will not be available.")

        self._ros_plugin_name = ros_plugin_name
        self.Name = "CsfCartesianImpedanceControllerInterface"
        self._namespace = namespace
        self._topic = topic
        self.Kp = vector(Kp, dim=3)
        self.Kr = vector(Kr, dim=3)
        self.R = matrix(R, shape=(3, 3))
        self.D = float(D)
        self._default_Kp = vector(Kp, dim=3)
        self._default_Kr = vector(Kr, dim=3)
        self._default_R = matrix(R, shape=(3, 3))
        self._default_D = float(D)
        self.reference_frame = reference_frame
        self.target_frame = target_frame
        self._registered = False

    def SetPayload(self, mass: float, COM: ArrayLike = (0, 0, 0), inertia: Optional[ArrayLike] = None, frame_id: Optional[str] = None, *, stop_start: bool = False, apply_on_activation: bool = False, timeout: float = 5.0) -> int:
        """Set additional controller payload; return 0 on success, -1 on failure.

        CoM (metres) and symmetric CoM inertia use ``frame_id``,
        defaulting to this interface's target_frame. Mass is in kg. Omitted
        inertia is zero (gravity-only point mass); zero mass clears the payload.
        Normal requests retain controller alpha smoothing. ``stop_start=True``
        uses controller-manager deactivate/set/activate, with full compensation
        on activation. An initially inactive controller stays inactive. Failure
        after stopping leaves it stopped; no hardware lifecycle state is changed.
        ``apply_on_activation=True`` alone supports manual stop/start sequences.
        Requires a spinning ROS node; call outside its executor callbacks and
        without concurrent motion commands. timeout bounds service discovery and
        the payload response separately; controller-manager uses its own timeouts.
        """
        if not np.isscalar(mass) or not np.isfinite(mass) or mass < 0:
            raise ValueError("Payload mass must be finite and nonnegative")
        mass = float(mass)
        com = np.asarray(vector(COM, dim=3), dtype=float)
        tensor = np.zeros((3, 3)) if inertia is None else np.asarray(inertia, dtype=float)
        if tensor.shape != (3, 3) or not np.isfinite(tensor).all() or not np.isfinite(com).all():
            raise ValueError("Payload CoM must be finite and inertia must be a finite 3x3 matrix")
        if not np.allclose(tensor, tensor.T, rtol=0, atol=1e-12):
            raise ValueError("Payload inertia must be symmetric")
        moments = np.linalg.eigvalsh(tensor)
        tolerance = 1e-12 * max(1.0, float(np.max(np.abs(tensor))))
        if moments[0] < -tolerance or moments[2] > moments[0] + moments[1] + tolerance:
            raise ValueError("Payload inertia must be positive semidefinite and satisfy triangle inequalities")
        if mass == 0 and np.any(tensor != 0):
            raise ValueError("Zero payload mass requires zero inertia")
        frame_id = self.target_frame if frame_id is None else frame_id
        if not isinstance(frame_id, str) or (mass > 0 and not frame_id.strip()):
            raise ValueError("A positive payload requires an attached frame_id or target_frame")
        if not np.isscalar(timeout) or not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if CompliantSetPayload is None:
            self.ErrorMessage("SetPayload: source the updated compliant_controllers_msgs package")
            return -1
        request = CompliantSetPayload.Request()
        if not hasattr(request, "apply_on_activation"):
            self.ErrorMessage("SetPayload: rebuild/source compliant_controllers_msgs with apply_on_activation")
            return -1
        request.frame_id = frame_id
        request.inertia.m = mass
        request.inertia.com.x, request.inertia.com.y, request.inertia.com.z = map(float, com)
        request.inertia.ixx = float(tensor[0, 0])
        request.inertia.iyy = float(tensor[1, 1])
        request.inertia.izz = float(tensor[2, 2])
        request.inertia.ixy = float(tensor[0, 1])
        request.inertia.ixz = float(tensor[0, 2])
        request.inertia.iyz = float(tensor[1, 2])
        request.apply_on_activation = bool(stop_start or apply_on_activation)
        try:
            if not hasattr(self, "_payload_client"):
                namespace = str(self._namespace).strip("/")
                controller = str(self._ros_plugin_name).strip("/")
                service = "/" + "/".join(filter(None, (namespace, controller, "set_payload")))
                self._payload_client = self._node.create_client(CompliantSetPayload, service)
            if not self._payload_client.wait_for_service(timeout_sec=float(timeout)):
                self.ErrorMessage("SetPayload: controller payload service unavailable")
                return -1
            helper = None
            was_active = False
            if stop_start:
                helper = getattr(getattr(self, "_robot", None), "_control_helper", None)
                if helper is None:
                    self.ErrorMessage("SetPayload: stop_start requires the robot's controller-manager helper")
                    return -1
                state = helper.get_state(self._ros_plugin_name)
                if state not in ("active", "inactive"):
                    self.ErrorMessage(f"SetPayload: controller must be configured, got {state!r}")
                    return -1
                was_active = state == "active"
                if was_active and not helper.deactivate(self._ros_plugin_name):
                    self.ErrorMessage("SetPayload: controller deactivation failed")
                    return -1
                if helper.get_state(self._ros_plugin_name) != "inactive":
                    self.ErrorMessage("SetPayload: controller did not reach inactive state")
                    return -1
            future = self._payload_client.call_async(request)
            deadline = monotonic() + float(timeout)
            while not future.done() and rclpy.ok() and monotonic() < deadline:
                sleep(0.01)
            if not future.done():
                future.cancel()
                self.ErrorMessage("SetPayload: response timed out or ROS shut down; controller is not restarted")
                return -1
            response = future.result()
            if response is None or not response.success:
                reason = "no response" if response is None else response.message
                self.ErrorMessage(f"SetPayload: rejected: {reason}")
                return -1
            if was_active:
                # Align the Python motion reference with the pose held on restart.
                if self._robot.ResetCurrentTarget(do_move=False) != 0:
                    self.ErrorMessage("SetPayload: target reset failed; controller remains inactive")
                    return -1
                if not helper.activate(self._ros_plugin_name):
                    self.ErrorMessage("SetPayload: payload accepted but controller activation failed")
                    return -1
            return 0
        except Exception as error:
            self.ErrorMessage(f"SetPayload: {error}; automatic restart aborted")
            return -1

    def GetCsfCartesianCompliance(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return the active Cartesian impedance parameters."""
        return self.Kp, self.Kr, self.R, self.D

    def GetCartesianStiffness(self) -> tuple[np.ndarray, np.ndarray]:
        """Return translational and rotational Cartesian stiffness."""
        return self.Kp, self.Kr

    def GetCartesianDamping(self) -> float:
        """Return the Cartesian damping scaling factor."""
        return self.D

    def SetCartesianStiffness(self, stiffness: float | ArrayLike | None, hold_pose: bool = True, **kwargs: Any) -> int:
        """
        Update Cartesian stiffness.

        Parameters
        ----------
        stiffness : float | ArrayLike | None
            Scalar gain, two gains (translation, rotation), or six axis gains.
            Translation uses N/m and rotation uses N m/rad. With None, use
            Kp/Kr keyword vectors, retaining each omitted vector.
        hold_pose : bool, optional
            If True, hold the current pose after updating impedance parameters.
        R : ArrayLike, optional (as kwarg)
            Rotation matrix for the translational stiffness frame. If not given, keeps the current value.
        D : float, optional (as kwarg)
            Rotational damping scaling factor in [0, 2]. If not given, keeps the current value.
        **kwargs : Any
            R and D override the stiffness frame and damping. Kp and Kr are
            used only when stiffness is None.

        Returns
        -------
        int
            Motion result code.

        Notes
        -----
        If R or D are not provided, the current values are kept.
        """
        if stiffness is None:
            Kp, Kr = kwargs.get("Kp"), kwargs.get("Kr")
            Kp = vector(self.Kp if Kp is None else Kp, dim=3)
            Kr = vector(self.Kr if Kr is None else Kr, dim=3)
        elif isscalar(stiffness):
            Kp = np.full(3, float(stiffness))
            Kr = np.full(3, float(stiffness))
        elif isvector(stiffness, dim=2):
            Kp = np.full(3, float(stiffness[0]))
            Kr = np.full(3, float(stiffness[1]))
        else:
            Kp, Kr = np.split(vector(stiffness, dim=6), 2)
        Kp, Kr = np.asarray(Kp, dtype=float), np.asarray(Kr, dtype=float)
        R, D = kwargs.get("R"), kwargs.get("D")
        R_valid = np.asarray(self.R if R is None else matrix(R, shape=(3, 3)), dtype=float)
        if D is not None and not isscalar(D):
            raise ValueError("Damping 'D' is not scalar")
        D_valid = self.D if D is None else float(D)
        if D_valid < 0 or D_valid > 2:
            raise ValueError("Damping 'D' must be in range [0, 2]")
        self.Kp = Kp
        self.Kr = Kr
        self.R = R_valid
        self.D = D_valid
        if hold_pose and getattr(self, "_registered", False) and getattr(self, "_robot", None) is not None:
            x = getattr(self._robot, "x", None)
            if x is None:
                x = getattr(self._robot._command, "x", None)
            if x is not None:
                FT = np.zeros(6)
                self.GoTo_X(x, np.zeros(6), FT, 0.0, Kp=Kp, Kr=Kr, R=R_valid, D=D_valid)
        return MotionResultCodes.MOTION_SUCCESS.value

    def SetCartesianDamping(self, D: Optional[float] = None, hold_pose: bool = True) -> int:
        """Update Cartesian damping while preserving stiffness."""
        return self.SetCartesianStiffness(stiffness=np.hstack((self.Kp, self.Kr)), R=self.R, D=D, hold_pose=hold_pose)

    def SetCartesianSoft(self, stiffness: float | ArrayLike, hold_pose: bool = True) -> int:
        """Scale stiffness and rotational damping from the configured defaults.

        Parameters
        ----------
        stiffness : float | ArrayLike
            Scalar, three shared translation/rotation factors, or six separate
            axis factors. Values are clipped to [0, 1]. The maximum factor
            scales default rotational damping; the default stiffness frame is used.
        hold_pose : bool, optional
            Publish a zero-velocity, zero-wrench hold command when activated.

        Returns
        -------
        int
            MOTION_SUCCESS after updating the impedance parameters.
        """
        if isscalar(stiffness):
            fac_p = np.ones(3) * stiffness
            fac_r = fac_p
        elif isvector(stiffness, dim=3):
            fac_p = vector(stiffness, dim=3)
            fac_r = fac_p
        else:
            fac = vector(stiffness, dim=6)
            fac_p = fac[:3]
            fac_r = fac[3:]

        fac_p = np.clip(fac_p, 0.0, 1.0)
        fac_r = np.clip(fac_r, 0.0, 1.0)
        fac = float(np.max(np.hstack((fac_p, fac_r))))

        return self.SetCartesianStiffness(
            stiffness=np.hstack((self._default_Kp * fac_p, self._default_Kr * fac_r)),
            R=self._default_R,
            D=self._default_D * fac,
            hold_pose=hold_pose,
        )

    def _init_ros_interfaces(self) -> None:
        """Create ROS 2 publishers used by the Cartesian impedance controller."""
        self._cartesian_command_publisher = self._node.create_publisher(CartesianCommand, f"{self._namespace}/{str(self._topic).strip('/')}", 1)

    def _unregister_interface(self) -> None:
        """Destroy ROS 2 entities owned by the Cartesian impedance controller."""
        if hasattr(self, "_cartesian_command_publisher"):
            try:
                self._node.destroy_publisher(self._cartesian_command_publisher)
            except Exception:
                pass
            del self._cartesian_command_publisher
        if hasattr(self, "_payload_client"):
            try:
                self._node.destroy_client(self._payload_client)
            except Exception:
                pass
            del self._payload_client
        self._registered = False
        self._robot = None

    def GoTo_X(self, x: Pose3DType, v: Optional[Velocity3DType] = None, FT: Optional[WrenchType] = None, wait: Optional[float] = None, Kp: Optional[ArrayLike] = None, Kr: Optional[ArrayLike] = None, R: Optional[ArrayLike] = None, D: Optional[float] = None, **kwargs: Any) -> int:
        """
        Publish a Cartesian impedance command.

        Parameters
        ----------
        x : Pose3DType
            Desired task pose represented as position and quaternion.
        v : Velocity3DType, optional
            Cartesian twist (6,). Defaults to a zero velocity vector.
        FT : WrenchType, optional
            Cartesian force/torque (6,). Defaults to a zero wrench vector.
        wait : float, optional
            Accepted for API compatibility; this publisher does not wait.
            Defaults to the attached robot sample time when available.
        Kp : ArrayLike, optional
            Translational stiffness vector.
        Kr : ArrayLike, optional
            Rotational stiffness vector.
        R : ArrayLike, optional
            Rotation matrix of the translational stiffness frame.
        D : float, optional
            Rotational damping scaling factor in [0, 2].

        Returns
        -------
        int
            Motion result code.

        Notes
        -----
        The method updates the stored compliance parameters with the values
        used for the published command.
        """
        v = np.zeros(6) if v is None else vector(v, dim=6)
        FT = np.zeros(6) if FT is None else vector(FT, dim=6)
        wait = self._robot.tsamp if wait is None and self._robot is not None else wait


        Kp = np.asarray(vector(self.Kp if Kp is None else Kp, dim=3), dtype=float)
        Kr = np.asarray(vector(self.Kr if Kr is None else Kr, dim=3), dtype=float)
        R = np.asarray(self.R if R is None else matrix(R, shape=(3, 3)), dtype=float)
        if D is not None and not isscalar(D):
            raise ValueError("Damping 'D' is not scalar")
        D = self.D if D is None else float(D)
        if D < 0 or D > 2:
            raise ValueError("Damping 'D' must be in range [0, 2]")

        command_x = np.asarray(x, dtype=float)
        command_v = np.asarray(v, dtype=float)
        command_FT = np.asarray(FT, dtype=float)

        # Build CartesianCommand message
        cmd = CartesianCommand()
        cmd.header.stamp = self._node.get_clock().now().to_msg()
        cmd.header.frame_id = self.reference_frame
        cmd.target_frame = self.target_frame

        # Pose
        cmd.pose.position.x = command_x[0]
        cmd.pose.position.y = command_x[1]
        cmd.pose.position.z = command_x[2]
        cmd.pose.orientation.x = command_x[4]
        cmd.pose.orientation.y = command_x[5]
        cmd.pose.orientation.z = command_x[6]
        cmd.pose.orientation.w = command_x[3]

        # Twist
        cmd.velocity.linear.x = command_v[0]
        cmd.velocity.linear.y = command_v[1]
        cmd.velocity.linear.z = command_v[2]
        cmd.velocity.angular.x = command_v[3]
        cmd.velocity.angular.y = command_v[4]
        cmd.velocity.angular.z = command_v[5]

        # Feed-forward wrench
        cmd.wrench_ff.force.x = command_FT[0]
        cmd.wrench_ff.force.y = command_FT[1]
        cmd.wrench_ff.force.z = command_FT[2]
        cmd.wrench_ff.torque.x = command_FT[3]
        cmd.wrench_ff.torque.y = command_FT[4]
        cmd.wrench_ff.torque.z = command_FT[5]

        # Message definition distiinguishes desired interaction wrench from feed-forward,
        # but current controller implementation only supports feed-forward wrenches.
        cmd.wrench.force.x = 0.0
        cmd.wrench.force.y = 0.0
        cmd.wrench.force.z = 0.0
        cmd.wrench.torque.x = 0.0
        cmd.wrench.torque.y = 0.0
        cmd.wrench.torque.z = 0.0

        # Stiffness and damping
        trM = np.diag(Kp)
        rotM = np.diag(Kr)
        trK = R @ trM @ R.T
        rotK = rotM
        trD = R @ (2 * np.sqrt(trM)) @ R.T
        rotD = D * np.sqrt(rotM)

        # Check if any is NaN
        if np.isnan(trM).any() or np.isnan(rotM).any() or np.isnan(trK).any() or np.isnan(rotK).any() or np.isnan(trD).any() or np.isnan(rotD).any():
            raise Exception("%s: GoTo_x: trM or rotM or trK or rotK or trD or rotD - NaN error" % self.Name)

        cmd.stiffness_pos = trK.flatten(order="C").tolist()
        cmd.stiffness_ori = rotK.flatten(order="C").tolist()
        cmd.damping_pos = trD.flatten(order="C").tolist()
        cmd.damping_ori = rotD.flatten(order="C").tolist()

        # Keep configured values for next call
        self.Kp = Kp
        self.Kr = Kr
        self.R = R
        self.D = D

        # Publish command
        self._cartesian_command_publisher.publish(cmd)
        return MotionResultCodes.MOTION_SUCCESS.value


class JointPositionControllerInterface(RosControllerInterface):
    """
    Interface for a joint-position controller.

    Attributes
    ----------
    _namespace : str
        Namespace used for the controller topics.
    _ros_plugin_name : str
        Name of the ROS 2 controller plugin.
    _topic : str
        Topic used to publish joint commands.
    _use_publisher : bool
        Indicates whether a publisher interface is active.
    """

    def __init__(self, namespace: str = "", ros_plugin_name: str = "command", topic: str = "joint_position") -> None:
        """
        Initialize the joint-position controller interface.

        This class provides a thin wrapper around a ROS 2 controller that
        accepts single-step joint commands through a `trajectory_msgs/JointTrajectory`
        topic. It is used for direct joint position setpoints without action
        goal management.

        Parameters
        ----------
        namespace : str, optional
            Namespace prefix for the controller (for example ``"arm"``).
            If empty, no namespace prefix is used.
        ros_plugin_name : str, optional
            Name of the controller plugin (e.g. ``"command"``).
            If empty or ``None``, the controller is assumed to be directly
            under the namespace (no extra name component is added).
        topic : str, optional
            Topic name used when publishing joint-position commands.

        Notes
        -----
        - Effective topic names are constructed as
          ``<namespace>/<ros_plugin_name>/<topic>`` or ``<namespace>/<topic>``.
        - The actual ROS node is provided later through
          :meth:`RosControllerInterface.Activate`.
        """
        RosControllerInterface.__init__(self)
        self.Name = "JointPositionControllerInterface"
        self._namespace = namespace
        if ros_plugin_name is None or ros_plugin_name == "":
            self._ros_plugin_name = ""
        else:
            self._ros_plugin_name = str(ros_plugin_name).strip("/")
        self._topic = str(topic).strip("/")
        self._use_publisher = False

    def _init_ros_interfaces(self) -> None:
        """
        Initialize ROS2 communication interfaces for the controller.

        Depending on configuration, this will either create:

        - a `JointTrajectory` publisher used for single-point commands

        The chosen interface is stored in:

        - ``self.command_publisher`` if using topics.

        Raises
        ------
        ValueError
            If topic name is not configured.

        Notes
        -----
        - This method assumes that `self._node` has been set by
          :meth:`RosControllerInterface.Activate`.
        """
        self._use_publisher = True

        if self._topic is not None:
            if self._ros_plugin_name == "":
                topic_full_name = f"{self._namespace}/{self._topic}"
            else:
                topic_full_name = f"{self._namespace}/{self._ros_plugin_name}/{self._topic}"

            self._node.get_logger().info(f"Publishing to topic: {topic_full_name}")
            self.command_publisher = self._node.create_publisher(JointTrajectory, topic_full_name, 10)
            self._use_publisher = True
        else:
            raise ValueError("Topic for joint position controller must be defined.")

    def _unregister_interface(self) -> None:
        """
        Tear down ROS2 interfaces and reset controller bindings.

        Destroys any created publishers or action clients and clears references
        to the associated robot and command/state buffers. After this call,
        the interface is no longer considered registered.

        Returns
        -------
        None

        Notes
        -----
        - This is typically called as part of a shutdown sequence or when
          switching to a different controller interface.
        - Any exceptions during destruction are caught and ignored.
        """
        if hasattr(self, "command_publisher"):
            try:
                self._node.destroy_publisher(self.command_publisher)
            except Exception:
                pass
            del self.command_publisher
        self.motion_done = None
        self._registered = False
        self._robot = None
        self._use_publisher = False

    def GoTo_q(self, q: JointConfigurationType, qdot: Optional[JointVelocityType] = None, trq: Optional[JointTorqueType] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """
        Publish a joint-position command.

        Parameters
        ----------
        q : JointConfigurationType
            Desired joint positions (nj,).
        qdot : JointVelocityType, optional
            Desired joint velocities (nj,).
        trq : JointTorqueType, optional
            Desired joint torques (nj,).
        wait : float, optional
            Kept for API compatibility; not used by the publisher interface.

        Returns
        -------
        int
            Motion result code.

        Raises
        ------
        ValueError
            If control is not implemented in controller.
        """
        if self._use_publisher:
            q = vector(q, dim=self.nj)
            if qdot is None:
                qdot = np.zeros(self.nj)
            else:
                qdot = vector(qdot, dim=self.nj)

            if wait is None:
                wait = float(getattr(self._robot, "tsamp", 0.01))

            trajectory_msg = JointTrajectory()
            trajectory_msg.joint_names = list(self._robot.joint_names)

            point_msg = JointTrajectoryPoint()
            point_msg.positions = q.astype(float).tolist()
            point_msg.velocities = qdot.astype(float).tolist()
            point_msg.time_from_start.sec = int(wait)
            point_msg.time_from_start.nanosec = int((wait - int(wait)) * 1e9)
            trajectory_msg.points.append(point_msg)

            self.command_publisher.publish(trajectory_msg)
            self.motion_done = True
            self.motion_result = MotionResultCodes.MOTION_SUCCESS.value
            return self.motion_result
        else:
            raise ValueError("Joint position controller is not ready.")


class JointTrajectoryControllerInterface(RosControllerInterface):
    """
    Interface for a joint-trajectory controller.

    Attributes
    ----------
    _namespace : str
        Namespace used for the controller topics and actions.
    _ros_plugin_name : str
        Name of the ROS 2 controller plugin.
    _topic : str
        Topic used for trajectory publishing.
    _action : str
        Action used for trajectory execution.
    _use_publisher : bool
        Indicates whether the publisher path is active.
    _use_action : bool
        Indicates whether the action-client path is active.
    """

    def __init__(self, namespace: str = "", ros_plugin_name: str = "joint_trajectory_controller", topic: str = "joint_trajectory", action: str = "follow_joint_trajectory") -> None:
        """
        Initialize the joint-trajectory controller interface.

        This class provides a thin wrapper around a ROS 2 controller manager
        plugin exposing a `control_msgs/FollowJointTrajectory` action or a
        `trajectory_msgs/JointTrajectory` topic. It can be configured to
        either communicate via an action client or a plain publisher.

        Parameters
        ----------
        namespace : str, optional
            Namespace prefix for the controller (for example ``"arm"``).
            If empty, no namespace prefix is used.
        ros_plugin_name : str, optional
            Name of the controller plugin (e.g. ``"joint_trajectory_controller"``).
            If empty or ``None``, the controller is assumed to be directly
            under the namespace (no extra name component is added).
        topic : str, optional
            Topic name used when publishing ``JointTrajectory`` commands.
        action : str, optional
            Action name used when creating a ``FollowJointTrajectory`` action
            client. If not ``None``, this path is preferred over publishing.

        Notes
        -----
        - Effective topic/action names are constructed as:

          - ``<namespace>/<ros_plugin_name>/<action>`` or ``<namespace>/<action>``
          - ``<namespace>/<ros_plugin_name>/<topic>`` or ``<namespace>/<topic>``

        - The actual ROS node is provided later through
          :meth:`RosControllerInterface.Activate`.
        """
        RosControllerInterface.__init__(self)
        self.Name = "JointTrajectoryControllerInterface"
        self._namespace = namespace
        if ros_plugin_name is None or ros_plugin_name == "":
            self._ros_plugin_name = ""
        else:
            self._ros_plugin_name = str(ros_plugin_name).strip("/")
        self._topic = str(topic).strip("/")
        self._action = str(action).strip("/")
        self._use_publisher = False
        self._use_action = True

    def _init_ros_interfaces(self) -> None:
        """
        Initialize ROS2 communication interfaces for the controller.

        Depending on configuration, this will either create:

        - a `FollowJointTrajectory` :class:`ActionClient` (preferred), or
        - a `JointTrajectory` publisher, if `action` is ``None`` and `topic`
          is provided.

        The chosen interface is stored in:

        - ``self.command_action_client`` if using actions.
        - ``self.command_publisher`` if using topics.

        Raises
        ------
        ValueError
            If neither an action name nor a topic name is configured.

        Notes
        -----
        - This method assumes that `self._node` has been set by
          :meth:`RosControllerInterface.Activate`.
        - If the action server is not available within a short timeout,
          a warning is logged and `_use_action` remains ``False``.
        """
        self._use_publisher = False
        self._use_action = False

        # Prefer action client if configured
        if self._action is not None:
            if self._ros_plugin_name == "":
                topic_full_name = f"{self._namespace}/{self._action}"
            else:
                topic_full_name = f"{self._namespace}/{self._ros_plugin_name}/{self._action}"

            self._node.get_logger().info(f"Action topic: {topic_full_name}")
            self.command_action_client: ActionClient = ActionClient(self._node, FollowJointTrajectory, topic_full_name)
            self._node.get_logger().info(f"Waiting for '{topic_full_name}' action server ...")

            if not self.command_action_client.wait_for_server(timeout_sec=2.0):
                self.WarningMessage(f"Action {topic_full_name} not available")
            else:
                self._use_action = True

        elif self._topic is not None:
            if self._ros_plugin_name == "":
                topic_full_name = f"{self._namespace}/{self._topic}"
            else:
                topic_full_name = f"{self._namespace}/{self._ros_plugin_name}/{self._topic}"

            self._node.get_logger().info(f"Publishing to topic: {topic_full_name}")
            self.command_publisher = self._node.create_publisher(JointTrajectory, topic_full_name, 10)
            self._use_publisher = True
        else:
            raise ValueError("Topic or action for joint trajectory controller must be defined.")

    def _unregister_interface(self) -> None:
        """
        Tear down ROS2 interfaces and reset controller bindings.

        Destroys any created publishers or action clients and clears references
        to the associated robot and command/state buffers. After this call,
        the interface is no longer considered registered.

        Returns
        -------
        None

        Notes
        -----
        - This is typically called as part of a shutdown sequence or when
          switching to a different controller interface.
        - Any exceptions during destruction are caught and ignored.
        """
        if hasattr(self, "command_publisher"):
            try:
                self._node.destroy_publisher(self.command_publisher)
            except Exception:
                pass
            del self.command_publisher
        if hasattr(self, "command_action_client"):
            try:
                self._node.remove_waitable(self.command_action_client)
                self.command_action_client.destroy()
            except Exception:
                pass
            del self.command_action_client

        self.motion_done = None
        self._registered = False
        self._robot = None
        self._use_publisher = False
        self._use_action = False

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
            Desired joint accelerations for the trajectory. The current
            interfaces do not use these values.
        time : TimesType
            Time points for the trajectory (n,).

        Returns
        -------
        int
            Motion result code.

        Notes
        -----
        The command is routed to either the publisher-based or action-based
        trajectory backend depending on the active ROS 2 interface.
        """
        if self._use_publisher:
            return self.GoTo_qtraj_pub(q, qdot, qddot, rbs_type(time).flatten())
        elif self._use_action:
            return self.GoTo_qtraj_act(q, qdot, qddot, rbs_type(time).flatten())
        else:
            raise ValueError("Joint trajectory controller is not ready.")

    def GoTo_qtraj_pub(self, q: JointPathType, qdot: JointPathType, qddot: JointPathType, time: TimesType) -> int:
        """
        Publish a joint trajectory through the ROS 2 topic interface.

        Parameters
        ----------
        q : JointPathType
            Desired joint positions for the trajectory (n, nj), where n is the number of trajectory points.
        qdot : JointPathType
            Desired joint velocities for the trajectory (n, nj), where n is the number of trajectory points.
        qddot : JointPathType
            Desired joint accelerations for the trajectory. The publisher path
            does not use these values.
        time : TimesType
            Time points for the trajectory (n,).

        Returns
        -------
        int
            Motion result code.

        Notes
        -----
        On success, the final trajectory point is copied into the robot command
        state and the motion is marked complete immediately after publishing.
        """
        if isvector(q, dim=self.nj):
            q = rbs_type(q).reshape((1, self.nj))
            qdot = rbs_type(qdot).reshape((1, self.nj))
            if np.isscalar(time):
                time = np.array([float(time)])

        if ismatrix(q, shape=self.nj) and ismatrix(qdot, shape=self.nj) and isvector(time, dim=q.shape[0]):
            _trajectory_msg = JointTrajectory()
            _trajectory_msg.joint_names = self._robot.joint_names
            for qt, qdt, t in zip(q, qdot, time):
                _point_msg = JointTrajectoryPoint()
                _point_msg.positions = qt.astype(float).tolist()
                _point_msg.velocities = qdt.astype(float).tolist()
                _point_msg.time_from_start.sec = int(t)
                _point_msg.time_from_start.nanosec = int((t - int(t)) * 1e9)
                _trajectory_msg.points.append(_point_msg)
            self.command_publisher.publish(_trajectory_msg)
            self._robot._command.mode = CommandModeCodes.JOINT_TRAJ.value
            self.motion_done = True
            self._robot._command.q = q[-1]
            self._robot._command.qdot = np.zeros(self.nj)
            x = self._robot.Kinmodel(self._robot._command.q)[0]
            self._robot._command.x = x
            self._robot._command.v = np.zeros(6)
            return MotionResultCodes.MOTION_SUCCESS.value
        else:
            raise ValueError("Invalid joint trajectory data")

    def GoTo_qtraj_act(self, q: JointPathType, qdot: JointPathType, qddot: JointPathType, time: TimesType) -> int:
        """
        Send a joint trajectory through the ROS 2 action interface.

        Parameters
        ----------
        q : JointPathType
            Desired joint positions for the trajectory (n, nj), where n is the number of trajectory points.
        qdot : JointPathType
            Desired joint velocities for the trajectory (n, nj), where n is the number of trajectory points.
        qddot : JointPathType
            Desired joint accelerations for the trajectory. The action path
            does not use these values.
        time : TimesType
            Time points for the trajectory (n,).

        Returns
        -------
        int
            Motion result code.

        Notes
        -----
        The method waits for the action response and, when enabled, for the
        final motion-completion callback.
        """
        if isvector(q, dim=self.nj):
            q = rbs_type(q).reshape((1, self.nj))
            qdot = rbs_type(qdot).reshape((1, self.nj))
            if np.isscalar(time):
                time = np.array([float(time)])

        if ismatrix(q, shape=self.nj) and ismatrix(qdot, shape=self.nj) and isvector(time, dim=q.shape[0]):
            _trajectory_msg = JointTrajectory()
            _trajectory_msg.joint_names = self._robot.joint_names
            # Do NOT stamp header to avoid sim-time vs wall-time mismatch; let controller start immediately
            for qt, qdt, t in zip(q, qdot, time):
                _point_msg = JointTrajectoryPoint()
                _point_msg.positions = qt.astype(float).tolist()
                _point_msg.velocities = qdt.astype(float).tolist()
                _point_msg.time_from_start.sec = int(t)
                _point_msg.time_from_start.nanosec = int((t - int(t)) * 1e9)
                _trajectory_msg.points.append(_point_msg)
            goal = FollowJointTrajectory.Goal()
            goal.trajectory = _trajectory_msg
            self.motion_done = False
            self.motion_result = None
            self._node.get_logger().info(f"FollowJointTrajectory goal: points={len(_trajectory_msg.points)} duration={time[-1]:.3f}s")
            try:
                qtraj_send_goal_future = self.command_action_client.send_goal_async(goal, feedback_callback=self.qtraj_feedback_callback)
                qtraj_send_goal_future.add_done_callback(self.qtraj_goal_response_callback)
            except Exception as e:
                self._node.get_logger().warning(f"FollowJointTrajectory send_goal_async exception: {e}")
                return GoalStatus.STATUS_CANCELED

            # Waiting for motion result (timeout expected motion time)
            self._node.get_logger().debug("Waiting for FollowJointTrajectory motion result ...")
            waited = 0
            while self.motion_result is None:  # and waited < np.max(t):
                sleep(self._robot.tsamp)
                waited += self._robot.tsamp
                self._robot.Update()
                if waited > np.max(time):
                    self._node.get_logger().debug("Timeout for FollowJointTrajectory motion result!")
                    return MotionResultCodes.NO_RESPONSE.value

            # Waiting further for motion done reported (maximal 2 x expected motion time)
            if self._robot._wait_for_action_server:
                self._node.get_logger().debug("Waiting for FollowJointTrajectory motion done ...")
                while not self.motion_done and waited < 2 * np.max(time):  # and waited < np.max(t):
                    sleep(self._robot.tsamp)
                    waited += self._robot.tsamp
                    self._robot.Update()

            return self.motion_result
        else:
            raise ValueError("Invalid joint trajectory data")

    def qtraj_goal_response_callback(self, future: Future) -> None:
        """
        Callback executed when the action server responds to a trajectory goal request.

        Parameters
        ----------
        future : Future
            Future containing the ``ClientGoalHandle`` result from the ``send_goal_async`` call.

        Notes
        -----
        - If the goal is rejected, ``motion_result`` is set to
          ``INVALID_GOAL``.
        - If the goal is accepted, the completion callback is registered
          through ``get_result_async``.
        """
        self._node.get_logger().debug("goal_response_callback invoked")

        # print type of self
        self._node.get_logger().debug(f"type(self) = {type(self)}")
        # print if self has message method
        self._node.get_logger().debug(f"hasattr(self, 'Message') = {hasattr(self, 'Message')}")
        # print verbositz level of self if hasattr(self, "_verbose"):
        self._node.get_logger().debug("GoTo_qtraj: Goal response received")

        self._goal_handle = future.result()
        if not self._goal_handle or not self._goal_handle.accepted:
            self._node.get_logger().error("FollowJointTrajectory response: Goal rejected!")
            self.motion_result = FollowJointTrajectory.Result.INVALID_GOAL
        else:
            self._node.get_logger().info("FollowJointTrajectory response: Goal accepted")
            self.motion_result = FollowJointTrajectory.Result.SUCCESSFUL
            self._robot._command.mode = CommandModeCodes.JOINT_TRAJ.value
            self._goal_handle.get_result_async().add_done_callback(self.qtraj_get_result_callback)

    def qtraj_get_result_callback(self, future: Future) -> None:
        """
        Callback executed when the trajectory has finished execution.

        Parameters
        ----------
        future : Future
            Future containing the result of the action execution.

        Notes
        -----
        - Updates ``motion_result`` with the final action result error code.
        - Sets ``motion_done`` to ``True`` indicating motion completion.
        - Logs success or error based on trajectory outcome.
        - If motion was aborted, sets ``_abort_motion = True`` on the robot instance (if available).

        Returns
        -------
        None
        """
        self._node.get_logger().debug("Trajecotry result callback invoked")
        wrapped = future.result()
        status = wrapped.status
        result = wrapped.result
        code = result.error_code
        if code == 0:
            self._node.get_logger().info(f"FollowJointTrajectory result: {result.error_string}")
        else:
            self._node.get_logger().error(f"FollowJointTrajectory result: {result.error_string}")
        self.motion_result = code
        self.motion_done = True
        self._robot._command.mode = CommandModeCodes.JOINT_TRAJ.value
        if status == GoalStatus.STATUS_ABORTED:
            if hasattr(self, "_robot"):
                setattr(self._robot, "_abort_motion", True)

    def qtraj_feedback_callback(self, feedback_msg: FollowJointTrajectory.Impl.FeedbackMessage) -> None:
        """
        Callback executed when feedback is received during trajectory execution.

        Parameters
        ----------
        feedback_msg : FollowJointTrajectory.Impl.FeedbackMessage
            Action feedback envelope whose ``feedback`` field contains trajectory updates.

        Notes
        -----
        - Stores feedback data in ``last_feedback``.
        - Feedback may include joint states and progress updates.
        - Logging is optional and typically kept disabled for performance reasons.

        Returns
        -------
        None
        """
        # self._node.get_logger().debug("Trajectory feedback callback invoked")
        q = np.array(feedback_msg.feedback.desired.positions)
        qd = np.array(feedback_msg.feedback.desired.velocities)
        self._robot._command.q = q
        x, J = self._robot.Kinmodel(q)
        self._robot._command.x = x
        if len(qd) > 0:
            self._robot._command.qd = qd
            try:
                self._robot._command.v = J @ qd
            except Exception as e:
                self._node.get_logger().error(f"FollowJointTrajectory feedback: {e}\nq  = {q}\nqd = {qd}\nJ=\n{J}")

        self.last_feedback = feedback_msg.feedback

    def abort_motion(self) -> int | None:
        """
        Attempt to abort the current trajectory motion by canceling the active FollowJointTrajectory goal.

        This method sends a cancel request to the ROS2 action server for the active trajectory goal.
        If no goal is currently active, a warning is logged and the method exits without performing any action.

        Notes
        -----
        - This does not immediately stop the robot; it requests the controller
          to perform a controlled stop.
        - After the cancel request is sent, the result is processed in
          :meth:`qtraj_cancel_done_callback`.

        Returns
        -------
        int | None
            Motion result code of the cancel operation, or ``None`` if no
            active goal exists.
        """
        if not hasattr(self, "_goal_handle") or self._goal_handle is None:
            self._node.get_logger().warn("No active FollowJointTrajectory goal to abort.")
            return

        self.cancel_response = None
        self._node.get_logger().info("FollowJointTrajectory goal canceling ...")
        cancel_future = self._goal_handle.cancel_goal_async()
        cancel_future.add_done_callback(self.qtraj_cancel_done_callback)

        waited = 0
        while self.cancel_response is None:  # and waited < np.max(t):
            sleep(self._robot.tsamp)
            waited += self._robot.tsamp
            self._robot.Update()
            # Timeout 2s
            if waited > np.max(2.0):
                self._node.get_logger().debug("Timeout for FollowJointTrajectory cancel motion result!")
                return MotionResultCodes.NO_RESPONSE.value

        return self.cancel_response

    def qtraj_cancel_done_callback(self, future: Future) -> None:
        """
        Process the result of a cancel request for an active trajectory goal.

        Parameters
        ----------
        future : Future
            Future object returned from ``cancel_goal_async`` containing the cancel response.

        Notes
        -----
        - Logs whether cancellation was successful.
        - Does not raise exceptions; any failure is logged.
        - This callback does not wait for the robot to fully stop; it only
          indicates whether the cancel request was accepted.
        """
        self.motion_done = True
        _result = future.result()
        if _result and len(_result.goals_canceling) > 0:
            self._node.get_logger().info("FollowJointTrajectory goal successfully canceled.")
            self.cancel_response = MotionResultCodes.MOTION_ABORTED.value
            self._robot._command.mode = CommandModeCodes.JOINT_TRAJ.value
        else:
            self._node.get_logger().warn("Failed to cancel FollowJointTrajectory goal.")
            self.cancel_response = MotionResultCodes.MOTION_FAILURE.value

    @staticmethod
    def FollowJointTrajectory_error_str(error_code: int) -> str:
        """
        Convert a ``FollowJointTrajectory`` result code to text.

        Parameters
        ----------
        error_code : int
            Error code from ``FollowJointTrajectory`` action result.

        Returns
        -------
        str
            Human-readable explanation of the failure cause.
        """
        FOLLOWJOINTTRAJECTORY_STATUS_MAP = {
            FollowJointTrajectory.Result.SUCCESSFUL: "Trajectory executed successfully.",
            FollowJointTrajectory.Result.INVALID_GOAL: "The trajectory goal is invalid (e.g., unreachable target or invalid constraints).",
            FollowJointTrajectory.Result.INVALID_JOINTS: "The trajectory references unknown or mismatched joint names.",
            FollowJointTrajectory.Result.OLD_HEADER_TIMESTAMP: "The command timestamp is older than the robot’s current time.",
            FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED: "The robot deviated from the desired trajectory beyond allowed path tolerance.",
            FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED: "The final joint or pose error exceeded the goal tolerance.",
        }
        return FOLLOWJOINTTRAJECTORY_STATUS_MAP.get(error_code, f"Unknown FollowJointTrajectory error code: {error_code}")

    @staticmethod
    def FollowJointTrajectory_goal_status_str(status_code: int) -> str:
        """
        Convert an action goal status code to text.

        Parameters
        ----------
        status_code : int
            Action goal execution status.

        Returns
        -------
        str
            Human-readable status description.
        """
        STATUS_MAP = {
            GoalStatus.STATUS_UNKNOWN: "Goal status unknown (controller did not report a valid state).",
            GoalStatus.STATUS_ACCEPTED: "Goal accepted and queued for execution.",
            GoalStatus.STATUS_EXECUTING: "Goal is currently being executed.",
            GoalStatus.STATUS_CANCELING: "Goal is being canceled.",
            GoalStatus.STATUS_SUCCEEDED: "Goal execution finished successfully.",
            GoalStatus.STATUS_CANCELED: "Goal was canceled before finishing.",
            GoalStatus.STATUS_ABORTED: "Goal execution was aborted due to an error or external interruption.",
        }
        return STATUS_MAP.get(status_code, f"Unknown FollowJointTrajectory goal status: {status_code}")


# ---------------------------------------------------------------------------
# KUKA LBR-Stack ROS 2 controller interfaces (Humble)
# ---------------------------------------------------------------------------
class LBRCommandControllerInterface(RosControllerInterface):
    """Publish joint-space commands to an LBR-Stack controller.

    Parameters
    ----------
    namespace : str
        ROS namespace (normally ``"lbr"``).
    ros_plugin_name : str
        Controller-manager instance name.
    command_type : {"forward_position", "lbr_position", "lbr_torque"}
        LBR-Stack command transport; torque mode sends both positions and torques.

    Notes
    -----
    Position and torque are direct setpoints, not trajectory actions. ``qdot``
    is retained for RBS bookkeeping, but is not transmitted by these topics.
    """

    _COMMANDS = {
        "forward_position": ("commands", "std_msgs"),
        "lbr_position": ("command/joint_position", "lbr_position"),
        "lbr_torque": ("command/torque", "lbr_torque"),
    }

    def __init__(self, namespace: str = "lbr", ros_plugin_name: str = "forward_position_controller", command_type: str = "forward_position") -> None:
        """Configure the namespace and controller-manager instance name.

        ROS publishers are created by :meth:`Activate`. See the class
        documentation for the supported command transport.
        """
        super().__init__()
        if command_type not in self._COMMANDS:
            raise ValueError(f"Invalid LBR command type: {command_type}")
        self.Name = "LBRCommandControllerInterface"
        self._namespace = "/" + str(namespace).strip("/") if namespace else ""
        self._ros_plugin_name = ros_plugin_name
        self.command_type = command_type

    def _init_ros_interfaces(self) -> None:
        """Create the command publisher and select its ROS message type."""
        if self.command_type == "forward_position":
            from std_msgs.msg import Float64MultiArray as Msg
        elif self.command_type == "lbr_position":
            from lbr_fri_idl.msg import LBRJointPositionCommand as Msg
        else:
            from lbr_fri_idl.msg import LBRTorqueCommand as Msg
        self._msg_type = Msg
        suffix = self._COMMANDS[self.command_type][0]
        # Only forward_position_controller uses a controller-prefixed command topic.
        # LBR FRI controllers subscribe directly to /lbr/command/*.
        if self.command_type == "forward_position":
            topic = f"{self._namespace}/{self._ros_plugin_name}/{suffix}"
        else:
            topic = f"{self._namespace}/{suffix}"
        self.command_publisher = self._node.create_publisher(Msg, topic, 10)
        self._node.get_logger().info(f"LBR command publisher: {topic}")

    def _unregister_interface(self) -> None:
        """Destroy the command publisher and clear robot and motion bookkeeping."""
        if hasattr(self, "command_publisher"):
            self._node.destroy_publisher(self.command_publisher)
            del self.command_publisher
        self._registered = False
        self._robot = None
        self.motion_done = None

    def GoTo_q(self, q: JointConfigurationType, qdot: Optional[JointVelocityType] = None, trq: Optional[JointTorqueType] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """Publish a joint-position reference and optional feedforward joint torque.

        Parameters
        ----------
        q : JointConfigurationType
            Finite joint positions, shape (nj,), in radians.
        qdot : JointVelocityType, optional
            Accepted for API compatibility; not transmitted.
        trq : JointTorqueType, optional
            Joint torques in N m, shape (nj,). Defaults to zero in torque mode.
            Other modes accept only omitted or zero torques.
        wait : float, optional
            Accepted for API compatibility; this publisher does not wait.
        **kwargs : Any
            Compatibility keywords. A non-None FT is rejected.

        Returns
        -------
        int
            MOTION_SUCCESS after publication; this does not confirm arrival.

        Raises
        ------
        ValueError
            If references are nonfinite or unsupported torque/wrench is supplied.
        """
        if kwargs.get("FT") is not None:
            raise ValueError("FT is supported only by JointWrench; select that strategy")
        q = np.asarray(vector(q, dim=self.nj), dtype=float)
        if not np.all(np.isfinite(q)):
            raise ValueError("Joint position reference must be finite")
        if trq is not None and self.command_type != "lbr_torque" and np.any(np.asarray(trq, dtype=float) != 0.0):
            raise ValueError("Nonzero torque requires the JointTorque strategy")
        msg = self._msg_type()
        if self.command_type == "forward_position":
            msg.data = q.tolist()
        else:
            msg.joint_position = q.tolist()
            if self.command_type == "lbr_torque":
                torque = np.zeros(self.nj) if trq is None else np.asarray(vector(trq, dim=self.nj), dtype=float)
                if not np.all(np.isfinite(torque)):
                    raise ValueError("Torque reference must be finite")
                msg.torque = torque.tolist()
        self.command_publisher.publish(msg)
        self.motion_done = True
        self.motion_result = MotionResultCodes.MOTION_SUCCESS.value
        return self.motion_result


class LBRWrenchControllerInterface(RosControllerInterface):
    """Publish a joint-position-plus-wrench reference using LBRWrenchCommand.

    This controller provides ``GoTo_q(q, FT=...)``. It does not accept a Cartesian
    pose or twist target through ``GoTo_X``. Wrench axes are expected in Robot
    (base) coordinates, with optional torque-origin translation.
    """

    def __init__(self, namespace: str = "lbr", ros_plugin_name: str = "lbr_wrench_command_controller") -> None:
        """Configure the namespace and controller-manager instance name.

        ROS publishers are created by :meth:`Activate`. See the class
        documentation for the supported command transport.
        """
        super().__init__()
        self.Name = "LBRWrenchControllerInterface"
        self._namespace = "/" + str(namespace).strip("/") if namespace else ""
        self._ros_plugin_name = ros_plugin_name

    def _init_ros_interfaces(self) -> None:
        """Create the command publisher and select its ROS message type."""
        from lbr_fri_idl.msg import LBRWrenchCommand

        self._msg_type = LBRWrenchCommand
        topic = f"{self._namespace}/command/wrench"
        self.command_publisher = self._node.create_publisher(LBRWrenchCommand, topic, 10)
        self._node.get_logger().info(f"LBR wrench publisher: {topic}")

    def _unregister_interface(self) -> None:
        """Destroy the command publisher and clear robot and motion bookkeeping."""
        if hasattr(self, "command_publisher"):
            self._node.destroy_publisher(self.command_publisher)
            del self.command_publisher
        self._registered = False
        self._robot = None
        self.motion_done = None

    _supports_wrench_joint_command = True

    def GoTo_q(self, q: JointConfigurationType, qdot: Optional[JointVelocityType] = None, trq: Optional[JointTorqueType] = None, wait: Optional[float] = None, *, FT: Optional[WrenchType] = None, wrench_point_offset: Optional[ArrayLike] = None, wrench_frame: str = "Robot", **kwargs: Any) -> int:
        """Publish joint positions plus a Cartesian wrench through LBRWrenchCommand.

        Parameters
        ----------
        q : JointConfigurationType
            Seven commanded joint positions in rad.
        qdot : JointVelocityType, optional
            Accepted for RBS bookkeeping; not represented in LBRWrenchCommand.
        trq : JointTorqueType, optional
            Must be absent or zero; this command cannot transmit joint torques.
        wait : float, optional
            Synchronization period, handled by robot_ros2.
        FT : WrenchType, optional
            Six-component wrench [Fx, Fy, Fz, Mx, My, Mz] in robot-base axes.
            None means zero wrench.
        wrench_point_offset : ArrayLike, optional
            Offset [m] from the commanded wrench origin to its application
            point, expressed in robot-base axes. Adds offset x force to torque.
        wrench_frame : str, optional
            Must be 'Robot'. Convert World/Tool via the RBS robot API first.
        """
        q = np.asarray(vector(q, dim=self.nj), dtype=float)
        tau = np.zeros(self.nj) if trq is None else np.asarray(vector(trq, dim=self.nj), dtype=float)
        wrench = np.zeros(6) if FT is None else np.asarray(vector(FT, dim=6), dtype=float).copy()
        offset = np.zeros(3) if wrench_point_offset is None else np.asarray(vector(wrench_point_offset, dim=3), dtype=float)
        if not all(np.all(np.isfinite(v)) for v in (q, tau, wrench, offset)):
            raise ValueError("Joint reference, joint torques, wrench and offset must be finite")
        if np.any(tau != 0):
            raise ValueError("JointWrench does not support joint torque; provide FT instead of trq")
        if wrench_frame != "Robot":
            raise ValueError("JointWrench requires wrench_frame='Robot' (base axes)")
        wrench[3:] += np.cross(offset, wrench[:3])
        msg = self._msg_type()
        msg.joint_position = q.tolist()
        msg.wrench = wrench.tolist()
        self.command_publisher.publish(msg)
        self.motion_done = True
        self.motion_result = MotionResultCodes.MOTION_SUCCESS.value
        return self.motion_result


class LBRTwistControllerInterface(RosControllerInterface):
    """Publish a Cartesian velocity to the LBR-Stack twist controller.

    The direction/frame are determined by the twist controller YAML parameter
    ``inv_jac_ctrl.twist_in_tip_frame``. The requested pose is NOT tracked.
    """

    def __init__(self, namespace: str = "lbr", ros_plugin_name: str = "twist_controller") -> None:
        """Configure the namespace and controller-manager instance name.

        ROS publishers are created by :meth:`Activate`. See the class
        documentation for the supported command transport.
        """
        super().__init__()
        self.Name = "LBRTwistControllerInterface"
        self._namespace = "/" + str(namespace).strip("/") if namespace else ""
        self._ros_plugin_name = ros_plugin_name

    def _init_ros_interfaces(self) -> None:
        """Create the command publisher and select its ROS message type."""
        from geometry_msgs.msg import Twist

        self._msg_type = Twist
        topic = f"{self._namespace}/command/twist"
        self.command_publisher = self._node.create_publisher(Twist, topic, 10)

    def _unregister_interface(self) -> None:
        """Destroy the command publisher and clear robot and motion bookkeeping."""
        if hasattr(self, "command_publisher"):
            self._node.destroy_publisher(self.command_publisher)
            del self.command_publisher
        self._registered = False
        self._robot = None
        self.motion_done = None

    def GoTo_X(self, x: Pose3DType, v: Optional[Velocity3DType] = None, FT: Optional[WrenchType] = None, wait: Optional[float] = None, **kwargs: Any) -> int:
        """Publish Cartesian velocity using the configured twist-controller frame.

        Parameters
        ----------
        x : Pose3DType
            Accepted for API compatibility; the pose is not tracked.
        v : Velocity3DType, optional
            Finite Cartesian twist (6,) in m/s and rad/s; defaults to zeros.
            Axes follow the controller inv_jac_ctrl.twist_in_tip_frame setting.
        FT : WrenchType, optional
            Cartesian force/torque (6,). Defaults to a zero wrench vector.
            Wrench feedforward is unsupported; values must be finite and
            the norm must not exceed 1e-12.
        wait : float, optional
            Accepted for API compatibility; this publisher does not wait.
            Defaults to the attached robot sample time when available.
        **kwargs : Any
            Unused compatibility keywords.

        Returns
        -------
        int
            MOTION_SUCCESS after publishing the velocity.

        Raises
        ------
        ValueError
            If the twist is nonfinite or a nonzero wrench is requested.
        """
        v = np.zeros(6) if v is None else vector(v, dim=6)
        FT = np.zeros(6) if FT is None else vector(FT, dim=6)
        wait = self._robot.tsamp if wait is None and self._robot is not None else wait

        if not np.all(np.isfinite(FT)) or np.linalg.norm(FT) > 1e-12:
            raise ValueError("CartesianTwist does not support wrench feedforward")
        v = np.asarray(vector(v, dim=6), dtype=float)
        if not np.all(np.isfinite(v)):
            raise ValueError("Twist must be finite")
        msg = self._msg_type()
        msg.linear.x, msg.linear.y, msg.linear.z = map(float, v[:3])
        msg.angular.x, msg.angular.y, msg.angular.z = map(float, v[3:])
        self.command_publisher.publish(msg)
        self.motion_done = True
        self.motion_result = MotionResultCodes.MOTION_SUCCESS.value
        return self.motion_result
