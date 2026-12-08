# Changelog

## v1.4.0

Major changes since v1.3.1:

### Cartesian control, redundancy resolution, and multi-robot systems

- Reworked single- and multi-robot Cartesian control with configurable task directions, damped pseudo-inverses, joint-limit avoidance, and limits on null-space acceleration and joint velocity. Added `TrackPath` and `DirectionalManipulability` secondary tasks and extended inverse kinematics with the same redundancy-resolution options.
- Added `GoTo_TC_bounded`, selected through `max_path_deviations`, for Cartesian motion with admissible position and orientation deviations.
- Added separate position/orientation gains (`Kpp`, `Kpo`), pointing control that leaves rotation about a selected tool axis free, reference-tool-frame control, and continuous quaternion-error selection for smoother orientation tracking.
- Reworked multi-robot spatial transformations and World/Object/Tool Jacobians, added bimanual `ReverseTask` conversions, and unified Cartesian velocity limits and simulation timing.
- Added `ApplyTrq` and `ApplyFT` helpers and direct wrench forwarding for compatible joint controllers. Actual torque and wrench application depends on backend support.

### KUKA, ROS 2, and real-robot interfaces

- Added `kuka.robots_fribridge.iiwa14` and the standard-library-only `FriUdpClient` for controlling KUKA iiwa through the standalone C++ `rbs-fri-bridge`. The bridge handles cyclic FRI communication; Python supports control ownership, monitoring, fault recovery, strategy synchronization, and joint-position, joint-impedance, and Cartesian-impedance configuration. The bridge and matching Sunrise application must be configured separately.
- Added `ros2.iiwa_ros2` support for LBR-Stack, including joint-position, torque, joint-position-plus-wrench, and Cartesian-twist interfaces, with strategy checks against fresh FRI feedback.
- Improved ROS 2 controller switching, rollback, and cleanup. Franka Cartesian impedance now separates reference and target frames, tracks the configured TCP, and supports controller-side payload compensation through `SetPayload`. Error recovery waits for valid measured state before resetting command targets.
- Reworked UR RTDE state handling, configurable command frequency, asynchronous motion monitoring, abort/stop handling, and connection lifecycle. Improved TCP wrench conversion and controller-side inverse-kinematics validation.
- Unified PandaPy Cartesian dispatch and non-internal motion execution with the base robot API, and revised Franka dynamics access and end-effector configuration handling.

### Trajectories, transformations, and graphics

- Added `timeopt_joint_traj_toppra` for TOPPRA-based joint-path timing with joint and task-space velocity/acceleration constraints, weighted task norms, endpoint velocities, and configurable solvers. Improved path-speed visualization in notebooks and interactive sessions.
- Unified Cartesian distance and path-length scaling under `norm_scale`. Improved quaternion normalization, sign continuity, spline endpoints, and Cartesian path interpolation; added extrinsic ZXZ Euler conversions and more robust RPY conversion near singularities.
- Fixed one-dimensional DMP encoding, position-only Cartesian RBF execution, single-target trajectory timing, stationary-component velocity bounds, and the reduced Panda position Jacobian.
- Added geometric plotting helpers, line/tube path rendering with coordinate frames, and mathematical-text rendering. Added JSON helpers for saving and restoring object attributes.

### MuJoCo, models, and tutorials

- Updated bundled `simmujoco` sources and build instructions to MuJoCo 4.0.1. Synchronized TCP requests with physics/rendering and improved startup, shutdown, and shared model/data handling.
- Added scene replacement through `mj_load`, simulator availability/startup checks, and scene locking for stepping, resets, recompilation, and camera capture. Corrected free-body pose updates and simulation waits.
- Added KUKA LWR assets, FR3 tool and geometry scenes, Panda wire scenes, and three-Panda scenes; updated iiwa14 actuator configuration.
- Added redundancy-resolution, KUKA FRI bridge, and iiwa ROS 2 tutorials. Expanded motion-generation, multi-robot, DMP/RBF, optimal-trajectory, spatial-transformation, graphics, and MuJoCo examples.

### API migration

- RPY values now use `[roll, pitch, yaw]`, with `Rz(yaw) @ Ry(pitch) @ Rx(roll)`. Update callers using the previous angle order.
- Renamed `SetObject`/`GetObject` to `SetObjectFrame`/`GetObjectFrame`, and Cartesian scaling keywords `scale`/`normscale` to `norm_scale`.
- Cartesian-controller options now use `task_dof`, `null_space_task`, `Kns_joint_limit`, `TC_timeout`, and `ns_vel_fac`; the default timeout performs one controller update. Direct `GoTo_TC` and `GoTo_TC_bounded` calls now require primary pose, twist, and wrench inputs in robot-base coordinates; use `GoTo_T` for task-frame conversion. Numeric null-space command-mode mappings have changed.
- ROS/ROS 2 Cartesian commands use `GoTo_X(x, v=None, FT=None, wait=None)` instead of the former `xdot`/`trq` keywords. Custom wrench-capable joint backends must use `_supports_wrench_joint_command`.
- Franka ROS 2 replaces `command_frame` with `reference_frame` and `target_frame`. PandaPy `H_matrix` now accepts `q`, `I_total`, `m_total`, and `F_x_Ctotal` instead of `state`.
- UR RTDE controller-side inverse kinematics is now `IKinRTDE`, contact access is `GetContacts`, and brake release is `BrakeRelease`. The inherited `IKin` uses the RobotBlockSet solver.
- Renamed `robot_spec.iiwa_spec` to `iiwa14_spec` and `plotucs` keywords from `UCS_*` to lowercase `ucs_*`.

## v1.3.1

### Wheels

- MJCF models removed from main RBS wheel

## v1.3.0

### Dynamic motion primitives

- Added the `robotblockset.dmp` module for encoding, integrating, and decoding Dynamic Motion Primitives (DMPs). It supports scalar and multidimensional signals, quaternion orientation trajectories, and full Cartesian pose trajectories.
- Added online joint- and Cartesian-space DMP execution through `JDMPPath` and `CDMPPath`. DMP goals and phase scaling can be changed while an asynchronous motion is running with `SetDMPGoal` and `SetDMPPhaseScaling`.
- Added validation of DMP dimensions, gains, timing, basis functions, joint limits, velocity limits, and generated samples, with explicit motion-result codes when execution is not feasible.
- Added path conversion helpers (`Path2DMP` and `DMP2Path`) and documentation for DMP parameters and workflows.

### Robot, multi-robot, and mobile-platform APIs

- Expanded the common robot state and motion interfaces, including error-state properties, gripper and force/torque-sensor accessors, contact queries, and consistent debug/error/log-level helpers.
- Improved Cartesian and joint motion generation, path-start approach handling, velocity-based duration calculation, task-space selection, asynchronous execution, feasibility checks, abort handling, and motion status reporting.
- Added synchronized multi-robot Cartesian-path execution and robot-specific selection for TCP, gripper TCP, object, base-pose, and base-velocity configuration. Multi-robot contact queries now aggregate data from the participating robots.
- Extended mobile-platform control with forward and turn primitives, autonomous callback-based motion, asynchronous operation, attached-robot access, and explicit abort support. Platform state/error properties and default-state handling were made consistent with the robot API.
- Improved object-, tool-, camera-, force/torque-, base-, and world-frame transformations and handling of robots mounted on mobile platforms.
- Updated Franka/PandaPy support with gripper argument validation, robot-model dynamics accessors (Jacobian, Coriolis, gravity, and inertia), and more robust state and error handling. Updated UR RTDE, Robotiq, CoppeliaSim, Genesis, ROS, and ROS 2 backends for the revised common interfaces and corrected several backend-specific edge cases.

### MuJoCo simulation and collision-free planning

- Reworked the OMPL joint-space planner around a reusable `JointPathPlanner`. It now supports single and composite robots, a wider set of OMPL planners, configurable optimization objectives, collision clearance, edge resolution, solution simplification, and interpolation.
- Added configurable contact filtering through included geoms, excluded geoms, and excluded geom pairs. Collision checking now accounts for objects welded to a robot and temporarily inflates collision margins without permanently modifying the model.
- Added APIs to validate complete paths, find maximal valid path segments, initialize planning from an existing path, continue or refine solutions, switch planners during refinement, and repair invalid path sections.
- Expanded MuJoCo model utilities for resolving body/site/geom trees, moving free bodies, discovering and activating recursive weld constraints, and collecting geoms belonging to welded objects.
- Standardized MuJoCo robot, platform, scene, gripper, and sensor wrappers across direct, Python, and simulator-backed implementations. Added consistent sensor/contact/object queries, mocap and object pose access, equality control, restart/keyframe handling, and safer synchronized scene access.
- Improved MuJoCo camera display and rendering lifecycle, camera selection, scene cleanup, force/torque sensor reinitialization after model changes, and actuator/gripper configuration.

### Trajectories, optimization, RBFs, and math utilities

- Improved RBF encoding and decoding with stricter parameter validation, finite-value checks, stable quaternion normalization, and analytical derivatives up to jerk. Recursive RBF updates now validate their regression state and return consistently shaped values.
- Extended time-optimal path parameterization for Cartesian paths, including Cartesian interpolation, Jacobian derivatives, task-to-joint trajectory conversion, and more robust velocity/acceleration-bound processing. Input validation and numerical edge-case handling were improved throughout.
- Improved path and trajectory helpers, including configurable spline boundary conditions in `pathoverpoints`, better Cartesian path handling, corrected distance calculations, and more robust jerk-limited trajectory inputs.
- Hardened transformation, gradient, interpolation, plotting, logging, and general utility functions with clearer type/shape validation, corrected quaternion and rotation handling, and expanded type annotations and API documentation.

### Cameras and image processing

- Strengthened image type detection and conversion between normalized NumPy, integer NumPy/OpenCV, and Torch formats, with clearer shape, dtype, range, and finite-value validation.
- Reworked crop, resize, rotation, and composed image transforms. Transforms now track output shapes and consistently map image points in both forward and reverse directions.
- Improved Basler, RealSense, ZED, OpenCV VideoCapture, ROS 2, and MuJoCo camera backends with more reliable connection and cleanup behavior, frame validation, FPS reporting, retrieval error handling, and clearer diagnostics.
- Improved RealSense profile scanning and aligned-depth checks, ChArUco board support, point-cloud and homogeneous-coordinate validation, and pose/point transformation utilities.

### Tutorials 

- Added tutorials for DMPs, moving-obstacle planning, welded-object collision avoidance, and ChArUco eye-in-hand calibration; refreshed the robot, multi-robot, mobile-platform, MuJoCo, RBF, motion-generation, and UR RTDE tutorials.

### Models

- Added ChArUco camera-calibration scenes and an FR3 collision scene, and updated the Panda collision, calibration plate, inspection, RealSense D435i, Robotiq 2F-85, and Unitree B2 MJCF models.


## v1.2.0

### Motion and trajectory generation

- Added Ruckig-based jerk-limited trajectory generation for both joint and Cartesian motion through `jjerk`, `cjerk`, and the `"Jerk"` option in `jtraj` and `ctraj`.
- Made jerk-limited motion the default robot trajectory type and added configurable joint/task acceleration, deceleration, and jerk limits.
- Updated `JMove` and `CMove` to pass velocity, acceleration, and jerk constraints to the trajectory generator. If the requested duration is too short for the limits, execution is automatically extended to the feasible duration.
- Standardized trajectory option handling and forwarding of trajectory-specific keyword arguments across linear, polynomial, trapezoidal, and jerk-limited generators.
- Improved Cartesian and quaternion path-length handling for single-segment paths and corrected several trajectory sizing and velocity-limit edge cases.
- Hardened time-optimal trajectory generation against unbounded acceleration states that could otherwise produce invalid forward/backward integrations.

### Robot and multi-robot APIs

- Added `SoftSetCartesianStiffness` for smoothly ramping Cartesian stiffness from its current value to a scalar, translational/rotational pair, or six-axis target.
- Corrected robot and multi-robot TCP updates so commanded pose and velocity remain in the expected robot frame, and preserved model-specific base transforms during robot initialization.
- Improved velocity-limit handling by consistently using velocity magnitudes for joint, Cartesian, and arc motions.
- Added explicit validation when independently generated multi-robot trajectories cannot be synchronized to the requested sample count.
- Clarified absolute and relative task definitions for bimanual robots and made unsupported base/world/object transformations explicit for the mean-pose bimanual representation.
- Added configurable figure sizes to Cartesian pose, path, and trajectory plotting helpers and clarified RPY rotation conventions and quaternion-error behavior in transformation utilities.

### Robot models and backends

- Added complete Yaskawa HC30 support: kinematics and Jacobian calculations, robot specification and limits, ROS 2/MotoROS2 integration, and wrappers for MuJoCo, PyMuJoCo, and simulator-backed PyMuJoCo.
- Updated the Yaskawa ROS 2 implementation around a shared robot wrapper used by both HC20 and HC30, and corrected the HC20 base transform and kinematic model.
- Corrected reduced Panda kinematic pose conversion and updated generated kinematic-model files to import the shared TCP type definitions.

### ROS 2 control and Franka support

- Expanded the ROS 2 controller-manager helper with hardware-component discovery, state queries, configure/activate/deactivate operations, and state-transition waiting.
- Added controller-switch request compatibility for ROS 2 distributions using either the legacy start/stop fields or the newer activate/deactivate fields.
- Improved controller activation and deactivation state checks and normalized Cartesian impedance stiffness handling.
- Added Franka ROS 2 APIs for configuring and retrieving full joint-torque and Cartesian force collision thresholds.
- Added Franka automatic error recovery, including hardware reconfiguration/reactivation and controller restart after recovery.
- Improved Franka Cartesian compliance control, command-frame configuration, and controller handling around load, TCP, and collision-behavior service calls.

### MuJoCo utilities

- Added camera projection-matrix calculation for rendered and free cameras, projection of world points into image coordinates, and visual path rendering using capsule chains.
- Added an MJCF helper for inserting a polyline into a scene and recompiling the modified model.
- Improved MJCF body-tree traversal, actuator discovery, gripper attachment, XML attribute replacement, model inspection, and actuator-range utilities.

### Tutorials and models

- Added a comprehensive robot path and trajectory generation tutorial and inspection-path data; refreshed tutorials for motion generation, optimal trajectories, robots, multi-robot/mobile-platform control, MuJoCo, ROS 2, camera calibration, grippers, graphics, and other supported backends.
- Added URDF and mesh assets for CRX20, HC20/HC30, KUKA iiwa14, MiR100, PMB2, and UR10, plus HC30 MuJoCo models/scenes; updated the HC20, Panda, ChArUco calibration, and Panda box scenes.

### Packaging and documentation

- Updated `robotblockset` and `robotblockset-mjcf` to version 1.2.0, added Ruckig as a core dependency, added Python-version-specific documentation dependencies, and documented installation from GitHub Releases and PyPI.

## v1.1.0

- Initial version.
