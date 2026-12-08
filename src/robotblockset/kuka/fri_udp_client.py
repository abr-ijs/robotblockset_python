"""Standalone RBU2 UDP interface to the rbs-fri-bridge service.

This module uses only the Python standard library and requires neither the
KUKA FRI SDK nor RobotBlockSet imports. The bridge handles the cyclic FRI
exchange with the robot; ``hostname`` and ``port`` identify the bridge's
IPv4 control endpoint, not the KUKA controller.

``FriUdpClient`` opens separate control and state sockets. A background
thread receives unicast subscriptions or broadcast state packets and caches
the latest immutable ``FriState``. ``get_state()`` and ``get_cached_fault()``
read that cache without network requests; they do not guarantee fresh data.
``get_status()`` requests current bridge diagnostics synchronously.

Control requests use idempotent request identifiers and bounded retries.
Cyclic joint and wrench commands are sent once without waiting for an
acknowledgement. State packets report the last received, accepted, and
applied command sequences. Both legacy state packets and packets with the
optional eight-byte fault extension are supported. Fault fields are ``None``
for legacy packets; unknown fault codes retain their numeric value and are
named ``UNKNOWN_<code>``.

Construction starts state reception without acquiring command ownership.
To send references, call ``acquire_control()``, then ``start_motion()``,
and supply cyclic references through ``set_command()``. ``stop_motion()``
ends the reference stream and holds the last FRI reference; it is not a
physical or safety stop. ``recovery()`` explicitly requests recovery of an
owned session after a recoverable bridge fault and does not restart motion.
Use ``close()`` or a ``with`` statement to release ownership and sockets.

``ffs_command()`` forwards non-cyclic text requests to FlexibleFriServer.
Mock FRI injection and administrator owner reset are bridge-restricted
local operations. Protocol constants and binary layouts in this module
must match the bridge's RBU2 version 2 implementation.

Copyright (c) 2026- Jozef Stefan Institute

Authors: Leon Zlajpah.
"""

from __future__ import annotations

import json
import secrets
import socket
import struct
import math
import threading
import time
from dataclasses import dataclass
from collections.abc import Iterable
from typing import Any, Optional, SupportsFloat

HEADER = struct.Struct("<4sHHIQQQ")
COMMAND = struct.Struct("<Q27d")
STATE_LEGACY = struct.Struct("<QQ37d7iI4Q")
STATE = struct.Struct("<QQ37d7iI4Q2I")  # Optional 8-byte fault extension
ACQUIRE, RELEASE, START, STOP, SET_COMMAND = 1, 2, 3, 4, 5
SUBSCRIBE, UNSUBSCRIBE, STATUS, FFS, MOCK_FRI, ADMIN_RESET_OWNER, RECOVERY = 6, 7, 8, 9, 10, 11, 12
STATE_TYPE, RESPONSE, ERROR = 20, 100, 101
FAULT_REASON_NAMES: dict[int, str] = {
    0: "NONE",
    1: "COMMAND_TIMEOUT",
    2: "FRI_STATE_GAP",
    3: "FRI_STEP_FAILURE",
    4: "FRI_WORKER_FAILURE",
    5: "CONTROL_OWNER_DISCONNECTED",
    6: "INVALID_COMMAND_FAULT",
    7: "INVALID_FRI_REFERENCE",
    8: "FRI_SESSION_LOST",
    9: "FRI_CONNECTION_QUALITY",
}


@dataclass(frozen=True)
class FriState:
    """Immutable FRI feedback snapshot with command and fault diagnostics.

    Attributes
    ----------
    sequence : int
        Bridge state sequence number.
    received_ns : int
        Bridge monotonic receive timestamp in nanoseconds, not local arrival
        time. Do not compare it directly with a remote client's clock.
    q, q_ipo : tuple of float
        Seven measured and interpolated joint positions in radians.
    qdot : tuple of float
        Seven estimated joint velocities in rad/s.
    tau_meas, tau_ext : tuple of float
        Seven measured and external joint torques in Nm.
    sample_time : float
        FRI cycle period in seconds.
    tracking_performance : float
        Tracking performance reported by FRI.
    status : tuple of int
        Session, quality, command mode, control mode, safety, operation,
        and drive status codes, in that order.
    valid : int
        Validity mask: bit 0 indicates FRI, bit 1 valid IPO positions,
        and bit 2 valid joint velocity estimates.
    last_received_command_sequence : int
        Most recently received cyclic command sequence.
    last_accepted_command_sequence : int
        Most recently accepted cyclic command sequence.
    last_applied_command_sequence : int
        Most recently applied cyclic command sequence.
    commands_ignored_idle : int
        Number of commands ignored while the bridge was IDLE.
    session_id, motion_id : int
        Ownership session and reference stream identifiers from the header.
    recovery_required : bool or None
        Whether explicit recovery is required; None for legacy state packets.
    fault_reason_code : int or None
        Bridge fault code; None for legacy state packets.
    fault_reason : str or None
        Fault name, ``UNKNOWN_<code>`` for an unrecognized code, or None
        for legacy state packets.
    """

    sequence: int
    received_ns: int
    q: tuple[float, ...]
    q_ipo: tuple[float, ...]
    qdot: tuple[float, ...]
    tau_meas: tuple[float, ...]
    tau_ext: tuple[float, ...]
    sample_time: float
    tracking_performance: float
    status: tuple[int, ...]
    valid: int
    last_received_command_sequence: int
    last_accepted_command_sequence: int
    last_applied_command_sequence: int
    commands_ignored_idle: int
    session_id: int
    motion_id: int
    # None means a legacy bridge packet that does not expose these fields.
    recovery_required: Optional[bool] = None
    fault_reason_code: Optional[int] = None
    fault_reason: Optional[str] = None


def _packet(kind: int, seq: int, session: int, motion: int, payload: bytes = b"") -> bytes:
    """Encode message kind, IDs, and payload as an RBU2 version 2 datagram."""
    return HEADER.pack(b"RBU2", 2, kind, len(payload), seq, session, motion) + payload


def _decode(data: bytes) -> tuple[int, int, int, int, bytes]:
    """Return message kind, sequence, session, motion, and payload.

    Raises
    ------
    ValueError
        The header is truncated or its magic, version, or length is invalid.
    """
    if len(data) < HEADER.size:
        raise ValueError("short UDP datagram")
    magic, version, kind, n, seq, session, motion = HEADER.unpack_from(data)
    if magic != b"RBU2" or version != 2 or n != len(data) - HEADER.size:
        raise ValueError("bad RBU2 header")
    return kind, seq, session, motion, data[HEADER.size :]


class FriUdpClient:
    """
    This class manages a UDP connection to a KUKA robot bridge, handling both
    control commands and state reception. It supports unicast and broadcast
    modes for state updates.

    """

    def __init__(self, hostname: str = "127.0.0.1", port: int = 30100, timeout: float = 0.25, state_port: int = 0, broadcast: bool = False) -> None:
        """
        Open sockets, start state reception, and subscribe in unicast mode.

        Parameters
        ----------
        hostname : str
            UDP bridge IP, not the KUKA robot's IP.
        port : int
            UDP control port, default 30100.
        timeout : float
            Timeout in seconds for each reliable control request/reply attempt.
        state_port : int
            Local state UDP bind port; 0 chooses an ephemeral port for unicast
            subscriptions. For broadcast, bind to bridge's UDP_state_port;
            0 defaults to ``port + 1`` in broadcast mode.
        broadcast : bool
            Set True to listen to broadcast state packets (must match bridge).

        """
        self.address = (hostname, port)
        self._bridge_ip = socket.gethostbyname(hostname)
        self.timeout = timeout
        self.broadcast = broadcast
        if broadcast and state_port == 0:
            state_port = port + 1  # Override for a custom UDP_state_port.
        self.control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.control.bind(("0.0.0.0", 0))
        self.control.settimeout(timeout)
        self.state_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.state_socket.bind(("0.0.0.0", state_port))
        self.state_socket.settimeout(0.1)
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._state: Optional[FriState] = None
        self._closed = False
        self._seq = secrets.randbits(63) or 1
        self._command_seq = 0
        self._ffs_seq = secrets.randbits(62) + (1 << 62)
        self.session_id = 0
        self.motion_id = 0
        self._stream_started = False
        self._reader = threading.Thread(target=self._read_state_loop, daemon=True)
        self._reader.start()
        if not broadcast:
            self.subscribe()

    def _next_seq(self) -> int:
        """
        Increment and return the next non-FFS control request identifier.

        Returns
        -------
        int
            The next sequence number for a control request.
        """
        self._seq += 1
        return self._seq

    def _request(self, kind: int, payload: bytes = b"", retries: int = 5) -> tuple[int, int, bytes]:
        """
        Send a control request and return reply session, motion, and payload.

        ``retries`` is the maximum total number of attempts. Each attempt
        reuses the request identifier and waits up to ``self.timeout``
        seconds. FFS requests use a separate sequence counter.

        Parameters
        ----------
        kind : int
            The type of control request.
        payload : bytes, optional
            The payload for the control request, by default b''.
        retries : int, optional
            Maximum number of attempts for sending the request, by default 5.

        Returns
        -------
        tuple[int, int, bytes]
            A tuple containing the session ID, motion ID, and response payload.

        Raises
        ------
        RuntimeError
            The bridge reports an error or returns an unexpected reply type.
        TimeoutError
            No matching reply arrives within the allowed attempts.
        ValueError
            A received datagram has an invalid RBU2 header.
        """
        with self._lock:
            if kind == FFS:
                self._ffs_seq += 1
                seq = self._ffs_seq
            else:
                seq = self._next_seq()
            packet = _packet(kind, seq, self.session_id, self.motion_id, payload)
            for _ in range(retries):
                self.control.sendto(packet, self.address)
                deadline = time.monotonic() + self.timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self.control.settimeout(remaining)
                    try:
                        raw, source = self.control.recvfrom(9000)
                    except socket.timeout:
                        break
                    if source[0] != socket.gethostbyname(self.address[0]) or source[1] != self.address[1]:
                        continue
                    response_type, response_seq, session, motion, result = _decode(raw)
                    if response_seq != seq:
                        continue
                    if response_type == ERROR:
                        raise RuntimeError(result.decode("utf-8", errors="replace"))
                    if response_type != RESPONSE:
                        raise RuntimeError("unexpected control response")
                    return session, motion, result
            raise TimeoutError(f"RBU2 control request {kind} timed out")

    def subscribe(self) -> None:
        """
        Subscribe the state socket for state datagrams (unicast mode).

        Raises
        ------
        RuntimeError
            If the subscription fails or the state socket is not properly initialized.
        """
        self.state_socket.sendto(_packet(SUBSCRIBE, self._next_seq(), 0, 0), self.address)

    def acquire_control(self) -> int:
        """
        Acquire exclusive command ownership and return the session ID.

        Returns
        -------
        int
            The session ID for the acquired control session.

        Raises
        ------
        RuntimeError
            This client already owns a session or the bridge rejects acquisition.
        ValueError
            The reply does not contain an eight-byte session ID.
        """
        if self.session_id:
            raise RuntimeError("already acquired")
        _, _, data = self._request(ACQUIRE)
        if len(data) != 8:
            raise ValueError("bad ACQUIRE reply")
        self.session_id = struct.unpack("<Q", data)[0]
        self.motion_id = 0
        self._command_seq = 0
        return self.session_id

    def admin_reset_owner(self, token: str) -> None:
        """
        Release an orphaned IDLE owner through a local authorized bridge.

        Parameters
        ----------
        token : str
            64-character hexadecimal administrator token. Invoke only from
            the bridge host through ``127.0.0.1``; remote UDP is rejected.

        Raises
        ------
        RuntimeError
            Authorization fails, control is ACTIVE, or a fault is latched.
            Also raised for a non-local bridge or an existing local session.
        ValueError
            The token is not exactly 64 hexadecimal characters.
        """
        if self._bridge_ip != "127.0.0.1":
            raise RuntimeError("admin recovery requires a localhost bridge connection")
        if self.session_id or self.motion_id:
            raise RuntimeError("release your own session normally before admin recovery")
        if len(token) != 64 or any(c not in "0123456789abcdefABCDEF" for c in token):
            raise ValueError("administrator token must be exactly 64 hex characters")
        self._request(ADMIN_RESET_OWNER, token.encode("ascii"))

    def recovery(self) -> None:
        """
        Explicitly recover an owned session after a recoverable bridge fault.

        The bridge checks current FRI health, invalidates the previous motion
        and its command sequences, and returns to IDLE. This is not a robot
        safety stop and does not start a new motion.

        Raises
        ------
        RuntimeError
            Session is stale or FRI/safety conditions prohibit recovery.
        """
        if not self.session_id:
            raise RuntimeError("ACQUIRE_CONTROL required before RECOVERY")
        self._request(RECOVERY)
        self.motion_id = 0
        self._command_seq = 0

    def release_control(self) -> None:
        """Release ownership and clear local IDs; do nothing without a session."""
        if not self.session_id:
            return
        self._request(RELEASE)
        self.session_id = 0
        self.motion_id = 0

    def start_motion(self) -> int:
        """Start a reference stream and return its motion ID.

        Reset the cyclic command sequence after a successful start.

        Raises
        ------
        RuntimeError
            Control has not been acquired or the bridge rejects the request.
        ValueError
            The reply does not contain an eight-byte motion ID.
        """
        if not self.session_id:
            raise RuntimeError("ACQUIRE required")
        _, _, result = self._request(START)
        if len(result) != 8:
            raise ValueError("bad START reply")
        self.motion_id = struct.unpack("<Q", result)[0]
        self._command_seq = 0
        return self.motion_id

    def stop_motion(self) -> None:
        """
        End the reference stream and HOLD last sent FRI reference.

        This does NOT safely or physically stop a moving robot.
        """
        self._request(STOP)
        self.motion_id = 0

    def set_command(self, q: Iterable[SupportsFloat], qdot: Optional[Iterable[SupportsFloat]] = None, tau: Optional[Iterable[SupportsFloat]] = None, wrench: Optional[Iterable[SupportsFloat]] = None) -> int:
        """
        Send one cyclic reference without waiting for acknowledgement.

        Parameters
        ----------
        q : iterable of float
            Seven joint positions in radians.
        qdot : iterable of float, optional
            Seven joint velocities in rad/s; defaults to zeros.
        tau : iterable of float, optional
            Seven joint torques in Nm; defaults to zeros.
        wrench : iterable of float, optional
            Cartesian forces Fx, Fy, Fz in N followed by torques Mx, My, Mz
            in Nm; defaults to zeros.

        Returns
        -------
        int
            Sent command sequence number, not confirmation of application.

        Raises
        ------
        RuntimeError
            No acquired session or active motion exists.
        ValueError
            A vector has an incorrect length or a value cannot become a float.
        """
        if not self.session_id or not self.motion_id:
            raise RuntimeError("start_motion() is required")
        q = tuple(float(x) for x in q)
        qdot = (0.0,) * 7 if qdot is None else tuple(float(x) for x in qdot)
        tau = (0.0,) * 7 if tau is None else tuple(float(x) for x in tau)
        wrench = (0.0,) * 6 if wrench is None else tuple(float(x) for x in wrench)
        if tuple(map(len, (q, qdot, tau, wrench))) != (7, 7, 7, 6):
            raise ValueError("expected q/qdot/tau length 7 and wrench length 6")
        with self._lock:
            self._command_seq += 1
            seq = self._command_seq
            payload = COMMAND.pack(seq, *(q + qdot + tau + wrench))
            self.control.sendto(_packet(SET_COMMAND, seq, self.session_id, self.motion_id, payload), self.address)
            return seq

    def get_status(self) -> dict[str, Any]:
        """
        Request bridge diagnostics and return the decoded JSON object.

        Returns
        -------
        dict[str, Any]
            Decoded JSON object containing bridge diagnostics.
        """
        _, _, result = self._request(STATUS)
        return json.loads(result)

    def set_mock_fri(self, *, session: Optional[int] = None, quality: Optional[int] = None, connected: Optional[bool] = None, measured_q: Optional[Iterable[SupportsFloat]] = None, reset: bool = False) -> None:
        """
        Inject mock FRI status locally; rejected by real/non-loopback bridge.

        Parameters
        ----------
        session : int, optional
            Mock FRI session status code. None omits this field from the request.
        quality : int, optional
            Mock connection quality code. None omits this field from the request.
        connected : bool, optional
            Mock connection state. None omits this field from the request.
        measured_q : iterable of float, optional
            Seven measured joint positions in radians. The bridge permits
            these only together with ``connected=False``.
        reset : bool, optional
            Request reset of mock overrides to automatic behavior.

        Raises
        ------
        ValueError
            No injection or reset was specified.
        RuntimeError
            The bridge rejects the injection.
        """
        values: dict[str, Any] = {"reset": True} if reset else {}
        if session is not None:
            values["session"] = int(session)
        if quality is not None:
            values["quality"] = int(quality)
        if connected is not None:
            values["connected"] = bool(connected)
        if measured_q is not None:
            values["measured_q"] = list(map(float, measured_q))
        if not values:
            raise ValueError("specify at least one mock injection")
        self._request(MOCK_FRI, json.dumps(values).encode("utf-8"))

    def ffs_command(self, command: str) -> str:
        """
        Forward a UTF-8 FlexibleFriServer command and return its text reply.

        Allow up to approximately 45 seconds for Sunrise FFS operations,
        retransmitting with the same request ID for idempotent delivery.

        Parameters
        ----------
        command : str
            The UTF-8 command to send to the FlexibleFriServer.

        Returns
        -------
        str
            The text reply from the FlexibleFriServer.
        """
        # FFS can recreate the Sunrise FRI session (several seconds). The
        # ordinary short UDP request timeout must not bound this operation.
        # _request keeps the same request sequence across retransmissions.
        retries = max(1, math.ceil(45.0 / self.timeout))
        _, _, result = self._request(FFS, command.encode("utf-8"), retries=retries)
        return result.decode("utf-8")

    def _read_state_loop(self) -> None:
        """
        Cache legacy or extended bridge states until closed.

        Ignore invalid packets, other source IPs, and packets whose header
        sequence and bridge timestamp both fail to advance.

        Raises
        ------
        RuntimeError
            If the state socket encounters an unrecoverable error.
        """
        last_sequence = -1
        last_received_ns = 0
        while not self._closed:
            try:
                raw, source = self.state_socket.recvfrom(9000)
                if source[0] != self._bridge_ip:
                    continue
                kind, seq, session, motion, payload = _decode(raw)
                if kind != STATE_TYPE or len(payload) not in (STATE.size, STATE_LEGACY.size):
                    continue
                extended = len(payload) == STATE.size
                fields = (STATE if extended else STATE_LEGACY).unpack(payload)
                code = fields[52] if extended else None
                if seq <= last_sequence and fields[1] <= last_received_ns:
                    continue
                state = FriState(
                    sequence=fields[0],
                    received_ns=fields[1],
                    q=fields[2:9],
                    q_ipo=fields[9:16],
                    qdot=fields[16:23],
                    tau_meas=fields[23:30],
                    tau_ext=fields[30:37],
                    sample_time=fields[37],
                    tracking_performance=fields[38],
                    status=fields[39:46],
                    valid=fields[46],
                    last_received_command_sequence=fields[47],
                    last_accepted_command_sequence=fields[48],
                    last_applied_command_sequence=fields[49],
                    commands_ignored_idle=fields[50],
                    session_id=session,
                    motion_id=motion,
                    recovery_required=bool(fields[51] & 1) if extended else None,
                    fault_reason_code=code,
                    fault_reason=FAULT_REASON_NAMES.get(code, f"UNKNOWN_{code}") if extended else None,
                )
                with self._state_lock:
                    self._state = state
                last_sequence = seq
                last_received_ns = state.received_ns
            except (socket.timeout, ValueError, struct.error, OSError):
                continue

    def get_state(self) -> Optional[FriState]:
        """
        Return the newest received state, or None until the first datagram.

        Returns
        -------
        FriState or None
            The most recently received FRI state, or None if no state has been received yet.
        """
        with self._state_lock:
            return self._state

    def get_cached_fault(self) -> Optional[dict[str, bool | int | str | None]]:
        """
        Return last asynchronously received bridge fault flags, without UDP requests.
        Individual fields are ``None`` when connected to a legacy bridge without the optional
        STATE extension.
        This is a cached observation, not a fresh synchronous STATUS query.

        Returns
        -------
        dict[str, bool | int | str | None] or None
            A dictionary containing the cached fault information, or None if no state has been
            received yet. Recovery flag, fault code and name, state sequence, and bridge
            receive timestamp under the keys ``recovery_required``, ``fault_reason_code``,
            ``fault_reason``, ``state_sequence``, and ``received_ns``. Unknown codes use the
            name ``UNKNOWN_<code>``.
        """
        with self._state_lock:
            state = self._state
        if state is None:
            return None
        return {
            "recovery_required": state.recovery_required,
            "fault_reason_code": state.fault_reason_code,
            "fault_reason": state.fault_reason,
            "state_sequence": state.sequence,
            "received_ns": state.received_ns,
        }

    def close(self) -> None:
        """
        Unsubscribe, end motion, release ownership, and close both sockets.

        Communication failures during stop and release are tolerated.
        Repeated calls do nothing. Ending motion holds the last reference;
        it is not a physical or safety stop.
        """
        if self._closed:
            return
        try:
            if not self.broadcast:
                try:
                    self.state_socket.sendto(_packet(UNSUBSCRIBE, self._next_seq(), 0, 0), self.address)
                except OSError:
                    pass
            if self.session_id and self.motion_id:
                try:
                    self.stop_motion()
                except (OSError, RuntimeError, TimeoutError):
                    pass  # Try to release ownership even after a latched fault.
            if self.session_id:
                try:
                    self.release_control()
                except (OSError, RuntimeError, TimeoutError):
                    pass
        finally:
            self._closed = True
            self.control.close()
            self.state_socket.close()
            self._reader.join(timeout=0.3)

    def __enter__(self) -> FriUdpClient:
        """
        Return this client for use in a ``with`` statement.
        """
        return self

    def __exit__(self, *args: object) -> None:
        """
        Close the client on context exit without suppressing exceptions.
        """
        self.close()
