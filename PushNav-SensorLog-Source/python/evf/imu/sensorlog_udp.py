"""SensorLog UDP receiver with bounded reassembly for fragmented JSON records.

SensorLog (Bernd Thomas) streams flat per-sample JSON objects over UDP. Some
records exceed the application's datagram payload size and arrive as multiple
datagrams. This module reassembles only syntactically complete JSON objects;
incomplete, expired, or malformed fragments are discarded rather than being
misread as fresh sensor samples.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import socket
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class _PeerBuffer:
    data: bytearray = field(default_factory=bytearray)
    updated_at: float = 0.0


class SensorLogJsonReassembler:
    """Incrementally reassemble concatenated JSON objects for each UDP peer."""

    def __init__(
        self,
        *,
        max_buffer_bytes: int = 65_536,
        fragment_timeout_s: float = 0.75,
    ) -> None:
        if max_buffer_bytes < 1024:
            raise ValueError("max_buffer_bytes must be at least 1024")
        if fragment_timeout_s <= 0:
            raise ValueError("fragment_timeout_s must be positive")
        self.max_buffer_bytes = int(max_buffer_bytes)
        self.fragment_timeout_s = float(fragment_timeout_s)
        self._peers: dict[tuple[str, int], _PeerBuffer] = {}
        self._decoder = json.JSONDecoder()
        self.expired_fragments = 0
        self.oversize_fragments = 0
        self.discarded_prefix_bytes = 0

    def expire(self, now: float | None = None) -> int:
        """Drop partial records whose next fragment did not arrive in time."""
        current = time.monotonic() if now is None else float(now)
        expired = [
            peer for peer, state in self._peers.items()
            if state.data and current - state.updated_at > self.fragment_timeout_s
        ]
        for peer in expired:
            del self._peers[peer]
        self.expired_fragments += len(expired)
        return len(expired)

    def feed(
        self,
        peer: tuple[str, int],
        datagram: bytes,
        *,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return complete JSON objects emitted by this datagram.

        A new object opener arriving while a prior object is incomplete means
        that at least one UDP fragment was lost or the sender restarted. The
        incomplete object is discarded and the new object is used as a fresh
        boundary. A leading tail fragment (for example, when listening starts
        halfway through a record) is ignored until the next top-level '{'.
        """
        if not isinstance(datagram, (bytes, bytearray)):
            raise TypeError("datagram must be bytes")
        if not datagram:
            return []
        current = time.monotonic() if now is None else float(now)
        state = self._peers.setdefault(peer, _PeerBuffer())

        if state.data and current - state.updated_at > self.fragment_timeout_s:
            state.data.clear()
            self.expired_fragments += 1

        incoming = bytes(datagram).rstrip(b"\x00")
        if not incoming:
            return []

        # The prior buffer is always incomplete (complete objects are removed
        # below). A new top-level object start therefore marks a lost fragment.
        if state.data and incoming.lstrip().startswith(b"{"):
            state.data.clear()

        if not state.data:
            start = incoming.find(b"{")
            if start < 0:
                self.discarded_prefix_bytes += len(incoming)
                state.updated_at = current
                return []
            if start:
                self.discarded_prefix_bytes += start
                incoming = incoming[start:]

        state.data.extend(incoming)
        state.updated_at = current
        if len(state.data) > self.max_buffer_bytes:
            state.data.clear()
            self.oversize_fragments += 1
            return []

        records: list[dict[str, Any]] = []
        while state.data:
            # Strip transport whitespace between adjacent JSON objects.
            while state.data and state.data[0] in b" \t\r\n":
                del state.data[0]
            if not state.data:
                break

            if state.data[0] != ord("{"):
                next_start = state.data.find(b"{")
                if next_start < 0:
                    self.discarded_prefix_bytes += len(state.data)
                    state.data.clear()
                    break
                self.discarded_prefix_bytes += next_start
                del state.data[:next_start]

            try:
                text = state.data.decode("utf-8")
            except UnicodeDecodeError as exc:
                # An incomplete final UTF-8 code point is a normal fragment
                # boundary. Other decode failures cannot produce a valid record.
                if exc.reason == "unexpected end of data":
                    break
                state.data.clear()
                break

            try:
                value, end = self._decoder.raw_decode(text)
            except json.JSONDecodeError:
                # Keep the partial object until another fragment arrives or the
                # bounded timeout expires. Never emit a partially parsed record.
                break

            consumed = len(text[:end].encode("utf-8"))
            del state.data[:consumed]
            if isinstance(value, dict):
                records.append(value)

        if len(state.data) > self.max_buffer_bytes:
            state.data.clear()
            self.oversize_fragments += 1
        if not state.data:
            self._peers.pop(peer, None)
        return records


class SensorLogUDPReceiver:
    """Background UDP listener that feeds complete SensorLog objects to a service."""

    def __init__(
        self,
        service,
        *,
        host: str = "0.0.0.0",
        port: int = 8766,
        max_datagram_bytes: int = 65_535,
        fragment_timeout_s: float = 0.75,
    ) -> None:
        if not 0 <= int(port) <= 65_535:
            raise ValueError("UDP port must be between 0 and 65535")
        self.service = service
        # The existing WebSocket status payload reads IPhoneMotionService.status().
        # Link this listener there so transport counters are visible without a
        # separate UI or protocol path.
        try:
            service._sensorlog_udp_receiver = self
        except Exception:
            pass
        self.host = str(host)
        self.port = int(port)
        self.max_datagram_bytes = int(max_datagram_bytes)
        self.reassembler = SensorLogJsonReassembler(
            fragment_timeout_s=fragment_timeout_s
        )
        self._socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._error: str | None = None
        self._datagrams_received = 0
        self._records_received = 0
        self._records_accepted = 0
        self._records_rejected = 0
        self._last_sender: str | None = None
        self._last_receive_monotonic: float | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if self.running:
            return True
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
            sock.settimeout(0.20)
        except OSError as exc:
            sock.close()
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
            logger.error(
                "SensorLog UDP receiver could not bind %s:%d: %s",
                self.host, self.port, exc,
            )
            return False

        self._socket = sock
        self.port = int(sock.getsockname()[1])
        self._stop.clear()
        with self._lock:
            self._error = None
        self._thread = threading.Thread(
            target=self._run,
            name="PushNav-SensorLog-UDP",
            daemon=True,
        )
        self._thread.start()
        logger.info("SensorLog UDP receiver listening on %s:%d", self.host, self.port)
        return True

    def _run(self) -> None:
        sock = self._socket
        if sock is None:
            return
        while not self._stop.is_set():
            try:
                packet, address = sock.recvfrom(self.max_datagram_bytes)
            except socket.timeout:
                self.reassembler.expire()
                continue
            except OSError as exc:
                if not self._stop.is_set():
                    with self._lock:
                        self._error = f"{type(exc).__name__}: {exc}"
                    logger.exception("SensorLog UDP socket failed")
                break

            received_mono = time.monotonic()
            received_wall = time.time()
            with self._lock:
                self._datagrams_received += 1
                self._last_sender = f"{address[0]}:{address[1]}"
                self._last_receive_monotonic = received_mono

            try:
                records = self.reassembler.feed(address, packet, now=received_mono)
            except (TypeError, ValueError):
                with self._lock:
                    self._records_rejected += 1
                continue

            for record in records:
                with self._lock:
                    self._records_received += 1
                try:
                    accepted = self.service.ingest_sensorlog_record(
                        record,
                        received_wall_time=received_wall,
                        received_monotonic=received_mono,
                    )
                except (ValueError, TypeError, KeyError) as exc:
                    with self._lock:
                        self._records_rejected += 1
                    logger.debug("Rejected SensorLog UDP record: %s", exc)
                    continue
                except Exception:
                    with self._lock:
                        self._records_rejected += 1
                    logger.exception("SensorLog record processing failed")
                    continue
                if accepted:
                    with self._lock:
                        self._records_accepted += 1

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        sock, self._socket = self._socket, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(0.0, float(timeout)))
            if not thread.is_alive():
                self._thread = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": True,
                "listening": self.running,
                "host": self.host,
                "port": self.port,
                "datagrams_received": self._datagrams_received,
                "records_reassembled": self._records_received,
                "records_accepted": self._records_accepted,
                "records_rejected": self._records_rejected,
                "last_sender": self._last_sender,
                "receive_age_s": (
                    round(max(0.0, time.monotonic() - self._last_receive_monotonic), 3)
                    if self._last_receive_monotonic is not None else None
                ),
                "pending_fragment_peers": len(self.reassembler._peers),
                "expired_fragments": self.reassembler.expired_fragments,
                "oversize_fragments": self.reassembler.oversize_fragments,
                "error": self._error,
            }
