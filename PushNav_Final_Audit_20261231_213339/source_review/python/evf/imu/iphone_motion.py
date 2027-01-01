"""iPhone motion ingestion for Sensor Logger HTTP and SensorLog UDP.

Sensor Logger HTTP batches use Unix-nanosecond event stamps. SensorLog UDP
records use flat Core Motion fields, including motionTimestamp_sinceReboot
and motionQuaternionW/X/Y/Z. Both are normalized into the host monotonic time
domain for camera-frame interpolation. Celestial propagation still requires
the existing plate-solve alignment.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hmac
import json
import math
import re
from datetime import datetime
from pathlib import Path
import secrets
import threading
import time
from typing import Any


_G = 9.80665
_MAX_GAP_US = 250_000
_INTERPOLATION_GAP_US = 250_000
_HISTORY_MAX = 20_000


# PUSHNAV_SENSORLOG_TIMEBASE_DIAGNOSTICS_V1
def _sensorlog_timebase_diagnostics(
    *,
    uptime_s: float,
    logging_epoch: float | None,
    received_wall_time: float,
    received_monotonic: float,
    precision: int | None,
) -> dict:
    """Report both clock estimates without guessing one-way UDP latency."""
    uptime = float(uptime_s)
    wall = float(received_wall_time)
    mono = float(received_monotonic)

    if not all(math.isfinite(v) for v in (uptime, wall, mono)):
        raise ValueError("SensorLog timebase inputs must be finite")

    result = {
        "uptime_arrival_offset_s": mono - uptime,
        "logging_epoch_candidate_offset_s": None,
        "logging_to_receive_lag_s": None,
        "logging_time_resolution_s": None,
    }

    if logging_epoch is not None:
        epoch = float(logging_epoch)
        if not math.isfinite(epoch):
            raise ValueError("SensorLog logging epoch must be finite")

        result["logging_epoch_candidate_offset_s"] = (
            (mono - wall) + (epoch - uptime)
        )
        result["logging_to_receive_lag_s"] = wall - epoch

    if precision is not None:
        digits = int(precision)
        if digits < 0 or digits > 9:
            raise ValueError("SensorLog loggingTime precision is out of range")
        result["logging_time_resolution_s"] = 0.5 * (10.0 ** -digits)

    return result


@dataclass(frozen=True)
class IPhoneRawSample:
    """Small compatibility view used by the existing PushNav IMU telemetry."""
    accel_g: tuple[float, float, float]
    gyro_dps: tuple[float, float, float]


@dataclass(frozen=True)
class _Record:
    # time_us is the phone event timestamp mapped into Windows monotonic time.
    time_us: int
    quaternion: tuple[float, float, float, float]  # w, x, y, z; phone -> reference
    euler_rad: tuple[float, float, float]           # roll, pitch, yaw
    raw_sample: IPhoneRawSample
    continuity_id: int
    # Actual Windows monotonic time at which the containing HTTP batch arrived.
    http_received_at_monotonic: float


@dataclass(frozen=True)
class IPhoneSnapshot:
    attitude: Any
    quaternion: tuple[float, float, float, float]
    device_time_us: int
    # Backward-compatible alias: this is EVENT time mapped to host monotonic,
    # not the time the HTTP request arrived.
    received_at_monotonic: float
    raw_sample: IPhoneRawSample
    continuity_id: int = 0
    event_time_monotonic: float | None = None
    http_received_at_monotonic: float | None = None


def _q_normalize(q):
    n = math.sqrt(sum(float(x) * float(x) for x in q))
    if not math.isfinite(n) or n < 1e-8:
        raise ValueError("invalid orientation quaternion")
    return tuple(float(x) / n for x in q)


def _q_to_matrix(q):
    w, x, y, z = _q_normalize(q)
    return (
        (1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)),
        (2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)),
        (2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)),
    )


def _matmul(a, b):
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3))
        for r in range(3)
    )


def _matrix_to_q(m):
    # Numerically stable conversion for proper rotation matrices.
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = (0.25*s, (m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s,
             (m[1][0]-m[0][1])/s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(max(1e-15, 1.0+m[0][0]-m[1][1]-m[2][2])) * 2
        q = ((m[2][1]-m[1][2])/s, 0.25*s, (m[0][1]+m[1][0])/s,
             (m[0][2]+m[2][0])/s)
    elif m[1][1] > m[2][2]:
        s = math.sqrt(max(1e-15, 1.0+m[1][1]-m[0][0]-m[2][2])) * 2
        q = ((m[0][2]-m[2][0])/s, (m[0][1]+m[1][0])/s, 0.25*s,
             (m[1][2]+m[2][1])/s)
    else:
        s = math.sqrt(max(1e-15, 1.0+m[2][2]-m[0][0]-m[1][1])) * 2
        q = ((m[1][0]-m[0][1])/s, (m[0][2]+m[2][0])/s,
             (m[1][2]+m[2][1])/s, 0.25*s)
    return _q_normalize(q)


def _validate_rotation(m):
    if len(m) != 3 or any(len(row) != 3 for row in m):
        raise ValueError("phone_from_telescope must be a 3x3 matrix")
    rows = tuple(tuple(float(v) for v in row) for row in m)
    if not all(math.isfinite(v) for row in rows for v in row):
        raise ValueError("phone_from_telescope contains non-finite values")
    for i in range(3):
        for j in range(3):
            dot = sum(rows[i][k] * rows[j][k] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-3:
                raise ValueError("phone_from_telescope must be orthonormal")
    det = (
        rows[0][0]*(rows[1][1]*rows[2][2]-rows[1][2]*rows[2][1])
        - rows[0][1]*(rows[1][0]*rows[2][2]-rows[1][2]*rows[2][0])
        + rows[0][2]*(rows[1][0]*rows[2][1]-rows[1][1]*rows[2][0])
    )
    if abs(det - 1.0) > 1e-3:
        raise ValueError("phone_from_telescope must have determinant +1")
    return rows


class IPhoneMotionService:
    """Thread-safe Sensor Logger receiver and timestamped quaternion history."""

    is_iphone_motion_source = True

    def __init__(self, config_dir: Path):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)


        self._lock = threading.RLock()
        self._history: deque[_Record] = deque(maxlen=_HISTORY_MAX)
        self._counts = Counter()
        self._last_receive_monotonic: float | None = None
        self._last_event_time_us: int | None = None
        self._continuity_id = 0
        self._last_accel = (0.0, 0.0, 0.0)
        self._last_gyro = (0.0, 0.0, 0.0)
        self._latest_sensor_values = {}
        self._orientation_transform = None  # phone <- telescope
        self._quaternion_conjugate = False
        self._first_euler = None
        self._running = False
        self._last_batch_records = 0
        self._push_token = secrets.token_urlsafe(24)
        self._transport = "waiting"
        self._timestamp_source = "waiting"
        self._timestamp_uncertainty_s: float | None = None
        self._sensorlog_uptime_offset_s: float | None = None
        # PUSHNAV_FIXED_SENSORLOG_PHONE_HOST_OFFSET_V3
        self._sensorlog_offset_method = "waiting"
        self._sensorlog_last_uptime_s: float | None = None
        self._sensorlog_last_logging_to_receive_s: float | None = None
        self._sensorlog_last_logging_epoch_candidate_offset_s: float | None = None
        self._sensorlog_last_uptime_arrival_offset_s: float | None = None
        self._sensorlog_logging_time_resolution_s: float | None = None
        self._sensorlog_reference_frame: str | None = None
        self._sensorlog_gap_count = 0
        self._sensorlog_last_gap_s: float | None = None
        self._sensorlog_out_of_order_count = 0
        self._sensorlog_records = 0
        self._sensorlog_udp_receiver = None
        # Four-timestamp NTP-style mapping: host_monotonic = phone_clock + offset.
        self._clock_samples = deque(maxlen=9)

    def start(self) -> bool:
        """Start a new receiver session with a newly calculated phone clock offset.

        The first precise SensorLog loggingTime record establishes this
        session's phone-uptime-to-Windows-monotonic mapping. Never reuse an
        offset from a previous PushNav run. The verified orientation transform
        and external plate-solve alignment are deliberately preserved.
        """
        with self._lock:
            # Discard only the previous streaming session's time history.
            # Do not change _orientation_transform or the plate-solve anchor.
            self._history.clear()
            self._last_receive_monotonic = None
            self._last_event_time_us = None
            self._last_batch_records = 0

            # A fresh offset is established from this session's first record.
            self._sensorlog_uptime_offset_s = None
            self._sensorlog_offset_method = "waiting for first session record"
            self._sensorlog_last_uptime_s = None
            self._sensorlog_last_logging_to_receive_s = None
            self._sensorlog_last_logging_epoch_candidate_offset_s = None
            self._sensorlog_last_uptime_arrival_offset_s = None
            self._sensorlog_logging_time_resolution_s = None
            self._timestamp_source = "waiting for SensorLog session clock"
            self._timestamp_uncertainty_s = None

            # Session-specific transport diagnostics restart cleanly.
            self._sensorlog_gap_count = 0
            self._sensorlog_last_gap_s = None
            self._sensorlog_out_of_order_count = 0
            self._sensorlog_records = 0
            self._transport = "waiting"

            self._running = True
        return True

    def stop(self) -> None:
        self._running = False

    @property
    def push_token(self) -> str:
        """Random per-process token for clients that support authenticated push."""
        return self._push_token

    def authenticate(self, token: str | None) -> bool:
        """Constant-time comparison for optional HTTP push authentication."""
        return isinstance(token, str) and hmac.compare_digest(token, self._push_token)

    @property
    def sensor_mapping_verified(self) -> bool:
        with self._lock:
            return self._orientation_transform is not None

    @property
    def stream(self):
        # Sensor-sweep workflow is intentionally not used for the fused phone
        # orientation source. Phone alignment is learned from plate-solve pairs.
        return None


    @property
    def phone_from_telescope(self):
        with self._lock:
            return self._orientation_transform

    def set_orientation_transform(self, phone_from_telescope, conjugate=False) -> None:
        matrix = _validate_rotation(phone_from_telescope)
        with self._lock:
            self._orientation_transform = matrix
            self._quaternion_conjugate = bool(conjugate)

    def _effective_quaternion(self, record: _Record):
        q = record.quaternion
        with self._lock:
            transform = self._orientation_transform
            conjugate = self._quaternion_conjugate
        if conjugate:
            q = (q[0], -q[1], -q[2], -q[3])
        if transform is not None:
            q = _matrix_to_q(_matmul(_q_to_matrix(q), transform))
        return q

    def _snapshot(self, record: _Record):
        from evf.imu.estimator import Attitude

        roll, pitch, yaw = record.euler_rad
        q = self._effective_quaternion(record)
        # UI angles are diagnostics only. Celestial propagation uses q.
        roll_deg, pitch_deg, yaw_deg = (math.degrees(v) for v in (roll, pitch, yaw))
        if self._first_euler is None:
            self._first_euler = (roll_deg, pitch_deg, yaw_deg)
        base = self._first_euler
        yaw_rel = (yaw_deg - base[2] + 180.0) % 360.0 - 180.0
        pitch_rel = (pitch_deg - base[1] + 180.0) % 360.0 - 180.0
        attitude = Attitude(
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            yaw_relative_deg=yaw_rel,
            altitude_relative_deg=pitch_rel,
            azimuth_relative_deg=yaw_rel,
            yaw_drift_warning=False,
            sample_age_s=max(
                0.0, time.monotonic() - record.time_us / 1_000_000.0
            ),
            accel_correction_used=True,
            reference_initialized=True,
        )
        event_time = record.time_us / 1_000_000.0
        return IPhoneSnapshot(
            attitude=attitude,
            quaternion=q,
            device_time_us=record.time_us,
            received_at_monotonic=event_time,
            raw_sample=record.raw_sample,
            continuity_id=record.continuity_id,
            event_time_monotonic=event_time,
            http_received_at_monotonic=record.http_received_at_monotonic,
        )

    @property
    def latest_snapshot(self):
        with self._lock:
            record = self._history[-1] if self._history else None
        return self._snapshot(record) if record else None

    @property
    def latest_attitude(self):
        snapshot = self.latest_snapshot
        return snapshot.attitude if snapshot else None

    @property
    def orientation_history(self):
        with self._lock:
            records = tuple(self._history)
        return tuple(self._snapshot(r) for r in records)

    def orientation_at_host_time(self, host_monotonic: float, max_gap_us=30_000):
        target = int(round(float(host_monotonic) * 1_000_000))
        with self._lock:
            records = tuple(self._history)
            current_epoch = self._continuity_id
        previous = None
        for record in records:
            if previous is not None:
                if record.time_us <= previous.time_us:
                    continue
                if previous.time_us <= target <= record.time_us:
                    gap = record.time_us - previous.time_us
                    if gap > max_gap_us or previous.continuity_id != record.continuity_id:
                        return None
                    if record.continuity_id != current_epoch:
                        return None
                    fraction = (target - previous.time_us) / gap
                    q0 = self._effective_quaternion(previous)
                    q1 = self._effective_quaternion(record)
                    # SLERP, shortest path, scalar-first.
                    dot = sum(a*b for a, b in zip(q0, q1))
                    if dot < 0:
                        q1 = tuple(-v for v in q1)
                        dot = -dot
                    dot = max(-1.0, min(1.0, dot))
                    if dot > 0.9995:
                        q = _q_normalize(tuple(a + fraction*(b-a) for a,b in zip(q0,q1)))
                    else:
                        theta = math.acos(dot)
                        den = math.sin(theta)
                        q = _q_normalize(tuple(
                            math.sin((1-fraction)*theta)/den*a +
                            math.sin(fraction*theta)/den*b
                            for a,b in zip(q0,q1)
                        ))
                    return target, q
            elif record.time_us == target:
                if record.continuity_id != current_epoch:
                    return None
                return target, self._effective_quaternion(record)
            previous = record
        return None

    def complete_clock_sync(self, *, client_send_s, host_receive_s, host_send_s, client_receive_s, clock_domain="uptime"):
        """Accept one four-timestamp exchange and retain the lowest-RTT mapping.

        offset is host_monotonic - phone_clock. Network asymmetry contributes
        uncertainty; it is never hidden by substituting HTTP receive time.
        """
        values = tuple(float(v) for v in (client_send_s, host_receive_s, host_send_s, client_receive_s))
        if not all(math.isfinite(v) for v in values):
            raise ValueError("clock handshake timestamps must be finite")
        p1, h2, h3, p4 = values
        if clock_domain not in ("uptime", "unix"):
            raise ValueError("clock_domain must be 'uptime' or 'unix'")
        elapsed_phone = p4 - p1
        elapsed_host = h3 - h2
        network_delay = elapsed_phone - elapsed_host
        if elapsed_phone < 0 or elapsed_host < 0 or network_delay < -0.005 or network_delay > 2.0:
            raise ValueError("clock handshake round-trip timing is invalid")
        network_delay = max(0.0, network_delay)
        offset = ((h2 - p1) + (h3 - p4)) / 2.0
        uncertainty = network_delay / 2.0 + 0.002
        sample = {"offset_s": offset, "uncertainty_s": uncertainty,
                  "round_trip_s": network_delay, "clock_domain": clock_domain,
                  "updated_monotonic": h3}
        with self._lock:
            if self._clock_samples and self._clock_samples[-1]["clock_domain"] != clock_domain:
                self._clock_samples.clear()
            self._clock_samples.append(sample)
            best = min(self._clock_samples, key=lambda x: x["uncertainty_s"])
            self._clock_mapping = dict(best)
            self._clock_mapping["sample_count"] = len(self._clock_samples)
        return dict(self._clock_mapping)

    def clock_status(self):
        with self._lock:
            return dict(getattr(self, "_clock_mapping", {}))

    def _phone_time_to_host_monotonic(self, phone_time_s, domain):
        with self._lock:
            mapping = dict(getattr(self, "_clock_mapping", {}))
        if not mapping or mapping.get("clock_domain") != domain:
            return None
        # Require <=10 ms estimated uncertainty for 100 Hz callback pairing.
        # The estimate is half the measured network RTT plus a 2 ms floor;
        # asymmetric Wi-Fi delay can still add error, so this is a qualification
        # bound, not a mathematical guarantee.
        if float(mapping.get("uncertainty_s", float("inf"))) > 0.010:
            return None
        # A mapping older than 60 seconds is not trusted for live propagation.
        if time.monotonic() - mapping.get("updated_monotonic", 0.0) > 60.0:
            return None
        return float(phone_time_s) + float(mapping["offset_s"])

    # PUSHNAV_RADEC_PATCH_V1: exposes phone event-time lag without masking stale samples.
    def ingest_payload(self, body: dict, received_wall_time=None, received_monotonic=None):
        if not self._running:
            raise RuntimeError("iPhone motion receiver is not running")
        payload = body.get("payload") if isinstance(body, dict) else None
        if not isinstance(payload, list):
            raise ValueError("Expected Sensor Logger JSON with a flat 'payload' array")
        if len(payload) > 20_000:
            raise ValueError("Sensor batch exceeds 20000 records")
        wall = time.time() if received_wall_time is None else float(received_wall_time)
        mono = time.monotonic() if received_monotonic is None else float(received_monotonic)
        self._transport = "Sensor Logger HTTP"
        self._timestamp_source = "Sensor Logger Unix nanosecond event time"
        parsed = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            stamp = item.get("time")
            values = item.get("values")
            if not isinstance(name, str) or not isinstance(stamp, (int, float)) or not isinstance(values, dict):
                continue
            # Sensor Logger timestamps are Unix nanoseconds (verified against
            # the uploaded capture's 2026-12-21 epoch timestamps).
            if not (1e18 <= float(stamp) <= 1e20):
                continue
            parsed.append((int(stamp), name, values))
        parsed.sort(key=lambda row: row[0])
        accepted = 0
        orientation_seen = False
        with self._lock:
            self._last_receive_monotonic = mono
            for stamp_ns, name, values in parsed:
                self._counts[name] += 1
                phone_epoch_s = stamp_ns / 1e9
                event_mono = self._phone_time_to_host_monotonic(phone_epoch_s, "unix")
                if event_mono is None:
                    # Legacy one-way mapping retained for diagnostics only; it
                    # does not become trusted merely because HTTP just arrived.
                    event_mono = mono + (phone_epoch_s - wall)
                event_us = int(round(event_mono * 1e6))
                if name == "accelerometer":
                    try:
                        self._last_accel = tuple(float(values[k]) / _G for k in ("x","y","z"))
                    except (KeyError, TypeError, ValueError):
                        pass
                elif name == "gyroscope":
                    try:
                        scale = 180.0 / math.pi
                        self._last_gyro = tuple(float(values[k]) * scale for k in ("x","y","z"))
                    except (KeyError, TypeError, ValueError):
                        pass
                self._latest_sensor_values[name] = {
                    str(k): float(v) for k, v in values.items()
                    if isinstance(v, (int, float)) and math.isfinite(float(v))
                }
                if name != "orientation":
                    continue
                orientation_seen = True
                try:
                    q = _q_normalize(tuple(float(values[k]) for k in ("qw","qx","qy","qz")))
                    euler = tuple(float(values[k]) for k in ("roll","pitch","yaw"))
                    if not all(math.isfinite(v) for v in euler):
                        continue
                except (KeyError, TypeError, ValueError):
                    continue
                if self._last_event_time_us is not None:
                    if event_us <= self._last_event_time_us:
                        continue
                    if event_us - self._last_event_time_us > _MAX_GAP_US:
                        self._continuity_id += 1
                raw = IPhoneRawSample(self._last_accel, self._last_gyro)
                self._history.append(_Record(
                    event_us, q, euler, raw, self._continuity_id, mono
                ))
                self._last_event_time_us = event_us
                accepted += 1
            self._last_batch_records = accepted
        if accepted == 0 and not orientation_seen:
            raise ValueError("No orientation/quaternion records found in batch")
        return accepted

    def ingest_native_payload(self, body: dict, received_monotonic=None):
        """Ingest native Core Motion samples timestamped in iOS uptime seconds."""
        if not self._running:
            raise RuntimeError("iPhone motion receiver is not running")
        if not isinstance(body, dict) or body.get("source") != "pushnav_coremotion_v1":
            raise ValueError("unsupported native iPhone payload")
        samples = body.get("samples")
        if not isinstance(samples, list) or len(samples) > 2000:
            raise ValueError("native samples must be an array of at most 2000 records")
        mono = time.monotonic() if received_monotonic is None else float(received_monotonic)
        self._transport = "PushNav Core Motion HTTP"
        self._timestamp_source = "PushNav Core Motion uptime with four-timestamp sync"
        parsed = []
        for item in samples:
            if not isinstance(item, dict):
                continue
            stamp = item.get("uptime_s")
            if not isinstance(stamp, (int, float)) or not math.isfinite(float(stamp)):
                continue
            event_mono = self._phone_time_to_host_monotonic(float(stamp), "uptime")
            if event_mono is None:
                continue
            try:
                qraw = item["quaternion"]
                q = _q_normalize(tuple(float(qraw[k]) for k in ("w", "x", "y", "z")))
                euler = tuple(float(item.get(k, 0.0)) for k in ("roll", "pitch", "yaw"))
                accel = item.get("user_acceleration_g", {})
                gyro = item.get("rotation_rate_dps", {})
                raw = IPhoneRawSample(tuple(float(accel.get(k, 0.0)) for k in ("x", "y", "z")),
                                      tuple(float(gyro.get(k, 0.0)) for k in ("x", "y", "z")))
                if not all(math.isfinite(v) for v in (*euler, *raw.accel_g, *raw.gyro_dps)):
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            parsed.append((int(round(event_mono * 1e6)), q, euler, raw, item))
        parsed.sort(key=lambda x: x[0])
        accepted = 0
        with self._lock:
            self._last_receive_monotonic = mono
            for event_us, q, euler, raw, item in parsed:
                if self._last_event_time_us is not None and event_us <= self._last_event_time_us:
                    continue
                if self._last_event_time_us is not None and event_us - self._last_event_time_us > _MAX_GAP_US:
                    self._continuity_id += 1
                self._last_accel, self._last_gyro = raw.accel_g, raw.gyro_dps
                self._history.append(_Record(event_us, q, euler, raw, self._continuity_id, mono))
                self._last_event_time_us = event_us
                accepted += 1
            self._last_batch_records = accepted
        if not accepted:
            raise ValueError("No native orientation samples had a valid synchronized timestamp")
        return accepted


    @staticmethod
    def _parse_sensorlog_logging_time(value):
        """Return (Unix epoch seconds, fractional precision digits)."""
        if not isinstance(value, str):
            return None, 0
        text = value.strip()
        if not text:
            return None, 0
        normalized = text.replace("Z", "+00:00")
        parsed = None
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            formats = (
                "%Y-%m-%d %H:%M:%S.%f",
                "%Y-%m-%d %H:%M:%S",
                "%m/%d/%Y %H:%M:%S.%f",
                "%m/%d/%Y %H:%M:%S",
                "%m/%d/%Y %I:%M:%S.%f %p",
                "%m/%d/%Y %I:%M:%S %p",
                "%d.%m.%Y %H:%M:%S.%f",
                "%d.%m.%Y %H:%M:%S",
            )
            for fmt in formats:
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
        if parsed is None:
            return None, 0
        # SensorLog loggingTime is local wall time unless it includes a zone.
        epoch = parsed.timestamp()
        fraction = re.search(r"[.,](\d+)", text)
        precision = len(fraction.group(1)) if fraction else 0
        return epoch, precision

    @staticmethod
    def _sensorlog_number(record: dict, key: str, *, required: bool = True):
        value = record.get(key)
        if value is None or value == "":
            if required:
                raise ValueError(f"SensorLog record is missing {key}")
            return None
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            if required:
                raise ValueError(f"SensorLog field {key} is not numeric") from exc
            return None
        if not math.isfinite(number):
            if required:
                raise ValueError(f"SensorLog field {key} is not finite")
            return None
        return number

    def ingest_sensorlog_record(
        self,
        record: dict,
        *,
        received_wall_time: float | None = None,
        received_monotonic: float | None = None,
    ) -> int:
        """Ingest one complete flat SensorLog UDP JSON record.

        The iOS motionTimestamp_sinceReboot is the event clock. When loggingTime
        contains sub-second precision, it maps the iPhone uptime clock into
        Windows monotonic time. Otherwise the stream uses a minimum-delay
        receive-time estimate and reports that the mapping is only estimated.
        Missing samples are never filled from previous records.
        """
        if not self._running:
            raise RuntimeError("iPhone motion receiver is not running")
        if not isinstance(record, dict):
            raise ValueError("SensorLog UDP record must be a JSON object")

        wall = time.time() if received_wall_time is None else float(received_wall_time)
        mono = time.monotonic() if received_monotonic is None else float(received_monotonic)
        if not (math.isfinite(wall) and math.isfinite(mono)):
            raise ValueError("SensorLog receive timestamps must be finite")

        uptime_s = self._sensorlog_number(record, "motionTimestamp_sinceReboot")
        if uptime_s <= 0:
            raise ValueError("SensorLog motionTimestamp_sinceReboot must be positive")

        # SensorLog documents X/Y/Z/W; PushNav stores scalar-first W/X/Y/Z.
        q = _q_normalize(tuple(
            self._sensorlog_number(record, key)
            for key in (
                "motionQuaternionW",
                "motionQuaternionX",
                "motionQuaternionY",
                "motionQuaternionZ",
            )
        ))
        euler = tuple(
            self._sensorlog_number(record, key)
            for key in ("motionRoll", "motionPitch", "motionYaw")
        )

        # Core Motion user acceleration is in G; fused rotation rate is rad/s.
        accel_values = tuple(
            self._sensorlog_number(record, key, required=False)
            for key in (
                "motionUserAccelerationX",
                "motionUserAccelerationY",
                "motionUserAccelerationZ",
            )
        )
        if any(value is None for value in accel_values):
            accel_values = tuple(
                self._sensorlog_number(record, key, required=False) or 0.0
                for key in (
                    "accelerometerAccelerationX",
                    "accelerometerAccelerationY",
                    "accelerometerAccelerationZ",
                )
            )
        gyro_rad_s = tuple(
            self._sensorlog_number(record, key, required=False)
            for key in (
                "motionRotationRateX",
                "motionRotationRateY",
                "motionRotationRateZ",
            )
        )
        if any(value is None for value in gyro_rad_s):
            gyro_rad_s = tuple(
                self._sensorlog_number(record, key, required=False) or 0.0
                for key in ("gyroRotationX", "gyroRotationY", "gyroRotationZ")
            )
        gyro_dps = tuple(value * (180.0 / math.pi) for value in gyro_rad_s)
        raw = IPhoneRawSample(
            tuple(float(value or 0.0) for value in accel_values),
            tuple(float(value or 0.0) for value in gyro_dps),
        )

        logging_epoch, precision = self._parse_sensorlog_logging_time(
            record.get("loggingTime")
        )
        has_precise_wall_time = logging_epoch is not None and precision >= 2
        timebase_diagnostics = _sensorlog_timebase_diagnostics(
            uptime_s=uptime_s,
            logging_epoch=logging_epoch if has_precise_wall_time else None,
            received_wall_time=wall,
            received_monotonic=mono,
            precision=precision if has_precise_wall_time else None,
        )
        candidate_offset = (
            timebase_diagnostics["logging_epoch_candidate_offset_s"]
            if has_precise_wall_time
            else timebase_diagnostics["uptime_arrival_offset_s"]
        )

        reference_frame = record.get("motionAttitudeReferenceFrame")
        reference_frame = str(reference_frame) if reference_frame not in (None, "") else None
        with self._lock:
            self._sensorlog_last_logging_to_receive_s = (
                timebase_diagnostics["logging_to_receive_lag_s"]
            )
            self._sensorlog_last_logging_epoch_candidate_offset_s = (
                timebase_diagnostics["logging_epoch_candidate_offset_s"]
            )
            self._sensorlog_last_uptime_arrival_offset_s = (
                timebase_diagnostics["uptime_arrival_offset_s"]
            )
            self._sensorlog_logging_time_resolution_s = (
                timebase_diagnostics["logging_time_resolution_s"]
            )
            previous_uptime = self._sensorlog_last_uptime_s
            if previous_uptime is not None and uptime_s <= previous_uptime:
                backward_s = previous_uptime - uptime_s
                if backward_s <= 2.0:
                    # UDP delivery can reorder nearby records. Ignore the old
                    # sample; do not mistake a small backwards step for reboot.
                    self._sensorlog_out_of_order_count += 1
                    return 0
                # A large uptime reset indicates a device reboot/new session.
                self._continuity_id += 1
                self._sensorlog_uptime_offset_s = None
                self._sensorlog_offset_method = "waiting"
                self._timestamp_source = "waiting"
                self._history.clear()
                self._last_event_time_us = None
            if (
                reference_frame is not None
                and self._sensorlog_reference_frame is not None
                and reference_frame != self._sensorlog_reference_frame
            ):
                # Core Motion changed its attitude reference frame. Unlike a
                # network gap, this changes the quaternion basis and requires
                # a new plate-solve anchor.
                self._continuity_id += 1
                self._history.clear()
                self._last_event_time_us = None
            if reference_frame is not None:
                self._sensorlog_reference_frame = reference_frame

            # Establish one host-monotonic mapping for this PushNav session.
            # Do not compare iPhone wall time (loggingTime) with Windows wall
            # time: those clocks may differ by seconds, hours, or more. The
            # Core Motion uptime clock is monotonic and independent of either
            # wall clock. Anchor its first accepted sample to the host receive
            # time, then keep this offset fixed for the session so subsequent
            # samples preserve their real relative timing.
            if self._sensorlog_uptime_offset_s is None:
                self._sensorlog_uptime_offset_s = mono - uptime_s
                self._sensorlog_offset_method = (
                    "per-session first-record host-monotonic alignment"
                )
            self._timestamp_source = (
                "SensorLog uptime + per-session host-monotonic offset (estimated)"
            )
            # loggingTime remains diagnostic only; it never controls the
            # event-time mapping or limits the size/sign of the offset.
            self._timestamp_uncertainty_s = None

            event_us = int(round(
                (uptime_s + float(self._sensorlog_uptime_offset_s)) * 1_000_000
            ))
            if self._last_event_time_us is not None:
                if event_us <= self._last_event_time_us:
                    self._last_receive_monotonic = mono
                    self._transport = "SensorLog UDP"
                    return 0
                gap_us = event_us - self._last_event_time_us
                if gap_us > _MAX_GAP_US:
                    # A UDP outage does not, by itself, change the phone frame.
                    # Keep the plate-solve anchor, but record degraded continuity.
                    self._sensorlog_gap_count += 1
                    self._sensorlog_last_gap_s = gap_us / 1_000_000.0

            numeric_values = {}
            for key, value in record.items():
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(numeric):
                    numeric_values[str(key)] = numeric

            self._last_accel = raw.accel_g
            self._last_gyro = raw.gyro_dps
            self._latest_sensor_values = numeric_values
            self._last_receive_monotonic = mono
            self._last_event_time_us = event_us
            self._sensorlog_last_uptime_s = uptime_s
            self._sensorlog_records += 1
            self._transport = "SensorLog UDP"
            self._counts["sensorlog_udp"] += 1
            self._history.append(_Record(
                event_us, q, euler, raw, self._continuity_id, mono
            ))
            self._last_batch_records = 1
        return 1

    def status(self):
        now = time.monotonic()
        with self._lock:
            records = tuple(self._history)
            last_rx = self._last_receive_monotonic
            transform = self._orientation_transform
            counts = dict(self._counts)
            latest_values = dict(self._latest_sensor_values)
            last_event = self._last_event_time_us
            epoch = self._continuity_id
            transport = self._transport
            timestamp_source = self._timestamp_source
            timestamp_uncertainty = self._timestamp_uncertainty_s
            sensorlog_records = self._sensorlog_records
            sensorlog_gap_count = self._sensorlog_gap_count
            sensorlog_last_gap_s = self._sensorlog_last_gap_s
            sensorlog_out_of_order_count = self._sensorlog_out_of_order_count
            sensorlog_phone_to_host_offset_s = self._sensorlog_uptime_offset_s
            sensorlog_offset_method = self._sensorlog_offset_method
        rate = 0.0
        if len(records) >= 2:
            recent = [r for r in records if r.time_us >= records[-1].time_us - 5_000_000]
            if len(recent) >= 2:
                span = (recent[-1].time_us - recent[0].time_us) / 1e6
                if span > 0:
                    rate = (len(recent)-1) / span
        data_age = (now - last_event/1e6) if last_event is not None else None
        receive_age = max(0.0, now-last_rx) if last_rx is not None else None
        latest_record_receive_age = (
            max(0.0, now - records[-1].http_received_at_monotonic)
            if records else None
        )
        if data_age is None:
            event_status = "WAITING"
        elif data_age < -0.5:
            event_status = "FUTURE_TIMESTAMP"
        elif data_age > 0.75:
            event_status = "DELAYED"
        else:
            event_status = "CURRENT"
        connection_timeout_s = 0.75 if transport == "SensorLog UDP" else 2.5
        connected = receive_age is not None and receive_age <= connection_timeout_s
        data_degraded = transport == "SensorLog UDP" and (
            not connected or data_age is None or data_age < -0.5 or data_age > 0.75
        )
        qnorm = math.sqrt(sum(v*v for v in records[-1].quaternion)) if records else None
        udp_status = (
            self._sensorlog_udp_receiver.status()
            if self._sensorlog_udp_receiver is not None else None
        )
        return {
            "enabled": True,
            "transport": transport,
            "timestamp_source": timestamp_source,
            "timestamp_text_resolution_s": (
                round(self._sensorlog_logging_time_resolution_s, 6)
                if self._sensorlog_logging_time_resolution_s is not None else None
            ),
            "sensorlog_logging_to_receive_lag_s": (
                round(self._sensorlog_last_logging_to_receive_s, 3)
                if self._sensorlog_last_logging_to_receive_s is not None else None
            ),
            "sensorlog_logging_epoch_candidate_offset_s": (
                round(self._sensorlog_last_logging_epoch_candidate_offset_s, 6)
                if self._sensorlog_last_logging_epoch_candidate_offset_s is not None else None
            ),
            "sensorlog_uptime_arrival_offset_s": (
                round(self._sensorlog_last_uptime_arrival_offset_s, 6)
                if self._sensorlog_last_uptime_arrival_offset_s is not None else None
            ),
            "sensorlog_phone_to_host_offset_s": (
                round(sensorlog_phone_to_host_offset_s, 6)
                if sensorlog_phone_to_host_offset_s is not None else None
            ),
            "sensorlog_offset_operation": "ADD offset to phone uptime",
            "sensorlog_offset_method": sensorlog_offset_method,
            "timestamp_mapping_note": "At each PushNav start, phone uptime is mapped to Windows monotonic by offset = first host receive time - first phone uptime. Offset may be positive or negative with no magnitude limit; it is fixed for that session. iPhone loggingTime and Windows wall-clock agreement are not required.",
            "timestamp_uncertainty_s": timestamp_uncertainty,
            "sensorlog_records": sensorlog_records,
            "sensorlog_gap_count": sensorlog_gap_count,
            "sensorlog_last_gap_s": sensorlog_last_gap_s,
            "sensorlog_out_of_order_count": sensorlog_out_of_order_count,
            "data_degraded": data_degraded,
            "degraded_reason": (
                "SensorLog UDP samples are stale; last orientation is retained until data resumes."
                if data_degraded else None
            ),
            "sensorlog_udp": udp_status,
            "connected": connected,
            "sample_rate_hz": round(rate, 1),
            "orientation_samples": len(records),
            "data_age_s": round(data_age, 3) if data_age is not None else None,
            "event_stream_status": event_status,
            "receive_age_s": round(receive_age, 3) if receive_age is not None else None,
            "latest_orientation_batch_receive_age_s": (
                round(latest_record_receive_age, 3)
                if latest_record_receive_age is not None else None
            ),
            "event_time_lag_at_last_receive_s": (
                round(last_rx - last_event / 1e6, 3)
                if last_rx is not None and last_event is not None else None
            ),
            "event_time_lag_note": "device clock offset plus upload/batching delay; one-way push cannot separate them",
            "timestamp_policy": "event timestamps are not silently shifted to receipt time",
            "quaternion_norm": round(qnorm, 7) if qnorm is not None else None,
            "alignment_status": "VERIFIED" if transform is not None else "AUTO-ALIGNING",
            "continuity_id": epoch,
            "sensor_counts": counts,
            "latest_sensors": latest_values,
            "clock_mapping": timestamp_source,
            "push_path": "/i",
            "clock_sync": self.clock_status(),
            "clock_sync_ready": (
                bool(self.clock_status())
                and self.clock_status().get("uncertainty_s", 1.0) <= 0.010
                and now - self.clock_status().get("updated_monotonic", 0.0) <= 60.0
            ),
        }
